"""矩阵各表之间的口径一致性。

六张表回答不同问题，但必须共享同一批读数：主表取每格最好、前沿确实非支配、
参考点被全部候选支配、选型只在预算内挑、Diff 落在匹配格上。
这些关系一旦漂移，报告里的「结论」就会与原始读数对不上，而表面上仍然合理。

⚠️ 自包含：不依赖 conftest 夹具，也不读 `out/`。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quantfactory import matrix  # noqa: E402
from quantfactory.config import default_config  # noqa: E402
from quantfactory.measure import within_budget  # noqa: E402
from quantfactory.schema import QuantSpec, Reading  # noqa: E402

CFG = default_config()


def _r(
    alg: str, prec: str, group: int, calib: int, *,
    quality: float = 0.75, size: float = 1.0, latency: float = 5.0,
) -> Reading:
    return Reading(
        spec=QuantSpec(alg, prec, group, calib),
        quality=quality,
        latency_ms=latency,
        memory_gb=size + 0.5,
        size_gb=size,
        nominal_bits=4.0,
        effective_bits=5.0,
        metadata_bits_per_weight=1.0,
        n_blocks=36,
        n_params=1000,
        quality_loss=0.02,
        weight_rel_error=0.01,
        weight_max_abs_error=0.1,
    )


def test_quality_table_takes_best_per_cell() -> None:
    rs = [
        _r("gptq", "int4", 16, 64, quality=0.70),
        _r("gptq", "int4", 16, 256, quality=0.78),
        _r("rtn", "int4", 16, 0, quality=0.72),
    ]
    rows = matrix.quality_table(rs, CFG)
    cell = {d["algorithm"]: d for d in rows if d["precision"] == "int4" and d["group"] == 16}
    assert cell["gptq"]["quality"] == 0.78
    assert cell["gptq"]["calib"] == 256
    assert cell["rtn"]["quality"] == 0.72


def test_frontier_is_exactly_the_non_dominated_set() -> None:
    rs = [
        _r("rtn", "int2", 16, 0, quality=0.40, size=0.2),
        _r("rtn", "int8", 16, 0, quality=0.80, size=1.0),
        _r("gptq", "int4", 16, 64, quality=0.70, size=0.5),
        _r("awq", "int4", 16, 64, quality=0.68, size=0.6),  # 被 gptq 支配
    ]
    fr = matrix.frontier_of(rs)
    ids = {r.spec_id for r in fr}
    assert "awq|int4|g16|c64" not in ids
    assert len(fr) == 3
    for a in rs:
        for b in fr:
            assert not (a.quality >= b.quality and a.size_gb <= b.size_gb
                        and a.latency_ms <= b.latency_ms
                        and (a.quality > b.quality or a.size_gb < b.size_gb
                             or a.latency_ms < b.latency_ms)) or a is b


def test_reference_point_is_dominated_by_every_reading() -> None:
    rs = [_r("rtn", "int2", 16, 0, quality=0.4, size=0.2, latency=3.0),
          _r("rtn", "int8", 16, 0, quality=0.8, size=1.0, latency=8.0)]
    ref = matrix.reference_point(rs, CFG)
    for r in rs:
        assert all(r.vector()[k] > ref[k] for k in range(4))


def test_selections_respect_the_deployment_budget() -> None:
    d = CFG["deployment"]
    rs = [
        _r("rtn", "int8", 64, 0, quality=0.80, size=1.0),
        _r("gptq", "int8", 64, 64, quality=0.82, size=1.0),
        _r("rtn", "int8", 64, 0, quality=0.99, size=float(d["memory_limit_gb"]) + 0.5),
    ]
    fr = matrix.frontier_of(rs)
    sels = matrix.selections(rs, fr, CFG)
    assert [s.rule for s in sels] == [
        "max_quality_under_budget", "max_quality_per_gb_under_budget", "knee_point",
    ]
    best = sels[0]
    assert best.spec_id == "gptq|int8|g64|c64"
    assert within_budget(CFG, best.memory_gb, best.latency_ms)


def test_pairwise_diff_uses_matching_cells() -> None:
    # algorithm 轴的匹配键是 (precision, group)，calib 不参与
    rs = [
        _r("rtn", "int4", 16, 0, quality=0.50, size=0.6),
        _r("gptq", "int4", 16, 64, quality=0.60, size=0.8),
        _r("rtn", "int8", 16, 0, quality=0.80, size=1.0),
        _r("gptq", "int8", 16, 64, quality=0.81, size=1.0),
    ]
    rows = matrix.pairwise_diff(rs, "algorithm")
    alg_rows = {(d["left"], d["right"]): d for d in rows}
    assert alg_rows[("gptq", "rtn")]["n_cells"] == 2
    # 列顺序是 sorted(values) ⇒ left=gptq, right=rtn，所以差值是 rtn − gptq
    assert alg_rows[("gptq", "rtn")]["mean_delta_quality"] == -0.055


def test_empty_readings_return_empty_tables() -> None:
    assert matrix.quality_table([], CFG) == []
    assert matrix.matrix_rows([], CFG) == []
    assert matrix.frontier_of([]) == []
    assert matrix.diff_rows([], CFG) == []
    ref = matrix.reference_point([], CFG)
    assert ref == (0.0, 0.0, 0.0, 0.0)
    assert matrix.frontier_summary([], [], CFG)["size"] == 0
    assert matrix.frontier_delta_with_axis_swapped([], 2, 3) == 0


def test_corr_detects_a_perfect_linear_relation() -> None:
    sizes = [0.5, 1.0, 1.5, 2.0, 2.5]
    memories = [s + 0.5 for s in sizes]
    assert abs(matrix.corr(sizes, memories) - 1.0) < 1e-12
    assert matrix.corr([1.0], [2.0]) == 0.0
