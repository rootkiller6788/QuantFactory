"""schema 的序列化契约：`to_dict()` 与 `from_dict()` 必须互为逆。

只读命令（`quality` / `frontier` / `visualize`）全部依赖这条往返：
`readings.json` 里存的就是 `Reading.to_dict()`，重建路径再把它读回对象。
两份实现一旦漂移，只读命令会静默给出与 `run` 不同的结果。

⚠️ 自包含：不依赖 conftest 夹具。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quantfactory.schema import QuantSpec, Reading, Selection  # noqa: E402


def _reading() -> Reading:
    return Reading(
        spec=QuantSpec("gptq", "int4", 32, 64),
        quality=0.8125,
        latency_ms=4.25,
        memory_gb=3.5,
        size_gb=3.25,
        nominal_bits=4.0,
        effective_bits=5.0,
        metadata_bits_per_weight=1.0,
        n_blocks=36,
        n_params=8840,
        quality_loss=0.03125,
        weight_rel_error=0.0123456789,
        weight_max_abs_error=0.5,
        layer_bits={"layer0": 4.0, "layer1": 4.0, "head": 4.0},
        candidate_s=1.234,  # 故意不进 to_dict
        notes=["示例"],
    )


def test_quant_spec_roundtrip_and_labels() -> None:
    spec = QuantSpec("awq", "int3", 16, 256)
    assert QuantSpec.from_dict(spec.to_dict()) == spec
    assert spec.spec_id == "awq|int3|g16|c256"
    assert spec.calib_label == "c256" and spec.group_label == "g16"
    assert QuantSpec("rtn", "int8", 64, 0).calib_label == "none"


def test_reading_roundtrip_is_stable() -> None:
    r = _reading()
    d = r.to_dict()
    assert "candidate_s" not in d  # 耗时不许进产物
    r2 = Reading.from_dict(d)
    assert r2.to_dict() == d
    assert r2.candidate_s == 0.0
    assert r2.vector() == (r.quality, -r.latency_ms, -r.memory_gb, -r.size_gb)


def test_reading_missing_field_names_the_field() -> None:
    d = _reading().to_dict()
    d.pop("quality")
    try:
        Reading.from_dict(d)
    except ValueError as exc:
        assert "quality" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("缺字段没有报错")


def test_selection_roundtrip_keeps_none_and_values() -> None:
    sel = Selection(
        rule="knee_point", spec_id=None, quality=None, latency_ms=None,
        memory_gb=None, size_gb=None, effective_bits=None, feasible=False,
        why="前沿为空",
    )
    assert Selection.from_dict(sel.to_dict()).to_dict() == sel.to_dict()

    full = Selection(
        rule="max_quality_under_budget", spec_id="rtn|int8|g64|none",
        quality=0.8125, latency_ms=4.25, memory_gb=3.5, size_gb=3.25,
        effective_bits=8.0, feasible=True, why="预算内质量最高",
    )
    assert Selection.from_dict(full.to_dict()).to_dict() == full.to_dict()
