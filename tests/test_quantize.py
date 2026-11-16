"""量化算子的不变量：**不改基座、确定性、口径自洽**。

这些用例不比较「哪个算法更好」—— 那是测量产物的结论。这里只钉住四条
实现契约：量化在克隆上进行、同输入同输出、有效位宽不小于名义位宽、
块数与 `n_blocks_of` 一致。任何一条被破坏，整张读数表的口径就不可信。

⚠️ 自包含：不依赖 conftest 夹具。
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quantfactory.calib import CalibStats  # noqa: E402
from quantfactory.config import default_config  # noqa: E402
from quantfactory.model import Layer, Model  # noqa: E402
from quantfactory.quantize import (  # noqa: E402
    _q_asym,
    _q_sym,
    n_blocks_of,
    quantize,
)
from quantfactory.schema import QuantSpec  # noqa: E402

D_IN = 16
HIDDEN = 16
CLASSES = 4


def _model(seed: int = 0) -> Model:
    r = random.Random(seed)
    return Model([
        Layer("layer0", [[r.uniform(-1, 1) for _ in range(D_IN)] for _ in range(HIDDEN)],
              [r.uniform(-0.1, 0.1) for _ in range(HIDDEN)]),
        Layer("layer1", [[r.uniform(-1, 1) for _ in range(HIDDEN)] for _ in range(HIDDEN)],
              [r.uniform(-0.1, 0.1) for _ in range(HIDDEN)]),
        Layer("head", [[r.uniform(-1, 1) for _ in range(HIDDEN)] for _ in range(CLASSES)],
              [r.uniform(-0.1, 0.1) for _ in range(CLASSES)], "none"),
    ])


def _stats(n: int = 64) -> CalibStats:
    eye = lambda d: [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]  # noqa: E731
    return CalibStats(
        n=n,
        act_absmean=[[1.0] * D_IN, [1.0] * HIDDEN, [1.0] * HIDDEN],
        hessian=[eye(D_IN), eye(HIDDEN), eye(HIDDEN)],
        hessian_inv=[eye(D_IN), eye(HIDDEN), eye(HIDDEN)],
        diag_condition=[1.0, 1.0, 1.0],
        inv_residual=[0.0, 0.0, 0.0],
        damp=1e-3,
    )


def _floats(model: Model) -> list[list[list[float]]]:
    return [[row[:] for row in layer.W] for layer in model.layers]


def _specs() -> list[tuple[QuantSpec, CalibStats | None]]:
    stats = _stats()
    return [
        (QuantSpec("rtn", "int4", 16, 0), None),
        (QuantSpec("kquant", "int4", 16, 0), None),
        (QuantSpec("gptq", "int4", 16, 64), stats),
        (QuantSpec("awq", "int4", 16, 64), stats),
    ]


def test_quantize_is_deterministic_and_does_not_touch_the_base() -> None:
    base = _model()
    before = _floats(base)
    cfg = default_config()
    for spec, stats in _specs():
        q1 = quantize(base, spec, cfg, stats)
        q2 = quantize(base, spec, cfg, stats)
        assert _floats(base) == before, f"{spec.spec_id} 修改了基座"
        assert [l.shape for l in q1.model.layers] == [l.shape for l in base.layers]
        assert _floats(q1.model) == _floats(q2.model), f"{spec.spec_id} 不确定"


def test_quantize_metadata_and_block_count_are_consistent() -> None:
    base = _model()
    cfg = default_config()
    for spec, stats in _specs():
        r = quantize(base, spec, cfg, stats)
        assert r.effective_bits >= r.nominal_bits - 1e-12
        assert r.metadata_bits_per_weight >= 0.0
        assert r.n_blocks == n_blocks_of(base, spec.group)
        assert r.weight_rel_error >= 0.0
        assert r.weight_max_abs_error >= 0.0
        assert set(r.layer_bits) == {"layer0", "layer1", "head"}


def test_quantization_grids_respect_block_range() -> None:
    blk = [-3.2, -1.0, 0.0, 2.5, 4.0, 1.25]
    asym = _q_asym(blk, 4)
    assert len(asym) == len(blk)
    # 非对称网格的 zero 偏移不保证端点对齐，但输出值只能落在 levels 个格点上。
    assert len({round(v, 12) for v in asym}) <= 4
    sym = _q_sym(blk, 7)
    assert max(abs(v) for v in sym) <= max(abs(v) for v in blk) + 1e-12
