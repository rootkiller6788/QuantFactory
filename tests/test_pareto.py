"""Pareto 模块的性质测试：支配关系、非支配集、超体积、拐点。

这些是不变量级的判据，不依赖具体数据：支配反对称、被支配点不改变超体积、
超体积在二维与手工计算的并集面积一致。任何一条失败都说明 pareto.py 的
某个「方向」或「切片」写反了。

⚠️ 自包含：不依赖 conftest 夹具。
"""

from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quantfactory.pareto import (  # noqa: E402
    dominates,
    hypervolume,
    knee_index,
    non_dominated_of,
    spacing,
)


def test_dominates_is_irreflexive_and_antisymmetric() -> None:
    r = random.Random(0)
    vecs = [tuple(r.randrange(6) for _ in range(4)) for _ in range(40)]
    for v in vecs:
        assert not dominates(v, v)
    for a, b in itertools.combinations(vecs, 2):
        assert not (dominates(a, b) and dominates(b, a))


def test_non_dominated_matches_bruteforce() -> None:
    r = random.Random(1)
    items = [tuple(r.randrange(8) for _ in range(3)) for _ in range(60)]
    expected = [
        p for p in items
        if not any(dominates(q, p) for q in items if q is not p and q != p)
    ]
    assert non_dominated_of(items, lambda p: p) == expected


def test_hypervolume_ignores_dominated_points() -> None:
    ref = (0.0, 0.0)
    base = [(1.0, 1.0), (2.0, 2.0)]
    with_dominated = base + [(0.5, 0.5), (1.5, 0.5)]
    assert hypervolume(with_dominated, ref) == hypervolume(base, ref)


def test_hypervolume_matches_2d_union_area() -> None:
    # 两个点的支配矩形并集：1×1 与 2×0.5，重叠 1×0.5 ⇒ 1 + 1 − 0.5 = 1.5
    assert hypervolume([(1.0, 1.0), (2.0, 0.5)], (0.0, 0.0)) == 1.5


def test_hypervolume_drops_points_below_reference() -> None:
    assert hypervolume([(0.5, 0.5)], (1.0, 1.0)) == 0.0


def test_knee_index_and_spacing_are_in_range() -> None:
    pts = [(0.0, 1.0), (1.0, 0.6), (2.0, 0.2), (3.0, 0.0)]
    ki = knee_index(pts, (0, 1))
    assert 0 <= ki < len(pts)
    assert 0.0 <= spacing(pts) < 1.0
    assert spacing([]) == 0.0 and spacing([(1.0, 1.0)]) == 0.0
