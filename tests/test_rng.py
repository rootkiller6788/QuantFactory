"""可复现性地基：同种子同序列、派生种子不碰撞、抽样覆盖全范围。

整个项目的「同一份配置跑两次逐位相同」都建立在这里。这些用例不测
随机性质量（那需要统计检验），只钉住**确定性**与**几个容易写错的口径**：
`derive_seed` 的分隔、字典键序不进指纹、`sample_indices` 真的覆盖全域。

⚠️ 自包含：不依赖 conftest 夹具。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quantfactory.rng import Rng, canonical_json, derive_seed, digest_of  # noqa: E402


def _draw(seed: int) -> list[object]:
    r = Rng(seed)
    return [
        [r.random() for _ in range(5)],
        [r.uniform(-1.0, 1.0) for _ in range(5)],
        [r.normal(0.0, 1.0) for _ in range(5)],
        r.randint(0, 10),
        r.bernoulli(0.5),
        r.shuffled(list(range(10))),
        r.sample_indices(100, 10),
        r.bootstrap(list(range(7)), 5),
        r.dirichlet1(4),
    ]


def test_same_seed_gives_the_same_stream() -> None:
    assert _draw(123) == _draw(123)


def test_different_seeds_differ() -> None:
    assert _draw(1) != _draw(2)


def test_derive_seed_separates_component_boundaries() -> None:
    # 分隔符必须让 ("ab","c") 与 ("a","bc") 产生不同种子
    assert derive_seed("ab", "c") != derive_seed("a", "bc")
    assert derive_seed("train", 1) == derive_seed("train", 1)
    assert derive_seed("train", 1) != derive_seed("test", 1)


def test_canonical_json_is_order_independent() -> None:
    assert canonical_json({"b": 1, "a": [2, 3]}) == canonical_json({"a": [2, 3], "b": 1})
    assert digest_of({"b": 1, "a": 2}) == digest_of({"a": 2, "b": 1})


def test_sample_indices_covers_the_whole_range() -> None:
    r = Rng(7)
    seen: set[int] = set()
    total = 0
    draws = 500
    for _ in range(draws):
        batch = r.sample_indices(100, 10)
        assert len(batch) == 10 and len(set(batch)) == 10  # 无放回
        seen.update(batch)
        total += sum(batch)
    assert seen == set(range(100))
    assert 45.0 <= total / (draws * 10) <= 55.0


def test_invalid_parameters_are_rejected() -> None:
    r = Rng(0)
    with pytest.raises(ValueError):
        r.randint(5, 1)
    with pytest.raises(ValueError):
        r.bernoulli(1.2)
    with pytest.raises(ValueError):
        r.bernoulli(-0.1)
    with pytest.raises(ValueError):
        r.pick([])
