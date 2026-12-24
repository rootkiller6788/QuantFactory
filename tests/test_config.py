"""配置层：深合并不污染 DEFAULTS、校验能挡住坏设计空间、指纹口径稳定。

配置是「代码里不硬编码阈值」这条纪律的落点。这里钉住三件事：
合并是深拷贝、指纹只覆盖它声明的键、坏配置在**训练之前**就被拒绝。

⚠️ 自包含：不依赖 conftest 夹具。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quantfactory.config import (  # noqa: E402
    DEFAULTS,
    calib_levels,
    default_config,
    dump_config,
    enumerate_specs,
    load_config,
    merge_config,
    protocol_digest,
    validate_config,
    version_digest,
)


def test_default_config_is_a_deep_copy() -> None:
    a = default_config()
    a["space"]["groups"].append(999)
    assert 999 not in DEFAULTS["space"]["groups"]
    assert default_config()["space"]["groups"] == DEFAULTS["space"]["groups"]


def test_merge_is_deep_and_keeps_siblings() -> None:
    cfg = merge_config({"space": {"groups": [16]}})
    assert cfg["space"]["groups"] == [16]
    assert cfg["space"]["algorithms"] == DEFAULTS["space"]["algorithms"]
    assert DEFAULTS["space"]["groups"] == [16, 32, 64]


def test_default_config_validates_and_enumerates() -> None:
    cfg = default_config()
    assert validate_config(cfg) == []
    specs = enumerate_specs(cfg)
    assert len(specs) == 108
    assert specs[0].spec_id == "rtn|int2|g16|none"
    assert calib_levels(cfg) == [64, 256]


def test_validation_rejects_bad_space_early() -> None:
    cfg = default_config()
    cfg["space"]["algorithms"].append("gptqq")
    cfg["space"]["groups"].append(16)
    cfg["space"]["calib_sizes"]["rtn"] = [64]
    cfg["space"]["calib_sizes"]["gptq"] = [0]
    problems = "\n".join(validate_config(cfg))
    assert "未知算法" in problems
    assert "有重复取值" in problems
    assert "不读激活统计" in problems
    assert "需要正校准档位" in problems


def test_validation_rejects_duplicate_calib_levels() -> None:
    cfg = default_config()
    cfg["space"]["calib_sizes"]["gptq"] = [64, 64, 256]
    problems = "\n".join(validate_config(cfg))
    assert "gptq" in problems and "重复档位" in problems


def test_digests_have_the_declared_scope() -> None:
    cfg = default_config()
    base_protocol = protocol_digest(cfg)
    base_version = version_digest(cfg)

    seeded = default_config()
    seeded["seed"] += 1
    assert protocol_digest(seeded) == base_protocol   # seed 不进协议指纹
    assert version_digest(seeded) != base_version     # 但进版本摘要

    quanted = default_config()
    quanted["quant"]["awq"]["alpha"] += 0.1
    assert protocol_digest(quanted) != base_protocol  # 改算法口径 = 换项目


def test_load_and_dump_roundtrip(tmp_path: Path) -> None:
    partial = tmp_path / "partial.json"
    partial.write_text('{"seed": 42}', encoding="utf-8")
    cfg = load_config(str(partial))
    assert cfg["seed"] == 42
    assert cfg["space"]["groups"] == DEFAULTS["space"]["groups"]

    out = tmp_path / "full.json"
    assert dump_config(cfg, str(out)).endswith("full.json")
    assert json.loads(out.read_text(encoding="utf-8")) == cfg
    assert list(tmp_path.glob("*.tmp")) == []


def test_load_config_reports_path_and_position(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"seed": 1,}', encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        load_config(str(bad))
    message = str(exc.value)
    assert "bad.json" in message and "第 1 行" in message
