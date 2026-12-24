"""落盘契约：CSV 的 None/0/NaN 语义、JSON 的稳定性、写出路径边界。

这些约定看起来琐碎，但它们决定产物能不能被 `diff`、能不能区分
「没测到」与「测到 0」、以及产物键能不能被外部输入带出 `out/`。

⚠️ 自包含：不依赖 conftest 夹具。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quantfactory.emit import cell, csv_text, dump_json, write_outputs  # noqa: E402


def test_cell_distinguishes_missing_from_zero() -> None:
    assert cell(None) == ""
    assert cell(0) == "0"
    assert cell(0.0) == "0"
    assert cell(float("nan")) == ""
    assert cell(float("inf")) == ""
    assert cell(True) == "true" and cell(False) == "false"
    assert cell(1.5) == "1.5"


def test_csv_quoting_and_row_shape() -> None:
    text = csv_text(
        ["a", "b"],
        [[None, 0], ["x,y", 'q"z'], ["line\nbreak", 1.5]],
    )
    assert text == (
        "a,b\n"
        ",0\n"
        "\"x,y\",\"q\"\"z\"\n"
        "\"line\nbreak\",1.5\n"
    )


def test_dump_json_is_sorted_and_rejects_nan() -> None:
    text = dump_json({"b": 1, "a": "中文"})
    assert text.startswith('{\n  "a": "中文",')
    assert text.endswith("}\n")
    with pytest.raises(ValueError):
        dump_json(float("nan"))


def test_write_outputs_writes_bytes_and_leaves_no_temp(tmp_path: Path) -> None:
    written = write_outputs(tmp_path, {"a.json": {"k": 1}, "sub/b.csv": "x\n"})
    assert written == ["a.json", "sub/b.csv"]
    assert (tmp_path / "a.json").read_text(encoding="utf-8") == '{\n  "k": 1\n}\n'
    assert (tmp_path / "sub" / "b.csv").read_text(encoding="utf-8") == "x\n"
    assert list(tmp_path.rglob("*.tmp")) == []


_BAD_PATHS = ["../x.txt", "a/../../x.txt", "/abs.txt", ""]
if os.name == "nt":  # 盘符相对路径只在 Windows 上有意义
    _BAD_PATHS.append("C:evil.txt")


@pytest.mark.parametrize("bad", _BAD_PATHS)
def test_write_outputs_rejects_paths_outside_out_dir(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError):
        write_outputs(tmp_path, {bad: "x"})


def test_write_outputs_validates_all_paths_before_writing(tmp_path: Path) -> None:
    """非法键排在合法键之后时，也不能留下已写出的半截产物。"""
    # 排序后 "a.txt" 在 "zz/../bad.txt" 之前
    with pytest.raises(ValueError):
        write_outputs(tmp_path, {"a.txt": "x", "zz/../bad.txt": "y"})
    assert not (tmp_path / "a.txt").exists()
    assert list(tmp_path.iterdir()) == []
