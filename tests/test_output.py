import json
import os
import pytest
from output import save_json, save_text, format_duration


SAMPLE_RESULT = {
    "file": "call001.mp3",
    "duration": 6.7,
    "speakers": ["说话人1", "说话人2"],
    "segments": [
        {"start": 0.0, "end": 3.2, "speaker": "说话人1", "text": "你好，请问是张先生吗？"},
        {"start": 3.5, "end": 6.1, "speaker": "说话人2", "text": "是的，我是。"},
    ],
    "full_text": "你好，请问是张先生吗？\n是的，我是。",
}


def test_save_json_creates_file(tmp_path):
    save_json([SAMPLE_RESULT], str(tmp_path))
    assert (tmp_path / "call001.json").exists()


def test_save_json_content(tmp_path):
    save_json([SAMPLE_RESULT], str(tmp_path))
    with open(tmp_path / "call001.json", encoding="utf-8") as f:
        data = json.load(f)
    assert data["file"] == "call001.mp3"
    assert len(data["segments"]) == 2
    assert data["segments"][0]["speaker"] == "说话人1"


def test_save_json_summary(tmp_path):
    result2 = {**SAMPLE_RESULT, "file": "call002.mp3"}
    save_json([SAMPLE_RESULT, result2], str(tmp_path))
    with open(tmp_path / "summary.json", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data) == 2


def test_save_text_creates_file(tmp_path):
    save_text([SAMPLE_RESULT], str(tmp_path))
    assert (tmp_path / "call001.txt").exists()


def test_save_text_content(tmp_path):
    save_text([SAMPLE_RESULT], str(tmp_path))
    content = (tmp_path / "call001.txt").read_text(encoding="utf-8")
    assert "call001.mp3" in content
    assert "说话人1" in content
    assert "说话人2" in content
    assert "你好" in content
    assert "[说话人1]" in content
    assert "00:00" in content


def test_save_text_summary(tmp_path):
    result2 = {**SAMPLE_RESULT, "file": "call002.mp3"}
    save_text([SAMPLE_RESULT, result2], str(tmp_path))
    content = (tmp_path / "summary.txt").read_text(encoding="utf-8")
    assert "call001.mp3" in content
    assert "call002.mp3" in content


def test_format_duration():
    assert format_duration(65.0) == "1分05秒"
    assert format_duration(3.2) == "3秒"
    assert format_duration(3661.0) == "61分01秒"
