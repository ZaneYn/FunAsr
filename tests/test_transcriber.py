import pytest
from unittest.mock import MagicMock, patch
from transcriber import Transcriber, parse_funasr_result


def test_parse_funasr_result_with_speaker():
    """Test parsing FunASR output that includes speaker info."""
    raw_result = [
        {
            "key": "audio1",
            "text": "你好请问是张先生吗是的我是",
            "timestamp": [[0, 3200], [3500, 6100]],
            "sentence_info": [
                {"text": "你好，请问是张先生吗？", "start": 0, "end": 3200, "spk": 0},
                {"text": "是的，我是。", "start": 3500, "end": 6100, "spk": 1},
            ],
        }
    ]
    result = parse_funasr_result(raw_result, filename="call001.mp3", duration=6.7)
    assert result["file"] == "call001.mp3"
    assert result["duration"] == 6.7
    assert len(result["segments"]) == 2
    assert result["segments"][0]["speaker"] == "说话人1"
    assert result["segments"][1]["speaker"] == "说话人2"
    assert result["speakers"] == ["说话人1", "说话人2"]


def test_parse_funasr_result_no_speaker():
    """Test parsing FunASR output without speaker info (--no-speaker mode)."""
    raw_result = [
        {
            "key": "audio1",
            "text": "你好请问是张先生吗是的我是",
            "timestamp": [[0, 3200], [3500, 6100]],
            "sentence_info": [
                {"text": "你好，请问是张先生吗？", "start": 0, "end": 3200},
                {"text": "是的，我是。", "start": 3500, "end": 6100},
            ],
        }
    ]
    result = parse_funasr_result(raw_result, filename="call001.mp3", duration=6.7, enable_speaker=False)
    assert len(result["segments"]) == 2
    assert result["segments"][0]["speaker"] == "未知"
    assert result["speakers"] == ["未知"]


def test_parse_funasr_result_empty():
    """Test parsing empty result (silence)."""
    raw_result = [{"key": "audio1", "text": "", "timestamp": [], "sentence_info": []}]
    result = parse_funasr_result(raw_result, filename="silence.mp3", duration=1.0)
    assert result["segments"] == []
    assert result["full_text"] == ""


def test_transcriber_model_selection_zh():
    t = Transcriber(lang="zh", enable_speaker=True, device="cpu")
    assert t.asr_model == "paraformer-zh"
    assert t.spk_model == "cam++"


def test_transcriber_model_selection_en():
    t = Transcriber(lang="en", enable_speaker=False, device="cpu")
    assert t.asr_model == "paraformer-en"
    assert t.spk_model is None
