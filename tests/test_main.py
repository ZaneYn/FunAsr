import os
import pytest
from unittest.mock import patch, MagicMock
from main import parse_args, run


def test_parse_args_single_file():
    with patch("sys.argv", ["main.py", "input/test.mp3"]):
        args = parse_args()
    assert args.input == "input/test.mp3"
    assert args.output == "./output"
    assert args.lang == "zh"
    assert args.no_speaker is False


def test_parse_args_all_options():
    with patch("sys.argv", ["main.py", "input/", "-o", "out/", "--lang", "en", "--no-speaker", "--device", "cpu"]):
        args = parse_args()
    assert args.input == "input/"
    assert args.output == "out/"
    assert args.lang == "en"
    assert args.no_speaker is True
    assert args.device == "cpu"


def test_run_single_file(tmp_path):
    """End-to-end test with mocked transcriber."""
    input_file = tmp_path / "test.mp3"
    input_file.touch()
    output_dir = tmp_path / "out"

    mock_result = {
        "file": "test.mp3",
        "duration": 1.0,
        "speakers": ["说话人1"],
        "segments": [{"start": 0.0, "end": 1.0, "speaker": "说话人1", "text": "测试"}],
        "full_text": "测试",
    }

    with patch("main.scan_audio_files", return_value=[str(input_file)]), \
         patch("main.convert_to_wav", return_value=str(input_file)), \
         patch("main.Transcriber") as MockTranscriber:
        mock_t = MockTranscriber.return_value
        mock_t.transcribe.return_value = mock_result
        run(str(input_file), str(output_dir), lang="zh", enable_speaker=True, device="auto")

    assert (output_dir / "test.json").exists()
    assert (output_dir / "test.txt").exists()
    assert (output_dir / "summary.json").exists()


def test_run_skips_failed_file(tmp_path, caplog):
    """One file failing should not block the batch."""
    (tmp_path / "a.mp3").touch()
    (tmp_path / "b.mp3").touch()
    output_dir = tmp_path / "out"

    call_count = [0]
    def mock_transcribe(path):
        call_count[0] += 1
        if "a.mp3" in path:
            raise RuntimeError("model crash")
        return {
            "file": os.path.basename(path),
            "duration": 1.0,
            "speakers": [],
            "segments": [],
            "full_text": "",
        }

    with patch("main.scan_audio_files", return_value=[str(tmp_path / "a.mp3"), str(tmp_path / "b.mp3")]), \
         patch("main.convert_to_wav", side_effect=lambda p, d: p), \
         patch("main.Transcriber") as MockTranscriber:
        MockTranscriber.return_value.transcribe.side_effect = mock_transcribe
        run(str(tmp_path), str(output_dir), lang="zh", enable_speaker=False, device="cpu")

    assert call_count[0] == 2
    assert not (output_dir / "a.json").exists()
    assert (output_dir / "b.json").exists()
