import os
import pytest
import soundfile as sf
import numpy as np
from audio_utils import scan_audio_files, SUPPORTED_FORMATS, convert_to_wav


def test_scan_single_file(tmp_path):
    audio = tmp_path / "test.mp3"
    audio.touch()
    result = scan_audio_files(str(audio))
    assert result == [str(audio)]


def test_scan_directory(tmp_path):
    (tmp_path / "a.mp3").touch()
    (tmp_path / "b.aac").touch()
    (tmp_path / "c.txt").touch()
    result = scan_audio_files(str(tmp_path))
    assert len(result) == 2
    assert all(f.endswith((".mp3", ".aac")) for f in result)


def test_scan_empty_directory(tmp_path):
    result = scan_audio_files(str(tmp_path))
    assert result == []


def test_scan_nonexistent_path():
    with pytest.raises(FileNotFoundError):
        scan_audio_files("/nonexistent/path")


def test_supported_formats():
    expected = {".mp3", ".aac", ".wav", ".m4a", ".flac", ".ogg"}
    assert SUPPORTED_FORMATS == expected


def _make_wav(path, sr=16000, channels=1, duration=0.1):
    samples = np.random.randn(int(sr * duration)).astype(np.float32)
    if channels == 2:
        samples = np.column_stack([samples, samples])
    sf.write(str(path), samples, sr)


def test_convert_wav_passthrough(tmp_path):
    src = tmp_path / "input.wav"
    _make_wav(src, sr=16000, channels=1)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = convert_to_wav(str(src), str(out_dir))
    assert result == str(src)


def test_convert_wav_resample(tmp_path):
    src = tmp_path / "input.wav"
    _make_wav(src, sr=44100, channels=1)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = convert_to_wav(str(src), str(out_dir))
    assert result != str(src)
    assert os.path.exists(result)
    data, sr = sf.read(result)
    assert sr == 16000


def test_convert_creates_temp_dir(tmp_path):
    src = tmp_path / "input.wav"
    _make_wav(src, sr=44100, channels=1)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = convert_to_wav(str(src), str(out_dir))
    assert ".temp" in result
