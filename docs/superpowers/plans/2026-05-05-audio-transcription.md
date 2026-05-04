# Audio Transcription with Speaker Diarization - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CLI tool that batch-converts audio files (mp3, aac, etc.) to text with speaker diarization using FunASR locally on GPU.

**Architecture:** Four modules — `audio_utils.py` (format conversion), `transcriber.py` (FunASR wrapper), `output.py` (JSON + text formatting), `main.py` (CLI entry point). Sequential processing, models loaded once and reused.

**Tech Stack:** Python 3.8+, FunASR, PyTorch, torchaudio, soundfile

**Spec:** `docs/superpowers/specs/2026-05-05-audio-transcription-design.md`

---

### Task 1: Project Setup

**Files:**
- Create: `requirements.txt`

- [ ] **Step 1: Create requirements.txt**

```
funasr>=1.0
torch>=1.13
torchaudio
modelscope
soundfile
```

- [ ] **Step 2: Install dependencies**

Run: `pip install -r requirements.txt`

Expected: All packages installed successfully.

- [ ] **Step 3: Initialize git repo and commit**

```bash
cd D:/Code/voice2Text
git init
git add requirements.txt docs/
git commit -m "chore: init project with requirements and design docs"
```

---

### Task 2: Audio Utilities — `audio_utils.py`

**Files:**
- Create: `audio_utils.py`
- Create: `tests/test_audio_utils.py`

- [ ] **Step 1: Write tests for `scan_audio_files`**

```python
# tests/test_audio_utils.py
import os
import tempfile
import pytest
from audio_utils import scan_audio_files, SUPPORTED_FORMATS


def test_scan_single_file(tmp_path):
    audio = tmp_path / "test.mp3"
    audio.touch()
    result = scan_audio_files(str(audio))
    assert result == [str(audio)]


def test_scan_directory(tmp_path):
    (tmp_path / "a.mp3").touch()
    (tmp_path / "b.aac").touch()
    (tmp_path / "c.txt").touch()  # unsupported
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_audio_utils.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'audio_utils'`

- [ ] **Step 3: Implement `scan_audio_files`**

```python
# audio_utils.py
import os

SUPPORTED_FORMATS = {".mp3", ".aac", ".wav", ".m4a", ".flac", ".ogg"}


def scan_audio_files(input_path: str) -> list[str]:
    """Scan file or directory, return list of supported audio file paths."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Path not found: {input_path}")

    if os.path.isfile(input_path):
        ext = os.path.splitext(input_path)[1].lower()
        if ext not in SUPPORTED_FORMATS:
            return []
        return [input_path]

    files = []
    for f in sorted(os.listdir(input_path)):
        ext = os.path.splitext(f)[1].lower()
        if ext in SUPPORTED_FORMATS:
            files.append(os.path.join(input_path, f))
    return files
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_audio_utils.py -v`
Expected: All 5 tests PASS.

- [ ] **Step 5: Write tests for `convert_to_wav`**

Append to `tests/test_audio_utils.py`:

```python
import soundfile as sf
import numpy as np
from audio_utils import convert_to_wav


def _make_wav(path, sr=16000, channels=1, duration=0.1):
    """Helper: create a minimal wav file."""
    samples = np.random.randn(int(sr * duration)).astype(np.float32)
    if channels == 2:
        samples = np.column_stack([samples, samples])
    sf.write(str(path), samples, sr)


def test_convert_wav_passthrough(tmp_path):
    """Wav 16kHz mono should be returned as-is."""
    src = tmp_path / "input.wav"
    _make_wav(src, sr=16000, channels=1)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = convert_to_wav(str(src), str(out_dir))
    assert result == str(src)  # same path, no conversion


def test_convert_wav_resample(tmp_path):
    """Wav with non-16kHz sample rate should be converted."""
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
```

- [ ] **Step 6: Run new tests to verify they fail**

Run: `python -m pytest tests/test_audio_utils.py -v -k "convert"`
Expected: FAIL — `convert_to_wav` not defined.

- [ ] **Step 7: Implement `convert_to_wav`**

Append to `audio_utils.py`:

```python
import soundfile as sf
import numpy as np


def convert_to_wav(input_path: str, output_dir: str) -> str:
    """Convert audio to 16kHz mono wav. Returns path to wav file.

    If input is already 16kHz mono wav, returns input_path directly.
    Otherwise converts and saves to output_dir/.temp/.
    """
    ext = os.path.splitext(input_path)[1].lower()

    # Check if already a suitable wav
    if ext == ".wav":
        info = sf.info(input_path)
        if info.samplerate == 16000 and info.channels == 1:
            return input_path

    # Convert
    temp_dir = os.path.join(output_dir, ".temp")
    os.makedirs(temp_dir, exist_ok=True)

    basename = os.path.splitext(os.path.basename(input_path))[0]
    out_path = os.path.join(temp_dir, f"{basename}.wav")

    data, sr = sf.read(input_path, dtype="float32")
    # Convert to mono if stereo
    if data.ndim == 2:
        data = data.mean(axis=1)
    # Resample to 16kHz if needed
    if sr != 16000:
        import torchaudio
        import torch
        waveform = torch.from_numpy(data).unsqueeze(0)
        resampler = torchaudio.transforms.Resample(sr, 16000)
        waveform = resampler(waveform)
        data = waveform.squeeze(0).numpy()

    sf.write(out_path, data, 16000)
    return out_path
```

- [ ] **Step 8: Run all audio_utils tests**

Run: `python -m pytest tests/test_audio_utils.py -v`
Expected: All 8 tests PASS.

- [ ] **Step 9: Commit**

```bash
git add audio_utils.py tests/test_audio_utils.py
git commit -m "feat: add audio_utils with scan and convert functions"
```

---

### Task 3: Output Formatter — `output.py`

**Files:**
- Create: `output.py`
- Create: `tests/test_output.py`

- [ ] **Step 1: Write tests for `save_json`**

```python
# tests/test_output.py
import json
import os
import pytest
from output import save_json, save_text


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_output.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'output'`

- [ ] **Step 3: Implement `save_json`**

```python
# output.py
import json
import os


def save_json(results: list[dict], output_dir: str):
    """Save each result as individual .json + a summary.json."""
    os.makedirs(output_dir, exist_ok=True)

    for result in results:
        name = os.path.splitext(result["file"])[0]
        path = os.path.join(output_dir, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_output.py -v -k "json"`
Expected: All 3 json tests PASS.

- [ ] **Step 5: Write tests for `save_text`**

Append to `tests/test_output.py`:

```python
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
    from output import format_duration
    assert format_duration(65.0) == "1分05秒"
    assert format_duration(3.2) == "3秒"
    assert format_duration(3661.0) == "61分01秒"
```

- [ ] **Step 6: Run new tests to verify they fail**

Run: `python -m pytest tests/test_output.py -v -k "text or duration"`
Expected: FAIL — `save_text` / `format_duration` not defined.

- [ ] **Step 7: Implement `save_text` and `format_duration`**

Append to `output.py`:

```python
def format_duration(seconds: float) -> str:
    """Format seconds into human-readable Chinese string."""
    total = int(seconds)
    mins = total // 60
    secs = total % 60
    return f"{mins}分{secs:02d}秒"


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS timestamp."""
    total = int(seconds)
    mins = total // 60
    secs = total % 60
    return f"{mins:02d}:{secs:02d}"


def save_text(results: list[dict], output_dir: str):
    """Save each result as readable .txt + a summary.txt."""
    os.makedirs(output_dir, exist_ok=True)

    for result in results:
        name = os.path.splitext(result["file"])[0]
        path = os.path.join(output_dir, f"{name}.txt")
        text = _format_single_text(result)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    summary_path = os.path.join(output_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        for i, result in enumerate(results):
            if i > 0:
                f.write("\n" + "=" * 60 + "\n\n")
            f.write(_format_single_text(result))


def _format_single_text(result: dict) -> str:
    """Format one result dict into readable text."""
    lines = []
    lines.append(f"文件: {result['file']}")
    lines.append(f"时长: {format_duration(result['duration'])}")
    lines.append(f"说话人数: {len(result['speakers'])}")
    lines.append("=" * 40)
    lines.append("")

    for seg in result["segments"]:
        ts_start = format_timestamp(seg["start"])
        ts_end = format_timestamp(seg["end"])
        lines.append(f"[{seg['speaker']}] {ts_start} - {ts_end}")
        lines.append(seg["text"])
        lines.append("")

    return "\n".join(lines)
```

- [ ] **Step 8: Run all output tests**

Run: `python -m pytest tests/test_output.py -v`
Expected: All 7 tests PASS.

- [ ] **Step 9: Commit**

```bash
git add output.py tests/test_output.py
git commit -m "feat: add output formatter with JSON and text output"
```

---

### Task 4: Transcriber — `transcriber.py`

**Files:**
- Create: `transcriber.py`
- Create: `tests/test_transcriber.py`

Note: FunASR model tests require model download and GPU. Unit tests here focus on result parsing logic. Integration with real models is tested in Task 6.

- [ ] **Step 1: Write tests for result parsing**

```python
# tests/test_transcriber.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_transcriber.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'transcriber'`

- [ ] **Step 3: Implement `parse_funasr_result`**

```python
# transcriber.py
import os
import soundfile as sf


def parse_funasr_result(
    raw_result: list[dict],
    filename: str,
    duration: float,
    enable_speaker: bool = True,
) -> dict:
    """Parse FunASR model output into structured result dict."""
    segments = []
    speaker_map = {}
    speaker_counter = [0]  # mutable for closure

    def get_speaker_label(spk_id):
        if spk_id not in speaker_map:
            speaker_counter[0] += 1
            speaker_map[spk_id] = f"说话人{speaker_counter[0]}"
        return speaker_map[spk_id]

    for item in raw_result:
        sentence_info = item.get("sentence_info", [])
        for sent in sentence_info:
            spk_id = sent.get("spk", 0)
            speaker = get_speaker_label(spk_id) if enable_speaker else "未知"
            segments.append({
                "start": sent["start"] / 1000.0,  # ms -> seconds
                "end": sent["end"] / 1000.0,
                "speaker": speaker,
                "text": sent["text"],
            })

    speakers = sorted(set(seg["speaker"] for seg in segments)) if segments else []
    full_text = "\n".join(seg["text"] for seg in segments)

    return {
        "file": filename,
        "duration": duration,
        "speakers": speakers,
        "segments": segments,
        "full_text": full_text,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_transcriber.py -v`
Expected: All 3 tests PASS.

- [ ] **Step 5: Write tests for `Transcriber.__init__` model selection**

Append to `tests/test_transcriber.py`:

```python
def test_transcriber_model_selection_zh():
    t = Transcriber(lang="zh", enable_speaker=True, device="cpu")
    assert t.asr_model == "paraformer-zh"
    assert t.spk_model == "cam++"


def test_transcriber_model_selection_en():
    t = Transcriber(lang="en", enable_speaker=False, device="cpu")
    assert t.asr_model == "paraformer-en"
    assert t.spk_model is None  # disabled, so no speaker model
```

- [ ] **Step 6: Run tests to verify they fail**

Run: `python -m pytest tests/test_transcriber.py -v -k "model_selection"`
Expected: FAIL — `Transcriber` has no `asr_model` attribute.

- [ ] **Step 7: Implement `Transcriber.__init__`**

Append to `transcriber.py`:

```python
class Transcriber:
    def __init__(self, lang="zh", enable_speaker=True, device="auto"):
        self.lang = lang
        self.enable_speaker = enable_speaker
        self.device = device
        self.asr_model = "paraformer-zh" if lang == "zh" else "paraformer-en"
        self.spk_model = "cam++" if enable_speaker else None
        self._model = None

    def _load_model(self):
        """Lazy-load FunASR model on first use."""
        if self._model is not None:
            return
        from funasr import AutoModel

        kwargs = dict(
            model=self.asr_model,
            vad_model="fsmn-vad",
            punc_model="ct-punc",
            device=self.device if self.device != "auto" else None,
        )
        if self.spk_model:
            kwargs["spk_model"] = self.spk_model
        self._model = AutoModel(**kwargs)

    def transcribe(self, wav_path: str) -> dict:
        """Transcribe a wav file and return structured result."""
        self._load_model()

        # Get audio duration
        info = sf.info(wav_path)
        duration = info.duration

        raw_result = self._model.generate(
            input=wav_path,
            batch_size_s=300,
        )

        return parse_funasr_result(
            raw_result,
            filename=os.path.basename(wav_path),
            duration=duration,
            enable_speaker=self.enable_speaker,
        )
```

- [ ] **Step 8: Run all transcriber tests**

Run: `python -m pytest tests/test_transcriber.py -v`
Expected: All 5 tests PASS.

- [ ] **Step 9: Commit**

```bash
git add transcriber.py tests/test_transcriber.py
git commit -m "feat: add transcriber with FunASR model wrapper and result parsing"
```

---

### Task 5: Main Entry Point — `main.py`

**Files:**
- Create: `main.py`
- Create: `tests/test_main.py`

- [ ] **Step 1: Write tests for argument parsing**

```python
# tests/test_main.py
import pytest
from unittest.mock import patch, MagicMock
from main import parse_args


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_main.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'main'`

- [ ] **Step 3: Implement `parse_args`**

```python
# main.py
import argparse
import os
import sys
import time
import logging

from audio_utils import scan_audio_files, convert_to_wav
from transcriber import Transcriber
from output import save_json, save_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch audio transcription with speaker diarization"
    )
    parser.add_argument("input", help="Input audio file or directory")
    parser.add_argument("-o", "--output", default="./output", help="Output directory (default: ./output)")
    parser.add_argument("--lang", choices=["zh", "en"], default="zh", help="Language (default: zh)")
    parser.add_argument("--no-speaker", action="store_true", help="Disable speaker diarization")
    parser.add_argument("--device", default="auto", help="Device: cuda, cpu, or auto (default: auto)")
    return parser.parse_args()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_main.py -v`
Expected: All 2 tests PASS.

- [ ] **Step 5: Write tests for `run` orchestration logic**

Append to `tests/test_main.py`:

```python
from main import run


def test_run_single_file(tmp_path):
    """End-to-end test with mocked transcriber."""
    # Create a dummy input file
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
```

- [ ] **Step 6: Run new tests to verify they fail**

Run: `python -m pytest tests/test_main.py -v -k "run"`
Expected: FAIL — `run` not defined.

- [ ] **Step 7: Implement `run` and `main`**

Append to `main.py`:

```python
import shutil


def run(input_path: str, output_dir: str, lang: str, enable_speaker: bool, device: str):
    """Main orchestration: scan -> convert -> transcribe -> output."""
    files = scan_audio_files(input_path)
    if not files:
        logger.warning("No supported audio files found in: %s", input_path)
        return

    logger.info("Found %d audio file(s)", len(files))

    transcriber = Transcriber(lang=lang, enable_speaker=enable_speaker, device=device)
    results = []
    failed = 0

    for i, filepath in enumerate(files, 1):
        basename = os.path.basename(filepath)
        logger.info("[%d/%d] Processing %s...", i, len(files), basename)

        try:
            wav_path = convert_to_wav(filepath, output_dir)
            result = transcriber.transcribe(wav_path)
            result["file"] = basename  # use original filename
            results.append(result)
            logger.info("[%d/%d] Done — %d segments, %d speaker(s)",
                        i, len(files), len(result["segments"]), len(result["speakers"]))
        except Exception as e:
            failed += 1
            logger.error("[%d/%d] Failed %s: %s", i, len(files), basename, e)

    if results:
        save_json(results, output_dir)
        save_text(results, output_dir)
        logger.info("Results saved to: %s", output_dir)

    # Cleanup temp dir
    temp_dir = os.path.join(output_dir, ".temp")
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)

    logger.info("Finished: %d succeeded, %d failed, total %d", len(results), failed, len(files))


def main():
    args = parse_args()
    run(
        input_path=args.input,
        output_dir=args.output,
        lang=args.lang,
        enable_speaker=not args.no_speaker,
        device=args.device,
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 8: Run all main tests**

Run: `python -m pytest tests/test_main.py -v`
Expected: All 4 tests PASS.

- [ ] **Step 9: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "feat: add main CLI entry point with batch processing"
```

---

### Task 6: Full Test Suite & Integration Check

**Files:**
- Create: `tests/conftest.py`

- [ ] **Step 1: Create conftest with shared fixtures**

```python
# tests/conftest.py
import pytest
import numpy as np
import soundfile as sf


@pytest.fixture
def make_wav(tmp_path):
    """Factory fixture to create wav files."""
    def _make(name="test.wav", sr=16000, channels=1, duration=0.5):
        path = tmp_path / name
        samples = np.random.randn(int(sr * duration)).astype(np.float32)
        if channels == 2:
            samples = np.column_stack([samples, samples])
        sf.write(str(path), samples, sr)
        return str(path)
    return _make
```

- [ ] **Step 2: Run the full test suite**

Run: `python -m pytest tests/ -v --tb=short`
Expected: All tests PASS. Summary shows total count.

- [ ] **Step 3: Check test coverage of core logic**

Run: `python -m pytest tests/ -v -k "parse or format or scan or save"`
Expected: All pure-logic tests PASS (no GPU/model needed).

- [ ] **Step 4: Commit**

```bash
git add tests/conftest.py
git commit -m "test: add shared test fixtures"
```

---

### Task 7: README & Final Polish

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README.md**

```markdown
# voice2Text

批量音频转文字工具，支持说话人分离。基于 FunASR 本地运行。

## 安装

```bash
pip install -r requirements.txt
```

需要 Python >= 3.8，推荐有 NVIDIA GPU。

## 使用

```bash
# 转写单个文件
python main.py voices/call001.mp3

# 批量转写整个文件夹
python main.py voices/ -o output/

# 指定选项
python main.py voices/ -o output/ --lang en --no-speaker --device cpu
```

## 参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `input` | 输入文件或文件夹路径 | 必需 |
| `-o, --output` | 输出目录 | `./output` |
| `--lang` | 语言 (zh/en) | `zh` |
| `--no-speaker` | 禁用说话人分离 | False |
| `--device` | cuda / cpu | 自动检测 |

## 输出

每个音频文件生成：
- `文件名.json` — 结构化数据（时间戳、说话人、文本）
- `文件名.txt` — 可读的会议纪要格式

另外生成汇总文件：
- `summary.json` / `summary.txt`

## 支持格式

mp3, aac, wav, m4a, flac, ogg
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add README with usage instructions"
```

---

### Task 8: Smoke Test with Real Audio

- [ ] **Step 1: Test with a real audio file from `voices/` directory**

Run: `python main.py voices/ -o output/ --device cpu`

Expected:
- Models download on first run
- Processing progress displayed
- Output files created in `output/`
- JSON contains segments with speaker labels
- Text file is readable with timestamps

- [ ] **Step 2: Verify output structure**

Run: `ls output/`
Expected: `*.json`, `*.txt`, `summary.json`, `summary.txt`

- [ ] **Step 3: Inspect a JSON output**

Run: `cat output/summary.json | python -m json.tool | head -30`
Expected: Valid JSON with `file`, `duration`, `speakers`, `segments` fields.

- [ ] **Step 4: Final commit**

```bash
git add -A
git commit -m "chore: complete audio transcription tool"
```
