# Audio Transcription with Speaker Diarization - Design Spec

## Overview

A command-line tool for batch converting audio files (mp3, aac, etc.) to text with speaker diarization, using FunASR for local GPU-based speech recognition.

## Use Case

Batch processing call recordings to extract conversation content with speaker labels. Small batches (< 100 files), local GPU available.

## Tech Stack

- **ASR Framework:** FunASR (pip install funasr)
- **ASR Model:** paraformer-zh (220M params, Chinese)
- **VAD:** fsmn-vad (0.4M params)
- **Punctuation:** ct-punc (290M params)
- **Speaker Diarization:** cam++ (7.2M params)
- **Audio Conversion:** torchaudio / ffmpeg
- **Runtime:** Python >= 3.8, PyTorch, CUDA

## Project Structure

```
voice2Text/
├── main.py              # Entry point: argument parsing, flow orchestration
├── audio_utils.py       # Audio format conversion (mp3/aac -> wav 16kHz mono)
├── transcriber.py       # FunASR model wrapper (ASR + VAD + punctuation + speaker diarization)
├── output.py            # Output formatting (JSON + text summary)
├── requirements.txt     # Dependencies
├── voices/              # Input audio files (existing)
└── output/              # Default output directory
```

## CLI Interface

```bash
# Single file
python main.py input/call001.mp3

# Batch directory
python main.py input/ -o output/

# With options
python main.py input/ -o output/ --lang zh --no-speaker --device cpu
```

### Arguments

| Parameter | Description | Default |
|-----------|-------------|---------|
| `input` | Input file or directory path (required) | — |
| `-o, --output` | Output directory | `./output` |
| `--lang` | Language (zh/en) | `zh` |
| `--no-speaker` | Disable speaker diarization (faster) | False |
| `--device` | cuda / cpu | auto-detect |

## Module Design

### 1. audio_utils.py - Audio Preprocessing

```python
def convert_to_wav(input_path: str, output_dir: str) -> str:
    """Convert any audio to 16kHz mono wav, return converted path"""

def scan_audio_files(input_path: str) -> list[str]:
    """Scan directory, return list of supported audio files"""
```

- If input is already 16kHz mono wav, use directly (no conversion)
- Otherwise convert via torchaudio or ffmpeg
- Temp wav files go to `output_dir/.temp/`
- Supported formats: `.mp3`, `.aac`, `.wav`, `.m4a`, `.flac`, `.ogg`

### 2. transcriber.py - Transcription Core

```python
class Transcriber:
    def __init__(self, lang="zh", enable_speaker=True, device="auto"):
        """Load models (lazy init on first call)"""

    def transcribe(self, wav_path: str) -> dict:
        """Transcribe single file, return structured result"""
```

**Model pipeline:**
```python
# lang="zh" uses paraformer-zh, lang="en" uses paraformer-en
asr_model = "paraformer-zh" if lang == "zh" else "paraformer-en"
model = AutoModel(
    model=asr_model,
    vad_model="fsmn-vad",
    punc_model="ct-punc",
    spk_model="cam++"  # skipped when --no-speaker
)
```

**Return structure:**
```json
{
  "file": "call001.mp3",
  "duration": 180.5,
  "speakers": ["说话人1", "说话人2"],
  "segments": [
    {
      "start": 0.0,
      "end": 3.2,
      "speaker": "说话人1",
      "text": "你好，请问是张先生吗？"
    },
    {
      "start": 3.5,
      "end": 6.1,
      "speaker": "说话人2",
      "text": "是的，我是。"
    }
  ],
  "full_text": "你好，请问是张先生吗？\n是的，我是。"
}
```

**Performance:**
- Models loaded once on first call, reused for all files
- `batch_size_s=300` for dynamic batching
- `--no-speaker` skips cam++, ~30-40% speedup

### 3. output.py - Output Formatting

```python
def save_json(results: list[dict], output_dir: str):
    """One .json per file + a summary.json"""

def save_text(results: list[dict], output_dir: str):
    """One readable .txt per file + summary.txt"""
```

**Text output format (call001.txt):**
```
文件: call001.mp3
时长: 3分00秒
说话人数: 2
========================================

[说话人1] 00:00 - 00:03
你好，请问是张先生吗？

[说话人2] 00:03 - 00:06
是的，我是。

[说话人1] 00:06 - 00:12
张先生您好，我是XX公司的客服...
```

**Summary files:**
- `summary.json` - all results combined
- `summary.txt` - all text summaries combined, separated by dividers

### 4. main.py - Main Flow

```
Input path -> Scan audio files -> For each file:
  ├── Convert audio format (audio_utils)
  ├── Transcribe + diarize (transcriber)
  └── Collect result
-> Output JSON + text (output) -> Cleanup temp files
```

**Behavior:**
- Models loaded once, shared across all files
- Sequential processing (avoids VRAM overflow for small batches)
- Progress display: `[2/15] Processing call002.mp3...`
- Single file failure doesn't block batch; errors logged, processing continues
- Final summary: N succeeded, N failed, total time

**Error handling:**
- File not found / unsupported format -> skip with warning
- Conversion failure -> skip and log
- Model inference failure -> skip and log
- Out of VRAM -> suggest smaller batch_size or CPU mode

## Dependencies

```
funasr>=1.0
torch>=1.13
torchaudio
modelscope
soundfile
```
