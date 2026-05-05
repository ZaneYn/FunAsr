import os
import subprocess
import numpy as np
import soundfile as sf

SUPPORTED_FORMATS = {".mp3", ".aac", ".wav", ".m4a", ".flac", ".ogg"}


def _find_ffmpeg() -> str:
    """Find ffmpeg binary, return path or 'ffmpeg' if in PATH."""
    import shutil
    return shutil.which("ffmpeg") or "ffmpeg"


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


def convert_to_wav(input_path: str, output_dir: str) -> str:
    """Convert audio to 16kHz mono wav. Returns path to wav file.

    If input is already 16kHz mono wav, returns input_path directly.
    Otherwise converts and saves to output_dir/.temp/.
    """
    ext = os.path.splitext(input_path)[1].lower()

    if ext == ".wav":
        info = sf.info(input_path)
        if info.samplerate == 16000 and info.channels == 1:
            return input_path

    temp_dir = os.path.join(output_dir, ".temp")
    os.makedirs(temp_dir, exist_ok=True)

    basename = os.path.splitext(os.path.basename(input_path))[0]
    out_path = os.path.join(temp_dir, f"{basename}.wav")

    if ext in {".mp3", ".aac", ".m4a"}:
        ffmpeg = _find_ffmpeg()
        cmd = [
            ffmpeg, "-y", "-i", input_path,
            "-f", "wav", "-acodec", "pcm_s16le",
            "-ar", "16000", "-ac", "1", out_path,
        ]
        subprocess.run(cmd, capture_output=True, check=True)
    else:
        data, sr = sf.read(input_path, dtype="float32")
        if data.ndim == 2:
            data = data.mean(axis=1)
        if sr != 16000:
            import torch
            import torchaudio
            waveform = torch.from_numpy(data).unsqueeze(0)
            resampler = torchaudio.transforms.Resample(sr, 16000)
            waveform = resampler(waveform)
            data = waveform.squeeze(0).numpy()
        sf.write(out_path, data, 16000)

    return out_path
