import os
import numpy as np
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
    speaker_counter = [0]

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
                "start": sent["start"] / 1000.0,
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

        info = sf.info(wav_path)
        duration = info.duration

        data, sr = sf.read(wav_path, dtype="float32")
        raw_result = self._model.generate(
            input=data,
            batch_size_s=300,
        )

        return parse_funasr_result(
            raw_result,
            filename=os.path.basename(wav_path),
            duration=duration,
            enable_speaker=self.enable_speaker,
        )
