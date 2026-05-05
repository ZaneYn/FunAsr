import argparse
import os
import sys
import time
import logging
import shutil

from audio_utils import scan_audio_files, convert_to_wav
from transcriber import Transcriber
from output import save_json, save_text, save_single_json, save_single_text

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
    parser.add_argument("--filter", default=None, help="Only process files whose name contains this string")
    return parser.parse_args()


def run(input_path: str, output_dir: str, lang: str, enable_speaker: bool, device: str, filter_str: str = None):
    """Main orchestration: scan -> convert -> transcribe -> output."""
    files = scan_audio_files(input_path)
    if filter_str:
        files = [f for f in files if filter_str in os.path.basename(f)]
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
            result["file"] = basename
            results.append(result)
            save_single_json(result, output_dir)
            save_single_text(result, output_dir)
            logger.info("[%d/%d] Done — %d segments, %d speaker(s)",
                        i, len(files), len(result["segments"]), len(result["speakers"]))
        except Exception as e:
            failed += 1
            logger.error("[%d/%d] Failed %s: %s", i, len(files), basename, e)

    if results:
        save_json(results, output_dir)
        save_text(results, output_dir)
        logger.info("Results saved to: %s", output_dir)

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
        filter_str=args.filter,
    )


if __name__ == "__main__":
    main()
