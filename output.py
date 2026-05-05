import json
import os


def format_duration(seconds: float) -> str:
    """Format seconds into human-readable Chinese string."""
    total = int(seconds)
    mins = total // 60
    secs = total % 60
    if mins == 0:
        return f"{secs}秒"
    return f"{mins}分{secs:02d}秒"


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS timestamp."""
    total = int(seconds)
    mins = total // 60
    secs = total % 60
    return f"{mins:02d}:{secs:02d}"


def save_single_json(result: dict, output_dir: str):
    """Save a single result as .json immediately."""
    os.makedirs(output_dir, exist_ok=True)
    name = os.path.splitext(result["file"])[0]
    path = os.path.join(output_dir, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def save_single_text(result: dict, output_dir: str):
    """Save a single result as .txt immediately."""
    os.makedirs(output_dir, exist_ok=True)
    name = os.path.splitext(result["file"])[0]
    path = os.path.join(output_dir, f"{name}.txt")
    text = _format_single_text(result)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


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
