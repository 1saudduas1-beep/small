"""
Re-encodes an .mp4 in place to make it smaller. The original is kept if the
result is not smaller, is incomplete, or ffmpeg fails.

Usage:
    python compress_video.py <file.mp4> <off|balanced|strong|max> <h264|h265|av1> <original|24|15|10> [fast|small]
"""

import json
import os
import subprocess
import sys

# CRF per codec (higher = smaller file) and AAC audio settings per level.
LEVELS = {
    "balanced": {"h264": 27, "h265": 29, "av1": 38, "audio_k": 64, "channels": 2},
    "strong": {"h264": 31, "h265": 33, "av1": 46, "audio_k": 48, "channels": 1},
    "max": {"h264": 35, "h265": 37, "av1": 54, "audio_k": 40, "channels": 1},
}
CODECS = {
    "h264": ["-c:v", "libx264"],
    "h265": ["-c:v", "libx265", "-tag:v", "hvc1", "-x265-params", "log-level=error"],
    "av1": ["-c:v", "libsvtav1"],
}
# Encoder preset per speed: "fast" saves time, "small" spends more time for a smaller file.
PRESETS = {
    "fast": {"h264": "fast", "h265": "fast", "av1": "8"},
    "small": {"h264": "slow", "h265": "medium", "av1": "6"},
}
FPS_CHOICES = ("original", "24", "15", "10")
# Stop before the workflow's job timeout, so the original can still be uploaded.
ENCODE_TIMEOUT_S = 270 * 60


def probe(path):
    """Return (duration or None, audio stream dict or None)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,codec_name,bit_rate,channels",
         "-of", "json", path],
        capture_output=True, text=True, timeout=120, check=True,
    )
    data = json.loads(out.stdout)
    try:
        duration = float(data["format"]["duration"])
    except (KeyError, ValueError):
        duration = None
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    return duration, audio


def build_command(src, dst, level, codec, fps, speed, audio):
    cfg = LEVELS[level]
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "error", "-stats", "-stats_period", "60",
           "-i", src, "-map", "0:v:0", "-map", "0:a:0?",
           *CODECS[codec], "-preset", PRESETS[speed][codec], "-crf", str(cfg[codec]), "-pix_fmt", "yuv420p",
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"]
    if fps != "original":
        cmd += ["-fpsmax", fps]  # only lowers the frame rate, never raises it
    if audio:
        bitrate = int(audio.get("bit_rate") or 0)
        if audio.get("codec_name") == "aac" and 0 < bitrate <= cfg["audio_k"] * 1100:
            cmd += ["-c:a", "copy"]  # already small: avoid a lossy re-encode
        else:
            channels = min(cfg["channels"], int(audio.get("channels") or 2))
            cmd += ["-c:a", "aac", "-b:a", f"{cfg['audio_k']}k", "-ac", str(channels)]
    return cmd + ["-movflags", "+faststart", dst]


def compress(path, level, codec, fps, speed):
    before = os.path.getsize(path)
    tmp = path + ".tmp.mp4"
    try:
        duration, audio = probe(path)
        subprocess.run(build_command(path, tmp, level, codec, fps, speed, audio), check=True, timeout=ENCODE_TIMEOUT_S)
        new_duration, _ = probe(tmp)
        if duration and (new_duration is None or abs(new_duration - duration) > max(5.0, 0.02 * duration)):
            raise RuntimeError("the compressed file is incomplete")
        after = os.path.getsize(tmp)
        if after >= before:
            note = "Compression did not reduce the size; the original file was kept."
        else:
            os.replace(tmp, path)
            note = (f"Compressed ({level}, {codec}, fps {fps}): {before / 1048576:.1f} MB -> "
                    f"{after / 1048576:.1f} MB ({100 * (before - after) / before:.0f}% smaller).")
        print(note)
    except (subprocess.SubprocessError, OSError, ValueError, RuntimeError) as e:
        note = f"Compression failed ({type(e).__name__}); the original file was kept."
        print(f"::warning::{note}")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return note


def main():
    if len(sys.argv) not in (5, 6):
        print(__doc__, file=sys.stderr)
        sys.exit(1)
    path, level, codec, fps = sys.argv[1:5]
    speed = sys.argv[5] if len(sys.argv) == 6 else "fast"
    if level != "off" and level not in LEVELS or codec not in CODECS or fps not in FPS_CHOICES or speed not in PRESETS:
        print("ERROR: invalid compression settings.", file=sys.stderr)
        sys.exit(2)
    if level == "off":
        return
    note = compress(path, level, codec, fps, speed)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(note + "\n")


if __name__ == "__main__":
    main()
