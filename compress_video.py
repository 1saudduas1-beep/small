"""
Re-encodes an .mp4 in place to make it smaller. The original is kept if the
result is not smaller, is incomplete, or ffmpeg fails.

Usage:
    python compress_video.py <file.mp4> <off|balanced|strong|max> <h264|h265|av1> <original|24|15|10> [fast|small] [original|128|96|64]

Audio quality is independent of the video compression level. The default is 64 (mono);
"original" copies the source AAC audio untouched.
"""

import json
import os
import subprocess
import sys

# CRF per codec (higher = smaller file). Affects the picture only.
LEVELS = {
    "balanced": {"h264": 27, "h265": 29, "av1": 38},
    "strong": {"h264": 31, "h265": 33, "av1": 46},
    "max": {"h264": 35, "h265": 37, "av1": 54},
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
# AAC bitrate (kbps) -> max channels. 64k is mono: stereo sounds poor at that bitrate.
AUDIO_CHOICES = {"original": None, "128": 2, "96": 2, "64": 1}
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


def audio_args(audio, quality):
    """ffmpeg audio options. Copies the source whenever re-encoding would not help."""
    is_aac = audio.get("codec_name") == "aac"
    bitrate = int(audio.get("bit_rate") or 0)
    if quality == "original":
        # Non-AAC sources (rare) are converted at a high bitrate so the .mp4 plays everywhere.
        return ["-c:a", "copy"] if is_aac else ["-c:a", "aac", "-b:a", "160k"]
    if is_aac and 0 < bitrate <= int(quality) * 1100:
        return ["-c:a", "copy"]
    channels = min(AUDIO_CHOICES[quality], int(audio.get("channels") or 2))
    return ["-c:a", "aac", "-b:a", f"{quality}k", "-ac", str(channels)]


def build_command(src, dst, level, codec, fps, speed, audio, quality):
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "error", "-stats", "-stats_period", "60",
           "-i", src, "-map", "0:v:0", "-map", "0:a:0?"]
    if level == "off":
        cmd += ["-c:v", "copy"]  # only the audio changes
    else:
        cmd += [*CODECS[codec], "-preset", PRESETS[speed][codec], "-crf", str(LEVELS[level][codec]),
                "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"]
        if fps != "original":
            cmd += ["-fpsmax", fps]  # only lowers the frame rate, never raises it
    if audio:
        cmd += audio_args(audio, quality)
    return cmd + ["-movflags", "+faststart", dst]


def compress(path, level, codec, fps, speed, quality):
    before = os.path.getsize(path)
    tmp = path + ".tmp.mp4"
    try:
        duration, audio = probe(path)
        subprocess.run(build_command(path, tmp, level, codec, fps, speed, audio, quality), check=True, timeout=ENCODE_TIMEOUT_S)
        new_duration, _ = probe(tmp)
        if duration and (new_duration is None or abs(new_duration - duration) > max(5.0, 0.02 * duration)):
            raise RuntimeError("the compressed file is incomplete")
        after = os.path.getsize(tmp)
        if after >= before:
            note = "Compression did not reduce the size; the original file was kept."
        else:
            os.replace(tmp, path)
            note = (f"Compressed ({level}, {codec}, fps {fps}, audio {quality}): {before / 1048576:.1f} MB -> "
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
    if len(sys.argv) not in (5, 6, 7):
        print(__doc__, file=sys.stderr)
        sys.exit(1)
    path, level, codec, fps = sys.argv[1:5]
    speed = sys.argv[5] if len(sys.argv) >= 6 else "fast"
    quality = sys.argv[6] if len(sys.argv) == 7 else "64"
    if level != "off" and level not in LEVELS or codec not in CODECS or fps not in FPS_CHOICES or speed not in PRESETS or quality not in AUDIO_CHOICES:
        print("ERROR: invalid compression settings.", file=sys.stderr)
        sys.exit(2)
    if level == "off" and quality == "original":
        return
    note = compress(path, level, codec, fps, speed, quality)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(note + "\n")


if __name__ == "__main__":
    main()
