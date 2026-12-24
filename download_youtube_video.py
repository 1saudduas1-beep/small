"""
Downloads ONE YouTube video (video + audio, merged into a phone-friendly .mp4)
with yt-dlp, reusing the helpers of download_youtube_audio.py.

Usage:
    python download_youtube_video.py <youtube_url> <output_stem> <result_file> [max_height] [start] [end]

    The video is saved as <output_stem>.mp4 and its file name is written to
    <result_file>. max_height (default 240) caps the resolution: the best
    available stream up to that height is used, H.264/AAC preferred so the file
    plays on any phone.

    start (optional) = where the download begins: a plain number = MINUTES
    (30 = minute 30), MM:SS (30:00), HH:MM:SS (1:30:00), or 1h2m3s / 90s. Empty / 0 = from the beginning. Everything from
    that point to the end of the video is downloaded.

    end (optional) = where the download stops, same formats as start (156 =
    minute 156). Empty = the end of the video. YOUTUBE_MAX_MINUTES applies to
    the selected part, not to the whole video.

Requirements on the runner: yt-dlp[default], Deno, ffmpeg/ffprobe (the workflow
installs them). Cookies: same secrets as the audio downloader.

Optional env vars:
    YOUTUBE_COOKIES / YOUTUBE_COOKIES_B64   see download_youtube_audio.py
    YOUTUBE_MAX_MINUTES                     refuse longer videos (default 240)
    YOUTUBE_VIDEO_MAX_MB                    refuse larger files (default 1500)
"""

import glob
import os
import re
import shutil
import subprocess
import sys
import time

import download_youtube_audio as base

DEFAULT_HEIGHT = 240
ALLOWED_HEIGHTS = (144, 240, 360, 480, 720, 1080, 1440, 2160)
DEFAULT_MAX_MB = 1500
# When only a part is wanted, the whole video is downloaded first, so it may be much bigger than max_mb.
FULL_SOURCE_MAX_MB = 8000


def parse_start(text):
    """'30' (minutes) | '30:00' | '1:30:00' | '1h2m3s' | '90s' -> seconds (float). Empty -> 0. Raises ValueError."""
    t = (text or "").strip().lower()
    if not t:
        return 0.0
    if re.fullmatch(r"\d+(\.\d+)?", t):
        return float(t) * 60  # a plain number means minutes
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", t)
    if m and any(m.groups()):
        h, mi, se = m.groups()
        return int(h or 0) * 3600 + int(mi or 0) * 60 + int(se or 0)
    parts = t.split(":")
    if len(parts) > 3 or not all(re.fullmatch(r"\d+(\.\d+)?", x) for x in parts):
        raise ValueError("start must look like 30 (minutes), 30:00 or 1:30:00")
    secs = 0.0
    for x in parts:
        secs = secs * 60 + float(x)
    return secs


def cut_part(path, stem, start, stop):
    """Cut [start, stop] locally without re-encoding (starts on the keyframe at or before `start`)."""
    part = stem + ".part-cut.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", path]
    if stop:
        cmd += ["-t", f"{stop - start:.3f}"]
    cmd += ["-map", "0:v:0", "-map", "0:a:0?", "-c", "copy", "-avoid_negative_ts", "make_zero",
            "-movflags", "+faststart", part]
    try:
        subprocess.run(cmd, check=True, timeout=3600)
    except (subprocess.SubprocessError, OSError) as e:
        raise base.UserFacingError(f"Cutting the requested part failed ({type(e).__name__}).")
    os.replace(part, path)


def download_video(url, stem, cookie_path, max_minutes, height, max_mb, start=0.0, end=0.0):
    import yt_dlp

    if not shutil.which("deno"):
        print("WARNING: no 'deno' on PATH; YouTube extraction may fail without a JavaScript runtime.")
    if not shutil.which("ffmpeg"):
        raise base.UserFacingError("ffmpeg is required to merge video and audio.")

    for stale in glob.glob(glob.escape(stem) + ".*"):
        try:
            os.remove(stale)
        except OSError:
            pass

    opts = {
        "format": "bv+ba/bv*+ba/b",  # separate best audio first
        # "res" is the SHORTER side, so vertical videos (Shorts) get the right quality too.
        # Closest resolution up to the cap, then H.264 + AAC (plays everywhere).
        "format_sort": [f"res:{height}", "vcodec:h264", "acodec:aac"],
        "merge_output_format": "mp4",
        "outtmpl": {"default": f"{stem}.%(ext)s"},
        "noplaylist": True,
        "restrictfilenames": True,
        "retries": 5,
        "fragment_retries": 5,
        "extractor_retries": 3,
        "socket_timeout": 30,
        "noprogress": True,
        "concurrent_fragment_downloads": 4,
        "source_address": "0.0.0.0",  # IPv4 only: avoids connection timeouts on cloud runners
        "max_filesize": int((max(max_mb, FULL_SOURCE_MAX_MB) if start or end else max_mb) * 1_048_576),
    }
    if cookie_path:
        opts["cookiefile"] = cookie_path
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
        if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
            raise base.UserFacingError("Live streams / upcoming premieres are not supported.")
        duration = info.get("duration")
        if start > 0 and duration and start >= duration:
            raise base.UserFacingError(
                f"video_start ({start / 60:.1f} min) is beyond the video length ({duration / 60:.1f} min).")
        stop = min(end, duration) if end and duration else (end or duration)
        selected = stop - start if stop else None
        if selected and selected > max_minutes * 60:
            raise base.UserFacingError(
                f"The selected part is {selected / 60:.0f} min long; the limit is {max_minutes:.0f} min "
                "(raise max_minutes or choose a shorter range)."
            )
        title = " ".join(str(info.get("title") or "").split())[:120]
        print(f"Video: {title} | duration: {(duration or 0) / 60:.1f} min | max height: {height}p"
              + (f" | part: {start / 60:.1f} to {stop / 60:.1f} min" if (start or end) and stop else ""))
        result = ydl.process_ie_result(info, download=True)

    path = base.pick_output(result, stem)
    if not path or not path.lower().endswith(".mp4"):
        raise base.UserFacingError(
            f"No .mp4 was produced (the file may exceed {max_mb:.0f} MB; pick a lower quality).",
            retryable=False,
        )
    actual = base.probe_duration(path)
    if duration and actual is not None and abs(actual - duration) > max(5.0, 0.02 * duration):
        os.remove(path)
        raise base.UserFacingError(
            f"Downloaded video is {actual:.0f}s but about {duration:.0f}s was expected (partial download).",
            retryable=True,
        )
    if start or end:
        cut_part(path, stem, start, stop)
        actual = base.probe_duration(path)
        # A keyframe cut may begin a few seconds early, so slightly longer is fine.
        if selected and actual is not None and not selected - 5 <= actual <= selected + 30:
            raise base.UserFacingError(f"The cut part is {actual:.0f}s but about {selected:.0f}s was expected.")
    # max_filesize is per stream only: check the final file too.
    if os.path.getsize(path) > max_mb * 1_048_576:
        os.remove(path)
        raise base.UserFacingError(f"The file exceeds {max_mb:.0f} MB; raise max_mb or choose a lower quality.")
    return path, actual


def main():
    if len(sys.argv) not in (4, 5, 6, 7):
        print("Usage: python download_youtube_video.py <youtube_url> <output_stem> <result_file> [max_height] [start] [end]",
              file=sys.stderr)
        sys.exit(1)
    url, stem, result_file = sys.argv[1:4]
    try:
        height = int(sys.argv[4]) if len(sys.argv) >= 5 else DEFAULT_HEIGHT
    except ValueError:
        height = DEFAULT_HEIGHT
    try:
        start = parse_start(sys.argv[5]) if len(sys.argv) >= 6 else 0.0
        end = parse_start(sys.argv[6]) if len(sys.argv) == 7 else 0.0
        if end and end <= start:
            raise ValueError("video_end must be later than video_start")
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
    if height not in ALLOWED_HEIGHTS:
        print(f"ERROR: max_height must be one of {ALLOWED_HEIGHTS}.", file=sys.stderr)
        sys.exit(2)

    try:
        video_id, clean_url = base.normalize_youtube_url(url)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)

    def env_float(name, default):
        try:
            return float(os.environ.get(name, default))
        except ValueError:
            return float(default)

    max_minutes = env_float("YOUTUBE_MAX_MINUTES", base.DEFAULT_MAX_MINUTES)
    max_mb = env_float("YOUTUBE_VIDEO_MAX_MB", DEFAULT_MAX_MB)

    cookie_path = base.write_cookie_file(base.load_cookie_text())
    path = actual = None
    try:
        for attempt in range(1, base.ATTEMPTS + 1):
            print(f"[attempt {attempt}/{base.ATTEMPTS}] Downloading video {video_id} (up to {height}p, from {start:.0f}s)...")
            try:
                path, actual = download_video(clean_url, stem, cookie_path, max_minutes, height, max_mb, start, end)
                break
            except base.UserFacingError as e:
                message, retryable = str(e), e.retryable
            except Exception as e:
                message, retryable = base.classify_error(str(e), bool(cookie_path))
            if not retryable or attempt == base.ATTEMPTS:
                message = message.removeprefix("ERROR: ")
                print(f"ERROR: {message}", file=sys.stderr)
                sys.exit(1)
            print(f"  failed ({message}); retrying in {base.RETRY_PAUSE_S * attempt}s...")
            time.sleep(base.RETRY_PAUSE_S * attempt)
    finally:
        if cookie_path:
            try:
                os.remove(cookie_path)
            except OSError:
                pass

    size_mb = os.path.getsize(path) / 1_048_576
    shown = f", {actual:.0f}s" if actual else ""
    print(f"Downloaded '{path}' ({size_mb:.1f} MB{shown}).")
    with open(result_file, "w", encoding="utf-8") as f:
        f.write(os.path.basename(path))


if __name__ == "__main__":
    main()
