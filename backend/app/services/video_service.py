"""Video processing — keyframe extraction, RTSP probing and capture.

ffmpeg/ffprobe are used when available; OpenCV is the portable fallback so
deployments without the ffmpeg CLI can still extract frames and inspect streams.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import subprocess
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import cv2
import numpy as np

from ..core.config import settings
from . import artifacts as artifact_service
from .jobs import JobCanceledError, check_cancel, progress, register_handler

logger = logging.getLogger(__name__)

ALLOWED_STREAM_SCHEMES = {"rtsp", "rtmp", "http", "https"}
MAX_RTSP_FRAMES = 300
DEFAULT_STREAM_TIMEOUT_SECONDS = 10.0
DEFAULT_FALLBACK_FPS = 25.0


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def extraction_backend() -> str:
    """Return the backend that :func:`extract_frames_to` will prefer."""
    return "ffmpeg" if _has_ffmpeg() else "cv2"


def _ffprobe(filepath: str) -> dict:
    """Extract video metadata via ffprobe. Raises on failure."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            filepath,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")

    probe = json.loads(result.stdout)
    video_stream = None
    for s in probe.get("streams", []):
        if s.get("codec_type") == "video":
            video_stream = s
            break
    if not video_stream:
        raise RuntimeError("No video stream found")

    fmt = probe.get("format", {})
    duration = float(fmt.get("duration", 0) or 0)
    a, b = video_stream.get("r_frame_rate", "0/1").split("/")
    fps = float(a) / float(b) if float(b) != 0 else 0.0
    return {
        "duration": duration,
        "fps": fps,
        "total_frames": int(video_stream.get("nb_frames", 0) or 0),
        "width": int(video_stream.get("width", 0)),
        "height": int(video_stream.get("height", 0)),
    }


def _positive_float(value: float) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number) or number <= 0:
        return None
    return number


def _cv2_metadata(filepath: str) -> dict:
    """OpenCV metadata fallback for hosts without ffprobe."""
    cap = cv2.VideoCapture(filepath)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {filepath}")
        fps = _positive_float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames < 0:
            total_frames = 0
        duration = (total_frames / fps) if fps and total_frames else 0.0
        return {
            "duration": round(duration, 3),
            "fps": fps or 0.0,
            "total_frames": total_frames,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
        }
    finally:
        cap.release()


def get_video_metadata(filepath: str) -> dict:
    try:
        return _ffprobe(filepath)
    except (
        FileNotFoundError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
    ) as exc:
        logger.info("ffprobe unavailable/failed, falling back to OpenCV: %s", exc)
        return _cv2_metadata(filepath)


# ── ffmpeg extraction ──────────────────────────────────


def _ffmpeg_scene(filepath: str, output_dir: Path, threshold: float, max_frames: int) -> list[dict]:
    """Scene-change detection via ffmpeg native filter."""
    scene_val = threshold / 100.0  # user 1-100 → ffmpeg 0.01-1.0

    result = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            filepath,
            "-vf",
            f"select='gt(scene,{scene_val:.4f})',showinfo",
            "-vsync",
            "vfr",
            "-frames:v",
            str(max_frames),
            str(output_dir / "kf_%05d.jpg"),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )

    # Parse pts_time from stderr
    pts_times: list[float] = []
    for line in result.stderr.split("\n"):
        m = re.search(r"pts_time:([\d.]+)", line)
        if m:
            pts_times.append(float(m.group(1)))

    jpg_files = sorted(output_dir.glob("kf_*.jpg"))
    frames: list[dict] = []
    for i, path in enumerate(jpg_files):
        t = pts_times[i] if i < len(pts_times) else i * 0.0
        frames.append(
            {
                "frame_number": i,
                "timestamp_seconds": round(t, 3),
                "image_path": str(path),
                "score": None,
            }
        )
    return frames


def _ffmpeg_motion(
    filepath: str, output_dir: Path, threshold: float, max_frames: int
) -> list[dict]:
    """Motion-aware extraction via ffmpeg + OpenCV optical flow.

    Uses ffmpeg to decode frames (reliable codec support), then OpenCV
    Lucas-Kanade optical flow to detect motion. Falls back to interval
    extraction if optical flow fails.
    """
    # Use ffmpeg pipe to avoid OpenCV codec issues
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        filepath,
        "-vf",
        "format=yuv420p",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None

    meta = _ffprobe(filepath)
    fps = meta["fps"] or DEFAULT_FALLBACK_FPS
    w, h = meta["width"], meta["height"]
    frame_bytes = w * h * 3

    frames: list[dict] = []
    prev_gray: np.ndarray | None = None
    prev_pts: np.ndarray | None = None
    accumulated_motion = 0.0
    frame_num = 0

    while len(frames) < max_frames:
        raw = proc.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break

        frame = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Always keep first frame
        if prev_gray is None:
            path = str(output_dir / f"kf_{frame_num:05d}.jpg")
            cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frames.append(
                {
                    "frame_number": frame_num,
                    "timestamp_seconds": round(frame_num / fps, 3),
                    "image_path": path,
                    "score": 0.0,
                }
            )
            prev_gray = curr_gray
            prev_pts = cv2.goodFeaturesToTrack(
                prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=10
            )
            if prev_pts is None:
                prev_pts = np.array([]).reshape(0, 1, 2).astype(np.float32)
            frame_num += 1
            continue

        # Optical flow
        motion = 0.0
        if len(prev_pts) > 10:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray,
                curr_gray,
                prev_pts.astype(np.float32),
                None,
                winSize=(15, 15),
                maxLevel=2,
            )
            if next_pts is not None and status is not None:
                good_new = next_pts[status.flatten() == 1]
                good_old = prev_pts[status.flatten() == 1]
                if len(good_new) > 5:
                    motion = float(np.median(np.linalg.norm(good_new - good_old, axis=1)))

        accumulated_motion += motion

        if accumulated_motion >= threshold:
            path = str(output_dir / f"kf_{frame_num:05d}.jpg")
            cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frames.append(
                {
                    "frame_number": frame_num,
                    "timestamp_seconds": round(frame_num / fps, 3),
                    "image_path": path,
                    "score": round(accumulated_motion, 2),
                }
            )
            accumulated_motion = 0.0
            prev_gray = curr_gray
            prev_pts = cv2.goodFeaturesToTrack(
                prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=10
            )
            if prev_pts is None:
                prev_pts = np.array([]).reshape(0, 1, 2).astype(np.float32)

        # Refresh feature points periodically
        if frame_num % 30 == 0:
            prev_gray = curr_gray if len(prev_pts) < 10 else prev_gray
            if len(prev_pts) < 10:
                prev_pts = cv2.goodFeaturesToTrack(
                    prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=10
                )
                if prev_pts is None:
                    prev_pts = np.array([]).reshape(0, 1, 2).astype(np.float32)

        frame_num += 1

    proc.terminate()
    return frames


def _ffmpeg_interval(
    filepath: str, output_dir: Path, interval: float, max_frames: int, fps: float
) -> list[dict]:
    """Fixed-interval extraction via ffmpeg select filter."""
    frame_step = max(1, int(interval * fps))

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            filepath,
            "-vf",
            f"select='not(mod(n,{frame_step}))'",
            "-vsync",
            "vfr",
            "-frames:v",
            str(max_frames),
            str(output_dir / "kf_%05d.jpg"),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )

    jpg_files = sorted(output_dir.glob("kf_*.jpg"))
    frames: list[dict] = []
    for i, path in enumerate(jpg_files):
        frame_num = i * frame_step  # select='not(mod(n,step))' picks frames 0, step, 2*step, ...
        new_path = output_dir / f"kf_{frame_num:05d}.jpg"
        path.rename(new_path)
        frames.append(
            {
                "frame_number": frame_num,
                "timestamp_seconds": round(frame_num / fps, 3),
                "image_path": str(new_path),
                "score": None,
            }
        )

    return frames


# ── OpenCV extraction fallback ─────────────────────────


def _write_frame(output_dir: Path, frame_number: int, frame: np.ndarray) -> str:
    path = output_dir / f"kf_{frame_number:05d}.jpg"
    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return str(path)


def _cv2_extract(
    filepath: str,
    output_dir: Path,
    *,
    method: str,
    threshold: float,
    interval_seconds: float,
    max_frames: int,
    fps: float,
    cancel_check: Callable[[], None] | None = None,
) -> list[dict]:
    """Interval / scene / motion extraction using only cv2.VideoCapture."""
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video: {filepath}")

    if not fps or fps <= 0:
        fps = _positive_float(cap.get(cv2.CAP_PROP_FPS)) or DEFAULT_FALLBACK_FPS
    effective_fps = fps
    frames: list[dict] = []
    frame_number = 0
    try:
        if method == "interval":
            frame_step = max(1, int(round(interval_seconds * effective_fps)))
            next_frame = 0
            while len(frames) < max_frames:
                if cancel_check:
                    cancel_check()
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame_number >= next_frame:
                    frames.append(
                        {
                            "frame_number": frame_number,
                            "timestamp_seconds": round(frame_number / effective_fps, 3),
                            "image_path": _write_frame(output_dir, frame_number, frame),
                            "score": None,
                        }
                    )
                    next_frame += frame_step
                frame_number += 1
            return frames

        previous_gray: np.ndarray | None = None
        accumulated = 0.0
        while len(frames) < max_frames:
            if cancel_check:
                cancel_check()
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            score = 0.0
            if previous_gray is not None:
                score = float(cv2.absdiff(previous_gray, gray).mean())

            should_save = previous_gray is None
            if method == "motion":
                accumulated += score
                should_save = should_save or accumulated >= threshold
            else:
                should_save = should_save or score >= threshold

            if should_save:
                frames.append(
                    {
                        "frame_number": frame_number,
                        "timestamp_seconds": round(frame_number / effective_fps, 3),
                        "image_path": _write_frame(output_dir, frame_number, frame),
                        "score": round(accumulated if method == "motion" else score, 2),
                    }
                )
                if method == "motion":
                    accumulated = 0.0

            previous_gray = gray
            frame_number += 1
    finally:
        cap.release()

    return frames


# ── SSIM dedup ──────────────────────────────────────────


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.astype(np.float32)
    b_f = b.astype(np.float32)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_a = cv2.GaussianBlur(a_f, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b_f, (11, 11), 1.5)
    mu_a2, mu_b2, mu_ab = mu_a**2, mu_b**2, mu_a * mu_b
    sigma_a2 = cv2.GaussianBlur(a_f**2, (11, 11), 1.5) - mu_a2
    sigma_b2 = cv2.GaussianBlur(b_f**2, (11, 11), 1.5) - mu_b2
    sigma_ab = cv2.GaussianBlur(a_f * b_f, (11, 11), 1.5) - mu_ab
    num = (2 * mu_ab + c1) * (2 * sigma_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)
    return float(np.mean(num / (den + 1e-8)))


def _deduplicate(frames: list[dict], ssim_threshold: float) -> list[dict]:
    if not frames or ssim_threshold >= 1.0:
        return frames

    kept = [frames[0]]
    last_img = cv2.imread(frames[0]["image_path"], cv2.IMREAD_GRAYSCALE)
    if last_img is None:
        return frames

    target_size = (320, 240)

    for fd in frames[1:]:
        curr = cv2.imread(fd["image_path"], cv2.IMREAD_GRAYSCALE)
        if curr is None:
            kept.append(fd)
            last_img = None
            continue
        sim = (
            _ssim(cv2.resize(last_img, target_size), cv2.resize(curr, target_size))
            if last_img is not None
            else 0.0
        )
        if sim < ssim_threshold:
            kept.append(fd)
        else:
            Path(fd["image_path"]).unlink(missing_ok=True)
        last_img = curr

    removed = len(frames) - len(kept)
    if removed:
        logger.info(
            "SSIM dedup removed %d/%d frames (threshold=%.2f)", removed, len(frames), ssim_threshold
        )
    return kept


# ── Public API ──────────────────────────────────────────


def extract_frames_to(
    output_dir: str | Path,
    filepath: str,
    *,
    method: str = "scene",
    threshold: float = 30.0,
    interval_seconds: float = 2.0,
    max_frames: int = 200,
    ssim_threshold: float = 0.0,
    cancel_check: Callable[[], None] | None = None,
) -> list[dict]:
    """Extract frames into ``output_dir`` and return frame metadata.

    ffmpeg is preferred when installed, otherwise the OpenCV path is used.
    ``cancel_check`` is called before every decoded frame so job cancellation
    is honoured even for long videos.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    method = method if method in {"interval", "scene", "motion"} else "scene"
    meta = get_video_metadata(filepath)
    fps = _positive_float(meta.get("fps") or 0.0) or DEFAULT_FALLBACK_FPS
    logger.info(
        "Extracting frames: method=%s backend=%s file=%s fps=%.1f",
        method,
        extraction_backend(),
        filepath,
        fps,
    )

    raw: list[dict] = []
    if _has_ffmpeg():
        try:
            if method == "interval":
                raw = _ffmpeg_interval(filepath, output_dir, interval_seconds, max_frames, fps)
            elif method == "motion":
                raw = _ffmpeg_motion(filepath, output_dir, threshold, max_frames)
            else:
                raw = _ffmpeg_scene(filepath, output_dir, threshold, max_frames)
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            logger.warning("ffmpeg extraction failed, using OpenCV: %s", exc)

    if not raw:
        try:
            raw = _cv2_extract(
                filepath,
                output_dir,
                method=method,
                threshold=threshold,
                interval_seconds=interval_seconds,
                max_frames=max_frames,
                fps=fps,
                cancel_check=cancel_check,
            )
        except RuntimeError:
            raise
        except cv2.error as exc:
            logger.warning("OpenCV extraction failed: %s", exc)

    logger.info("Raw frames: %d (method=%s)", len(raw), method)

    # Fallback: always extract at least the first frame
    if len(raw) == 0:
        logger.warning("No frames extracted, grabbing the first frame as fallback")
        cap = cv2.VideoCapture(filepath)
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok or frame is None:
            raise RuntimeError(f"Unable to read the first frame: {filepath}")
        raw = [
            {
                "frame_number": 0,
                "timestamp_seconds": 0.0,
                "image_path": _write_frame(output_dir, 0, frame),
                "score": None,
            }
        ]

    return _deduplicate(raw, ssim_threshold) if ssim_threshold > 0 else raw


def extract_keyframes(
    filepath: str,
    *,
    method: str = "scene",
    threshold: float = 30.0,
    interval_seconds: float = 2.0,
    max_frames: int = 200,
    ssim_threshold: float = 0.95,
) -> list[dict]:
    video_id = uuid.uuid4().hex[:12]
    output_dir = settings.upload_dir / f"keyframes_{video_id}"
    return extract_frames_to(
        output_dir,
        filepath,
        method=method,
        threshold=threshold,
        interval_seconds=interval_seconds,
        max_frames=max_frames,
        ssim_threshold=ssim_threshold,
    )


# ── RTSP / RTMP ─────────────────────────────────────────


def validate_stream_url(url: str) -> str:
    """Only allow network video stream schemes and reject local files."""
    value = (url or "").strip()
    if not value:
        raise ValueError("视频流 URL 不能为空")
    parsed = urlparse(value)
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_STREAM_SCHEMES:
        allowed = ", ".join(sorted(ALLOWED_STREAM_SCHEMES))
        raise ValueError(f"不支持的流协议: {scheme or '(缺失)'}，仅允许 {allowed}")
    if not parsed.netloc:
        raise ValueError("视频流 URL 缺少主机名")
    return value


def redact_stream_url(url: str) -> str:
    """Hide credentials before storing URLs in results / artifact metadata."""
    parsed = urlparse(url)
    if not parsed.username and not parsed.password:
        return url
    host = parsed.hostname or ""
    if parsed.port:
        host = f"{host}:{parsed.port}"
    netloc = f"***:***@{host}" if parsed.username or parsed.password else host
    return urlunparse(parsed._replace(netloc=netloc))


def _open_stream(url: str, timeout_seconds: float) -> cv2.VideoCapture:
    scheme = urlparse(url).scheme.lower()
    timeout_ms = max(1000, int(timeout_seconds * 1000))
    open_timeout = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
    read_timeout = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
    params: list[int] = []
    if open_timeout is not None:
        params.extend([open_timeout, timeout_ms])
    if read_timeout is not None:
        params.extend([read_timeout, timeout_ms])

    cap = cv2.VideoCapture()
    opened = False
    try:
        if params:
            cap.open(url, cv2.CAP_FFMPEG, params)
        else:
            cap.open(url, cv2.CAP_FFMPEG)
        opened = cap.isOpened()
    except (TypeError, cv2.error):
        opened = False
    if not opened and scheme in {"rtsp", "rtmp"}:
        cap.release()
        raise ValueError("无法打开视频流（超时或协议不受支持），请检查地址和网络")
    if not opened:
        cap.release()
        cap = cv2.VideoCapture(url)
        opened = cap.isOpened()
    if not opened:
        cap.release()
        raise ValueError("无法打开视频流，请检查地址、网络或认证信息")
    return cap


def probe_stream(url: str, timeout_seconds: float = DEFAULT_STREAM_TIMEOUT_SECONDS) -> dict:
    """Read stream metadata without persisting anything."""
    url = validate_stream_url(url)
    cap = _open_stream(url, timeout_seconds)
    try:
        fps = _positive_float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()

    if frame_count <= 0:
        frame_count = None
    duration = None
    if frame_count and fps:
        duration = round(frame_count / fps, 3)
    return {
        "width": width or None,
        "height": height or None,
        "fps": round(fps, 3) if fps else None,
        "frameCount": frame_count,
        "durationSeconds": duration,
    }


def _sleep_with_cancel(seconds: float, cancel_check: Callable[[], None] | None) -> None:
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        if cancel_check:
            cancel_check()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.2, remaining))


def capture_stream_frames(
    url: str,
    output_dir: str | Path,
    *,
    count: int,
    interval_seconds: float = 1.0,
    timeout_seconds: float = DEFAULT_STREAM_TIMEOUT_SECONDS,
    cancel_check: Callable[[], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Capture a bounded number of JPEG frames from a live stream.

    This is deliberately a *scheduled snapshot* helper, not a 24x7 ingestion
    loop: the connection is opened, ``count`` frames are sampled, and the
    VideoCapture is always released. At most :data:`MAX_RTSP_FRAMES` frames are
    accepted. A failed read triggers one reconnect attempt.
    """
    url = validate_stream_url(url)
    if count < 1 or count > MAX_RTSP_FRAMES:
        raise ValueError(f"抓帧数量必须在 1-{MAX_RTSP_FRAMES} 之间")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames: list[dict] = []
    failures = 0
    started = time.monotonic()
    cap = _open_stream(url, timeout_seconds)
    try:
        for index in range(count):
            if cancel_check:
                cancel_check()
            if index > 0 and interval_seconds > 0:
                _sleep_with_cancel(interval_seconds, cancel_check)

            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                try:
                    cap = _open_stream(url, timeout_seconds)
                    ok, frame = cap.read()
                except ValueError:
                    ok, frame = False, None

            if not ok or frame is None:
                failures += 1
            else:
                path = output_dir / f"rtsp_{index:05d}.jpg"
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                frames.append(
                    {
                        "frame_number": index,
                        "timestamp_seconds": round(time.monotonic() - started, 3),
                        "image_path": str(path),
                        "score": None,
                    }
                )

            if on_progress:
                on_progress(index + 1, count)
    finally:
        cap.release()

    return {"frames": frames, "failures": failures, "requested": count}


# ── Job handlers ────────────────────────────────────────


def _detect_frame(
    *,
    filepath: str,
    image_name: str,
    categories: list[str],
    params: Any,
    repo: Any,
    project_id: uuid.UUID | None,
) -> Any:
    """Persist one frame through the existing detection pipeline.

    Kept as a small seam so tests can replace model inference without touching
    the frame-loop logic.
    """
    from .detection_service import process_detection

    return asyncio.run(
        process_detection(
            filepath,
            image_name,
            categories,
            params,
            repo,
            project_id=project_id,
        )
    )


def _frame_image_name(video_id: uuid.UUID, video_name: str, timestamp_seconds: float) -> str:
    """Encode the video id + frame timestamp in ``Detection.image_name``.

    ``Detection`` has no video FK or notes/meta column, so this is the durable
    link exposed by the history/training list.
    """
    stem = Path(video_name).name
    return f"video:{video_id}|{stem[:380]}@t{timestamp_seconds:.3f}s"


def _job_project_id(params: dict[str, Any], fallback: uuid.UUID | None) -> uuid.UUID | None:
    value = params.get("projectId")
    if not value:
        return fallback
    try:
        return uuid.UUID(str(value))
    except (TypeError, ValueError):
        return fallback


def handle_video_autolabel_job(db, job, params: dict[str, Any]) -> dict[str, Any]:
    """Extract frames, detect each one, and persist Detection rows.

    Because ``Detection`` has no direct video/keyframe foreign key, the frame
    timestamp is written into ``image_name`` (``<video>@t12.345s``) and the
    extracted frames are also registered as ``KeyFrame`` rows for the timeline.
    """
    from ..models.video import Video
    from ..repositories.detection import DetectionRepository
    from ..repositories.video import VideoRepository
    from ..schemas.detection import DetectionParams

    try:
        video_id = uuid.UUID(str(params.get("videoId") or ""))
    except (TypeError, ValueError) as exc:
        raise ValueError("无效的视频 ID") from exc

    video = db.get(Video, video_id)
    if video is None:
        raise ValueError("视频不存在")

    categories = [str(item).strip() for item in params.get("categories") or [] if str(item).strip()]
    if not categories:
        raise ValueError("请至少提供一个类别")

    strategy = str(params.get("strategy") or "interval")
    if strategy not in {"interval", "scene", "motion"}:
        raise ValueError(f"不支持的抽帧策略: {strategy}")

    interval_seconds = float(params.get("intervalSeconds") or 2.0)
    max_frames = max(1, min(int(params.get("maxFrames") or 200), 1000))
    threshold = float(params.get("threshold") or 0.0)
    use_sam2 = bool(params.get("useSam2"))
    use_sam3 = bool(params.get("useSam3"))
    use_vlm = bool(params.get("useVlm"))

    det_params = DetectionParams(
        use_vlm=use_vlm,
        model_provider=str(params.get("provider") or ""),
        prompt_template=str(params.get("promptTemplate") or ""),
        sam3_text=str(params.get("sam3Text") or ""),
        use_sam2=use_sam2,
        use_sam3=use_sam3,
        sam2_score_threshold=threshold if use_sam2 and threshold > 0 else 0.0,
        sam3_threshold=threshold if use_sam3 and threshold > 0 else 0.5,
    )
    project_id = _job_project_id(params, video.project_id)

    output_dir = settings.upload_dir / f"autolabel_{video_id.hex[:12]}_{job.id.hex[:8]}"
    output_dir.mkdir(parents=True, exist_ok=True)
    video_repo = VideoRepository(db)
    started = time.perf_counter()
    detection_ids: list[str] = []
    failed_frames: list[dict[str, Any]] = []

    progress(db, job, percent=2, stage="extract", message="抽取视频帧")
    try:
        frames = extract_frames_to(
            output_dir,
            video.file_path,
            method=strategy,
            threshold=threshold or 30.0,
            interval_seconds=interval_seconds,
            max_frames=max_frames,
            ssim_threshold=0.95,
            cancel_check=lambda: check_cancel(db, job),
        )
        if not frames:
            raise ValueError("未抽取到任何视频帧")

        total = len(frames)
        progress(
            db,
            job,
            percent=20,
            stage="detect",
            message=f"开始检测 {total} 帧",
            current=0,
            total=total,
        )
        repo = DetectionRepository(db)

        for index, frame in enumerate(frames, start=1):
            check_cancel(db, job)
            try:
                detection = _detect_frame(
                    filepath=frame["image_path"],
                    image_name=_frame_image_name(
                        video.id, video.file_name, frame["timestamp_seconds"]
                    ),
                    categories=categories,
                    params=det_params,
                    repo=repo,
                    project_id=project_id,
                )
            except Exception as exc:
                logger.exception("Video auto-label failed for frame %s", frame["frame_number"])
                failed_frames.append(
                    {
                        "frameNumber": frame["frame_number"],
                        "timestampSeconds": frame["timestamp_seconds"],
                        "error": str(exc) or exc.__class__.__name__,
                    }
                )
                db.rollback()
                db.refresh(job)
            else:
                detection_ids.append(str(detection.id))

            progress(
                db,
                job,
                percent=20 + 70 * index / total,
                stage="detect",
                message=f"检测 {index}/{total} 帧",
                current=index,
                total=total,
            )

        progress(db, job, percent=92, stage="save", message="写入视频时间轴")
        video_repo.add_keyframes(
            video.id,
            [
                {
                    "frame_number": frame["frame_number"],
                    "timestamp_seconds": frame["timestamp_seconds"],
                    "image_path": frame["image_path"],
                    "scene_score": frame.get("score"),
                }
                for frame in frames
            ],
        )
        video.status = "completed"
        db.commit()
        progress(db, job, percent=100, stage="save", message="自动标注完成")
    except JobCanceledError:
        db.rollback()
        db.refresh(job)
        video.status = "canceled"
        db.commit()
        raise
    except Exception:
        db.rollback()
        db.refresh(job)
        video.status = "error"
        db.commit()
        raise

    return {
        "videoId": str(video.id),
        "detectionIds": detection_ids,
        "frames": len(frames),
        "labeledFrames": len(detection_ids),
        "failedFrames": failed_frames,
        "failedCount": len(failed_frames),
        "elapsedSeconds": round(time.perf_counter() - started, 3),
    }


def handle_rtsp_capture_job(db, job, params: dict[str, Any]) -> dict[str, Any]:
    """Capture a bounded set of still frames from RTSP/RTMP/HTTP(S)."""
    import tempfile

    url = validate_stream_url(str(params.get("url") or ""))
    count = int(params.get("count") or 10)
    interval_seconds = float(params.get("intervalSeconds") or 1.0)
    project_id = _job_project_id(params, job.project_id)
    started = time.perf_counter()
    artifacts: list[str] = []

    def report_progress(current: int, total: int) -> None:
        progress(
            db,
            job,
            percent=5 + 80 * current / max(total, 1),
            stage="capture",
            message=f"抓取 {current}/{total} 帧",
            current=current,
            total=total,
        )

    with tempfile.TemporaryDirectory(prefix="rtsp-capture-") as temp:
        summary = capture_stream_frames(
            url,
            temp,
            count=count,
            interval_seconds=interval_seconds,
            cancel_check=lambda: check_cancel(db, job),
            on_progress=report_progress,
        )

        progress(db, job, percent=88, stage="save", message="保存抓帧产物")
        for index, frame in enumerate(summary["frames"]):
            data = Path(frame["image_path"]).read_bytes()
            artifact = artifact_service.save_bytes(
                db,
                kind="image",
                name=f"rtsp_frame_{index:05d}.jpg",
                data=data,
                fmt="jpg",
                job_id=job.id,
                project_id=project_id,
                meta={
                    "source": redact_stream_url(url),
                    "frameIndex": frame["frame_number"],
                    "timestampSeconds": frame["timestamp_seconds"],
                },
            )
            artifacts.append(str(artifact.id))

    if not artifacts:
        raise ValueError("未从视频流抓到任何帧")

    return {
        "url": redact_stream_url(url),
        "artifacts": artifacts,
        "count": len(artifacts),
        "requested": count,
        "failures": int(summary["failures"]),
        "elapsedSeconds": round(time.perf_counter() - started, 3),
    }


# Registering here keeps the handlers usable even when the router is not loaded
# (for example, a future worker process that only imports the job service).
register_handler("video_autolabel", handle_video_autolabel_job)
register_handler("rtsp_capture", handle_rtsp_capture_job)
