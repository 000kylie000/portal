"""Lossless faststart copies for causal-ODE playback.

Original MP4 files keep moov after mdat, so a player has to read the tail before
the first frame. Copies are written beside the portal and swapped in only after
the index is at the front. Source files are left untouched.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

PORTAL = Path(__file__).resolve().parent
OUTPUT = PORTAL.parent / "MiniMax-H3-Post-training-ref2va_tf" / "output"
SYN4K_LORA5000 = Path(
    os.environ.get("PORTAL_SYN4K_OUTPUT", PORTAL.parent / "FastVideo" / "data/inference/output/comprehensive_results/syn4k_lora384_context10_5000")
)
PIKA6_BENCH = PORTAL.parent / "h3_add_pika_6steplora" / "output" / "comprehensive_bench_ar_pika6"
AR_FORCED4 = OUTPUT / "ar_forced4step_fixt"
CACHE = PORTAL / "runtime" / "causal_ode_faststart"
FFMPEG = os.environ.get(
    "FFMPEG",
    shutil.which("ffmpeg") or "ffmpeg",
)
_STARTED = False
_START_LOCK = threading.Lock()


def revision(path: Path) -> str:
    stat = path.stat()
    return f"{stat.st_mtime_ns}-{stat.st_size}"


def copy_path(version_id: str, case_id: str) -> Path:
    return CACHE / version_id / f"{case_id}.mp4"


def ready_copy(version_id: str, case_id: str, source: Path) -> Path | None:
    cached = copy_path(version_id, case_id)
    stamp = cached.with_suffix(".ver")
    if not cached.is_file() or not stamp.is_file():
        return None
    try:
        current = revision(source)
    except OSError:
        return None
    if stamp.read_text(encoding="utf-8").strip() != current:
        return None
    return cached


def _moov_before_mdat(path: Path) -> bool:
    size = path.stat().st_size
    offset = 0
    saw_moov = False
    with path.open("rb") as handle:
        while offset + 8 <= size:
            handle.seek(offset)
            header = handle.read(8)
            if len(header) < 8:
                return False
            length = int.from_bytes(header[:4], "big")
            name = header[4:8]
            header_len = 8
            if length == 1:
                length = int.from_bytes(handle.read(8), "big")
                header_len = 16
            if length < header_len:
                return False
            if name == b"moov":
                saw_moov = True
            elif name == b"mdat":
                return saw_moov
            offset += length
    return False


def _stable(path: Path) -> bool:
    try:
        first = path.stat()
    except OSError:
        return False
    if first.st_size <= 0:
        return False
    if time.time() - first.st_mtime > 30:
        return True
    time.sleep(1.0)
    try:
        second = path.stat()
    except OSError:
        return False
    return first.st_size == second.st_size and first.st_mtime_ns == second.st_mtime_ns and second.st_size > 0


def _remux(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(".tmp.mp4")
    if temporary.exists():
        temporary.unlink()
    command = [
        FFMPEG, "-nostdin", "-y", "-i", str(source),
        "-map", "0", "-c", "copy", "-movflags", "+faststart", str(temporary),
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not _moov_before_mdat(temporary):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"faststart remux left moov after mdat: {source}")
    os.replace(temporary, dest)


def prepare_once() -> tuple[int, int]:
    """Return (written, skipped)."""
    if not OUTPUT.is_dir() or not Path(FFMPEG).is_file():
        return 0, 0
    written = 0
    skipped = 0
    sources = [(path, path.parent.parent.name, path.parent.name) for path in sorted(OUTPUT.glob("causalode_*/*/output_ode.mp4"))]
    sources.extend(
        (path, path.parent.name, path.stem)
        for path in sorted(OUTPUT.glob("causalcd_*/*.mp4"))
    )
    mirror = PORTAL / "runtime" / "causal_checkpoint_mirror"
    if mirror.is_dir():
        sources.extend(
            (path, path.parent.name, path.stem)
            for path in sorted(mirror.glob("causalcd_*/*.mp4"))
        )
    if SYN4K_LORA5000.is_dir():
        sources.extend(
            (path, SYN4K_LORA5000.name, path.stem)
            for path in sorted(SYN4K_LORA5000.glob("*.mp4"))
        )
    if PIKA6_BENCH.is_dir():
        sources.extend(
            (path, PIKA6_BENCH.name, path.stem)
            for path in sorted(PIKA6_BENCH.glob("*.mp4"))
        )
    if AR_FORCED4.is_dir():
        sources.extend(
            (path, AR_FORCED4.name, path.parent.name)
            for path in sorted(AR_FORCED4.glob("*/output_ode.mp4"))
        )
    for source, version_id, case_id in sources:
        dest = copy_path(version_id, case_id)
        stamp = dest.with_suffix(".ver")
        try:
            current = revision(source)
        except OSError:
            continue
        if dest.is_file() and stamp.is_file() and stamp.read_text(encoding="utf-8").strip() == current:
            skipped += 1
            continue
        if not _stable(source):
            continue
        lock_path = dest.with_suffix(".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        try:
            os.close(fd)
            _remux(source, dest)
            stamp.write_text(current + "\n", encoding="utf-8")
            written += 1
            print(f"faststart {version_id}/{case_id}", flush=True)
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            print(f"faststart failed {version_id}/{case_id}: {exc}", flush=True)
        finally:
            lock_path.unlink(missing_ok=True)
    return written, skipped


def _loop() -> None:
    while True:
        try:
            prepare_once()
        except Exception as exc:
            print(f"faststart scan failed: {exc}", flush=True)
        time.sleep(30)


def start() -> None:
    global _STARTED
    with _START_LOCK:
        if _STARTED:
            return
        _STARTED = True
    threading.Thread(target=_loop, name="causal-ode-faststart", daemon=True).start()


if __name__ == "__main__":
    wrote, skipped = prepare_once()
    print(f"wrote {wrote} skipped {skipped}", flush=True)
