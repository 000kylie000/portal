"""Mirror causal-CD videos from the checkpoint NFS onto the notebook.

The checkpoint export is not mounted here. A read-only NFSv3 client copies
finished MP4 files into the portal runtime so the comparison page can serve them.
"""
from __future__ import annotations

import struct
import os
import threading
import time
from pathlib import Path

HOST = os.environ.get("PORTAL_CHECKPOINT_HOST")
TEMP_HOST = os.environ.get("PORTAL_TEMP_HOST")
TEMP_EXPORT = os.environ.get("PORTAL_TEMP_EXPORT")
if HOST or (TEMP_HOST and TEMP_EXPORT):
    import nfs_ckpt as nfs

PORTAL = Path(__file__).resolve().parent
MIRROR = PORTAL / "runtime" / "causal_checkpoint_mirror"
TEMP_MIRROR = Path(os.environ.get("PORTAL_TEMP_MIRROR", PORTAL / "runtime" / "portal_mirror"))
TEMP_DIRS = (
    "causalcd_ar384base_initpika_400_infer4",
    "causalcd_ar384base_initpika_560_infer4",
    "causalcd_ar384base_initpika_cfg100_infer4",
    "causalcd_ar384base_initpika_cfg560_infer4",
    "causalcd_ar384base_initpika_cfg1700_infer4",
    "causalode_ar384base_initpika_500_infer4",
    "causalode_ar384base_initpika_1000_infer4",
    "causalode_ar384base_initpika_1620_infer4",
    "causalode_ar384base_initpika_2000_infer4",
    "causalode_ar384base_initpika_3000_infer4",
    "causalode_ar384base_initpika_4000_infer4",
)
DIRS = (
    "causalcd_4400_infer1",
    "causalcd_4400_infer2",
    "causalcd_4400_infer6",
    "causalcd_4400_infer_0_30_40_46",
    "causalcd_4400_infer_0_21_34_42",
    "causalcd_4400_infer_0_12_24_36",
    "causalcd_duo_infer4",
    "causalcd_duoforced_infer4",
    "causalcd_duodistill_ar384base_infer4",
    "causalcd_arpika250_infer6",
    "causalcd_arpika800_infer6",
    "causalcd_512base_infer6",
    "causalcd_512basepika_infer6",
    "causalcd_384basepika_infer6",
    "causalcd_ar384base_initpika100_infer4",
    "causalcd_ar384base_initpika100_infer6",
    "causalcd_ar384base_initpika260_infer4",
    "causalcd_ar384base_initpika260_infer6",
    "causalcd_ar384base_initpika_cfg760_infer4",
    "causalcd_512base_initpika500_infer6",
    "causalcd_512base_initpika2000_infer6",
)
REMOTE_PARENT = (
    "kyl",
    "MiniMax-H3-Post-training-ref2va_tf",
    "output",
)
_STARTED = False
_START_LOCK = threading.Lock()


def _mount(host: str, export: str, port: int):
    rpc = nfs.RPC(host, port)
    data = rpc.call(100005, 3, 1, nfs.xdr_str(export))
    status = struct.unpack(">I", data[:4])[0]
    if status != 0:
        raise RuntimeError(f"checkpoint mount status {status}")
    flen = struct.unpack(">I", data[4:8])[0]
    return data[8:8 + flen]


def _getattr(rpc, fh) -> tuple[int, int, int]:
    data = rpc.call(100003, 3, 1, nfs.xdr_bytes(fh))
    status = struct.unpack(">I", data[:4])[0]
    if status != 0:
        raise RuntimeError(f"getattr status {status}")
    size = struct.unpack(">Q", data[24:32])[0]
    mtime_sec, mtime_nsec = struct.unpack(">II", data[72:80])
    return size, mtime_sec, mtime_nsec


def _readdir(rpc, fh) -> list[str]:
    cookie = 0
    cookieverf = b"\x00" * 8
    names: list[str] = []
    for _ in range(32):
        body = nfs.xdr_bytes(fh) + struct.pack(">Q", cookie) + cookieverf + struct.pack(">I", 8192)
        data = rpc.call(100003, 3, 16, body)
        status = struct.unpack(">I", data[:4])[0]
        if status != 0:
            raise RuntimeError(f"readdir status {status}")
        off = nfs.skip_post_op_attr(data, 4)
        cookieverf = data[off:off + 8]
        off += 8
        last = cookie
        while True:
            follows = struct.unpack(">I", data[off:off + 4])[0]
            off += 4
            if not follows:
                break
            off += 8
            nlen = struct.unpack(">I", data[off:off + 4])[0]
            off += 4
            names.append(data[off:off + nlen].decode("utf-8", "replace"))
            off += (nlen + 3) & ~3
            last = struct.unpack(">Q", data[off:off + 8])[0]
            off += 8
        eof = struct.unpack(">I", data[off:off + 4])[0]
        if eof or last == cookie:
            break
        cookie = last
    return names


def _read_file(rpc, fh, size: int, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(".tmp.mp4")
    offset = 0
    chunk = 1024 * 1024
    with temporary.open("wb") as handle:
        while offset < size:
            body = nfs.xdr_bytes(fh) + struct.pack(">QI", offset, min(chunk, size - offset))
            data = rpc.call(100003, 3, 6, body)
            status = struct.unpack(">I", data[:4])[0]
            if status != 0:
                raise RuntimeError(f"read status {status}")
            off = nfs.skip_post_op_attr(data, 4)
            off += 8
            nlen = struct.unpack(">I", data[off:off + 4])[0]
            off += 4
            block = data[off:off + nlen]
            if not block:
                raise RuntimeError(f"empty read at {offset} of {dest.name}")
            handle.write(block)
            offset += len(block)
    if temporary.stat().st_size != size:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"short copy {dest.name}")
    temporary.replace(dest)


def _stable(rpc, fh) -> tuple[int, int, int] | None:
    first = _getattr(rpc, fh)
    if first[0] <= 0:
        return None
    time.sleep(0.4)
    second = _getattr(rpc, fh)
    if first != second:
        return None
    return second


def _sync_export(host, export, port, remote_parent, directories, mirror) -> tuple[int, int]:
    root = _mount(host, export, port)
    rpc = nfs.RPC(host, 2049)
    parent = root
    for part in remote_parent:
        parent = nfs.lookup(rpc, parent, part)
    copied = 0
    skipped = 0
    for dirname in directories:
        try:
            directory = nfs.lookup(rpc, parent, dirname)
        except RuntimeError as exc:
            print(f"checkpoint sync missing {dirname}: {exc}", flush=True)
            continue
        for name in _readdir(rpc, directory):
            if not name.endswith(".mp4"):
                continue
            dest = mirror / dirname / name
            stamp = dest.with_suffix(".ver")
            try:
                fh = nfs.lookup(rpc, directory, name)
                meta = _stable(rpc, fh)
            except RuntimeError as exc:
                print(f"checkpoint sync stat {dirname}/{name}: {exc}", flush=True)
                continue
            if meta is None:
                continue
            token = f"{meta[0]}-{meta[1]}-{meta[2]}"
            if dest.is_file() and stamp.is_file() and stamp.read_text(encoding="utf-8").strip() == token:
                skipped += 1
                continue
            try:
                _read_file(rpc, fh, meta[0], dest)
                stamp.write_text(token + "\n", encoding="utf-8")
                copied += 1
                print(f"checkpoint sync {dirname}/{name}", flush=True)
            except (OSError, RuntimeError) as exc:
                print(f"checkpoint sync failed {dirname}/{name}: {exc}", flush=True)
    return copied, skipped


def sync_once() -> tuple[int, int]:
    if not HOST:
        return 0, 0
    return _sync_export(HOST, nfs.EXPORT, 20048, REMOTE_PARENT, DIRS, MIRROR)


def sync_temp_once() -> tuple[int, int]:
    if not (TEMP_HOST and TEMP_EXPORT):
        return 0, 0
    copied, skipped = _sync_export(TEMP_HOST, TEMP_EXPORT, 2049, ("kyl", "output"), TEMP_DIRS, TEMP_MIRROR)
    quality_copied, quality_skipped = _sync_export(
        TEMP_HOST, TEMP_EXPORT, 2049, ("kyl",), ("h3_480_quality", "h3_480_fp8", "h3_streamrender", "h3_768_query_backend", "h3_768_fa3_full_ab"), TEMP_MIRROR)
    return copied + quality_copied, skipped + quality_skipped


def _loop(sync) -> None:
    while True:
        try:
            sync()
        except Exception as exc:
            print(f"checkpoint sync failed: {exc}", flush=True)
        time.sleep(20)


def start() -> None:
    global _STARTED
    with _START_LOCK:
        if _STARTED:
            return
        _STARTED = True
    if HOST:
        threading.Thread(target=_loop, args=(sync_once,), name="causal-cd-checkpoint-sync", daemon=True).start()
    if TEMP_HOST and TEMP_EXPORT:
        threading.Thread(target=_loop, args=(sync_temp_once,), name="causal-cd-temp-sync", daemon=True).start()


if __name__ == "__main__":
    wrote, skipped = sync_once()
    print(f"copied {wrote} skipped {skipped}", flush=True)
