"""The lock that lets one program at a time write to a station's model folder.

Holding it means that ``.deploy.lock`` exists; the inspection program and older
releases take the same folder. The ``owner.json`` inside is what lets the next
deployment clear the lock of one that was killed.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

from picture_tool.dataset_manifest_lock import _cross_process_lock
from picture_tool.operator_job import _process_identity, _read_json_mapping

logger = logging.getLogger(__name__)

DEPLOY_LOCK_NAME = ".deploy.lock"


class DeployLock(NamedTuple):
    path: Path
    lease_id: str


def acquire_deploy_lock(station_dir: Path, timeout_seconds: float) -> DeployLock:
    """Take the lock of ``station_dir``; ``TimeoutError`` if it stays, or may be, held."""
    lock = DeployLock(station_dir / DEPLOY_LOCK_NAME, uuid.uuid4().hex)
    deadline = time.monotonic() + max(timeout_seconds, 0.0)
    while True:
        try:
            lock.path.mkdir()
            break
        except FileExistsError:
            if _owner_is_gone(_read_json_mapping(lock.path / "owner.json")) and _clear_abandoned(lock.path):
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for deploy lock at {lock.path}.") from None
            time.sleep(0.2)
    owner = {
        "schema_version": 1,
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "process_identity": _process_identity(os.getpid()),
        "lease_id": lock.lease_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    try:
        with (lock.path / "owner.json").open("w", encoding="utf-8") as record:
            json.dump(owner, record)
            record.flush()
            os.fsync(record.fileno())  # it has to outlive a power cut
    except OSError:
        shutil.rmtree(lock.path, ignore_errors=True)
        raise
    return lock


def release_deploy_lock(lock: DeployLock) -> None:
    """Give the lock back, unless somebody else holds it by now."""
    for _attempt in range(5):  # a virus scanner or Explorer may have it open
        owner = _read_json_mapping(lock.path / "owner.json")
        if not lock.path.exists() or (owner and owner.get("lease_id") != lock.lease_id):
            return
        try:
            _remove(lock.path, owner)
            return
        except OSError as exc:
            problem = exc
            time.sleep(0.1)
    logger.warning(
        "Deployment lock cleanup was deferred until this program ends: lock_dir=%s error=%s",
        lock.path, problem,
    )


def _remove(path: Path, owner: dict[str, Any]) -> None:
    """Delete the lock, or leave it with its owner: without one it is never cleared."""
    (path / "owner.json").unlink()
    try:
        path.rmdir()
    except OSError:
        (path / "owner.json").write_text(json.dumps(owner), encoding="utf-8")
        raise


def _clear_abandoned(path: Path) -> bool:
    try:
        with _cross_process_lock(path.with_name(".deploy.clearing"), 0):  # one for every account
            # Read and delete in one go: a moment later it may be another deployment's.
            owner = _read_json_mapping(path / "owner.json")
            if not _owner_is_gone(owner):
                return False
            _remove(path, owner)
    except OSError as exc:
        logger.debug("The abandoned lock %s is tried again: %s", path, exc)
        return False
    logger.warning(
        "上次部署沒有正常結束（%s 開始，程序已不存在），已清除殘留的鎖，繼續部署。", owner.get("created_at")
    )
    return True


def _owner_is_gone(owner: dict[str, Any]) -> bool:
    """Only when it is certain; otherwise two deployments would write one station."""
    pid, recorded = owner.get("pid"), str(owner.get("process_identity") or "")
    if owner.get("host") != socket.gethostname() or type(pid) is not int or not 0 < pid < 2**32:
        return False
    # WSL has this computer's name but its own process numbers, and another kind of identity.
    if recorded.partition(":")[0] != _process_identity(os.getpid()).partition(":")[0]:
        return False
    current = _process_identity(pid)  # another one: the number was given to another program
    return bool(current and current != recorded) or _process_has_ended(pid)


def _process_has_ended(pid: int) -> bool:
    """Ask the system; one that it says nothing about counts as running."""
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
        except OSError as exc:
            return isinstance(exc, ProcessLookupError)
        return False
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(0x00101000, False, pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
    if not handle:
        return bool(ctypes.get_last_error() == 87)  # there is no such process
    try:
        # One that ended can still be opened while its launcher holds it, so ask it.
        return kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 0
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))
