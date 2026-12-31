"""When a deploy lock left behind may be cleared, and when it may not.

A deployment that was killed left ``.deploy.lock`` on the station, and every
later deployment timed out until someone deleted it by hand. Clearing a lock
that is still held is worse: two deployments would write one station at once.
So every doubtful case here waits, and only a dead owner on this computer is
cleared.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import picture_tool.deploy_lock as deploy_lock
import picture_tool.tasks.deploy as deploy_module
from picture_tool.deploy_lock import DEPLOY_LOCK_NAME, acquire_deploy_lock, release_deploy_lock
from picture_tool.operator_job import _process_identity
from picture_tool.runtime_pair_deployment import deploy_runtime_pair, verify_runtime_pair
from picture_tool.train import anomalib_trainer
from test_deploy_cancel import _config, _run_dir
from test_runtime_pair_deployment import _create_pair, _passing_comparison

SRC = Path(deploy_lock.__file__).resolve().parents[1]

_HOLDER = """
import sys, time
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from picture_tool.deploy_lock import acquire_deploy_lock
acquire_deploy_lock(Path(sys.argv[2]), 5)
print("held", flush=True)
time.sleep(60)
"""

# It has judged the lock and is about to delete it, for as long as the test likes.
_CLEARING = """
import sys, time
sys.path.insert(0, sys.argv[1])
from pathlib import Path
import picture_tool.deploy_lock as deploy_lock
def about_to(*arguments):
    print("ready", flush=True)
    time.sleep(60)
deploy_lock._remove = about_to
deploy_lock.acquire_deploy_lock(Path(sys.argv[2]), 5)
"""

# Enter and leave are written with O_APPEND, so the order in the file is the order in time.
_CONTENDER = """
import os, sys, time
sys.path.insert(0, sys.argv[1])
from pathlib import Path
import picture_tool.deploy_lock as deploy_lock
from picture_tool.deploy_lock import acquire_deploy_lock, release_deploy_lock
station, journal, go = Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
remove = deploy_lock._remove
def dawdle_and_remove(*arguments):  # the computer is busy: the others go on meanwhile
    time.sleep(float(sys.argv[6]))
    remove(*arguments)
deploy_lock._remove = dawdle_and_remove
def note(word):
    handle = os.open(journal, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    os.write(handle, f"{word} {os.getpid()}\\n".encode())
    os.close(handle)
print("ready", flush=True)
for turn in range(int(sys.argv[5])):
    while not (go / str(turn)).exists():
        time.sleep(0.001)
    lock = acquire_deploy_lock(station, 15)
    note("in")
    time.sleep(0.04)  # longer than the one that dawdles
    note("out")
    release_deploy_lock(lock)
"""


@pytest.fixture()
def station(tmp_path: Path) -> Path:
    folder = tmp_path / "models" / "Cable1" / "A" / "yolo"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture()
def start():
    """Start a program that uses the lock; its handle stays open until the test ends."""
    running: list[subprocess.Popen[str]] = []

    def _start(code: str, *arguments: object, **variables: str) -> subprocess.Popen[str]:
        process = subprocess.Popen(
            [sys.executable, "-c", code, str(SRC), *map(str, arguments)],
            stdout=subprocess.PIPE, text=True, env={**os.environ, **variables},
        )
        running.append(process)
        assert process.stdout is not None
        assert process.stdout.readline().strip() in ("held", "ready")
        return process

    yield _start
    for process in running:
        process.kill()
        process.wait()
        if process.stdout is not None:
            process.stdout.close()


def _owner(**changes: object) -> dict[str, object]:
    return {
        "schema_version": 1,
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "process_identity": _process_identity(os.getpid()),
        "lease_id": "0" * 32,
        "created_at": "2026-12-31T01:12:03+00:00",
        **changes,
    }


def _leave_lock(station: Path, owner: object | None) -> Path:
    lock = station / DEPLOY_LOCK_NAME
    lock.mkdir()
    if owner is not None:
        text = owner if isinstance(owner, str) else json.dumps(owner)
        (lock / "owner.json").write_text(text, encoding="utf-8")
    return lock


def _dead_pid() -> int:
    process = subprocess.Popen([sys.executable, "-c", ""])
    process.wait()
    return process.pid


def _contents(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


# -- must wait ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "owner",
    [
        pytest.param(lambda: _owner(), id="this-very-process"),
        pytest.param(lambda: None, id="no-owner"),
        pytest.param(lambda: "", id="empty-file"),
        pytest.param(lambda: '{"pid": 12', id="half-written"),
        pytest.param(lambda: "[1, 2]", id="not-a-mapping"),
        pytest.param(lambda: _owner(pid="soon"), id="pid-is-text"),
        pytest.param(lambda: _owner(pid=None), id="pid-is-missing"),
        pytest.param(lambda: _owner(pid=0), id="pid-is-zero"),
        pytest.param(lambda: _owner(pid=-1), id="pid-is-negative"),
        pytest.param(lambda: _owner(pid=True), id="pid-is-true"),
        pytest.param(lambda: _owner(pid=_dead_pid(), host="another-computer"), id="another-computer"),
        pytest.param(lambda: _owner(pid=_dead_pid(), host=None), id="computer-unknown"),
        pytest.param(lambda: _owner(process_identity=""), id="running-and-never-identified"),
        pytest.param(lambda: _owner(pid=_dead_pid(), process_identity=""), id="never-identified"),
        pytest.param(lambda: _owner(pid=_dead_pid(), process_identity="other-system:1"), id="another-system"),
    ],
)
def test_a_lock_whose_owner_may_be_alive_is_left_alone(station: Path, owner) -> None:
    lock = _leave_lock(station, owner())
    before = _contents(lock)

    with pytest.raises(TimeoutError, match="Timed out waiting for deploy lock"):
        acquire_deploy_lock(station, 0.3)

    assert _contents(lock) == before


def test_a_running_deployment_keeps_its_lock(station: Path, start) -> None:
    start(_HOLDER, station)
    before = _contents(station / DEPLOY_LOCK_NAME)

    with pytest.raises(TimeoutError):
        acquire_deploy_lock(station, 0.5)

    assert _contents(station / DEPLOY_LOCK_NAME) == before
    assert json.loads(before["owner.json"])["pid"] > 0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows refuses to answer")
def test_an_owner_that_may_not_be_queried_counts_as_alive(station: Path) -> None:
    """Like a deployment that an administrator started. Number 4 is Windows itself."""
    identity = _process_identity(4) or "windows-filetime:1"  # an administrator may ask
    lock = _leave_lock(station, _owner(pid=4, process_identity=identity))

    with pytest.raises(TimeoutError):
        acquire_deploy_lock(station, 0.3)

    assert (lock / "owner.json").is_file()


# -- may be cleared ----------------------------------------------------------------


def test_a_lock_left_by_a_killed_deployment_is_cleared(station: Path, start, caplog) -> None:
    """The killed program is still held open here, as its launcher would hold it."""
    holder = start(_HOLDER, station)
    holder.kill()
    holder.wait()
    assert (station / DEPLOY_LOCK_NAME).is_dir()

    with caplog.at_level(logging.WARNING):
        lock = acquire_deploy_lock(station, 5)

    assert "上次部署沒有正常結束" in caplog.text
    assert json.loads((lock.path / "owner.json").read_text(encoding="utf-8"))["pid"] == os.getpid()
    release_deploy_lock(lock)
    assert not lock.path.exists()


def test_a_reused_process_id_is_not_taken_for_the_owner(station: Path) -> None:
    _leave_lock(station, _owner(process_identity=f"{_process_identity(os.getpid())}0"))

    release_deploy_lock(acquire_deploy_lock(station, 2))

    assert not (station / DEPLOY_LOCK_NAME).exists()


def test_two_processes_clearing_at_once_do_not_both_get_the_lock(station: Path, start, tmp_path: Path) -> None:
    """Under two Windows accounts, too: each has a temporary folder of its own."""
    turns, contenders = 10, 4
    go = tmp_path / "go"
    go.mkdir()
    journal = tmp_path / "journal.txt"
    processes = []
    for number in range(contenders):
        own = tmp_path / f"account{number % 2}"
        own.mkdir(exist_ok=True)
        dawdle = 0.02 if number == 0 else 0
        processes.append(
            start(_CONTENDER, station, journal, go, turns, dawdle, TEMP=str(own), TMP=str(own), TMPDIR=str(own))
        )
    dead = _dead_pid()
    started = time.monotonic()

    for turn in range(turns):
        _leave_lock(station, _owner(pid=dead))
        (go / str(turn)).touch()
        wanted = (turn + 1) * contenders * 2
        while time.monotonic() - started < 40:
            if journal.exists() and len(journal.read_text().splitlines()) >= wanted:
                break
            time.sleep(0.005)
        while (station / DEPLOY_LOCK_NAME).exists() and time.monotonic() - started < 40:
            time.sleep(0.005)

    assert [process.wait(20) for process in processes] == [0] * contenders
    lines = [line.split() for line in journal.read_text().splitlines()]
    assert len(lines) == turns * contenders * 2
    for entered, left in zip(lines[::2], lines[1::2], strict=True):
        assert (entered[0], left[0]) == ("in", "out")
        assert entered[1] == left[1], "two deployments were inside at once"


def test_nobody_clears_while_another_windows_account_is_clearing(station: Path, start, tmp_path: Path) -> None:
    """Otherwise that one deletes the lock that this one has just taken."""
    lock = _leave_lock(station, _owner(pid=_dead_pid()))
    start(_CLEARING, station, TEMP=str(tmp_path), TMP=str(tmp_path), TMPDIR=str(tmp_path))

    with pytest.raises(TimeoutError):
        acquire_deploy_lock(station, 0.5)

    assert json.loads((lock / "owner.json").read_text(encoding="utf-8"))["lease_id"] == "0" * 32


def test_the_owner_is_judged_only_once_nobody_else_can_clear(station: Path, monkeypatch) -> None:
    """While this one waited its turn, another cleared the lock and started writing."""
    lock = _leave_lock(station, _owner(pid=_dead_pid()))
    real_guard = deploy_lock._cross_process_lock

    @contextmanager
    def guarded_a_moment_later(path: Path, timeout: float):
        with real_guard(path, timeout):
            (lock / "owner.json").write_text(json.dumps(_owner()), encoding="utf-8")
            yield

    monkeypatch.setattr(deploy_lock, "_cross_process_lock", guarded_a_moment_later)

    with pytest.raises(TimeoutError):
        acquire_deploy_lock(station, 0.3)

    assert json.loads((lock / "owner.json").read_text(encoding="utf-8"))["pid"] == os.getpid()


# -- letting go --------------------------------------------------------------------


def test_release_only_removes_its_own_lock(station: Path) -> None:
    lock = acquire_deploy_lock(station, 1)
    (lock.path / "owner.json").write_text(json.dumps(_owner(lease_id="f" * 32)), encoding="utf-8")

    release_deploy_lock(lock)

    assert json.loads((lock.path / "owner.json").read_text(encoding="utf-8"))["lease_id"] == "f" * 32


def test_a_lock_that_cannot_be_removed_keeps_its_owner(station: Path, monkeypatch, caplog) -> None:
    """Explorer or a virus scanner has the folder open. The next deployment can still clear it."""
    lock = acquire_deploy_lock(station, 1)
    owner = (lock.path / "owner.json").read_text(encoding="utf-8")
    monkeypatch.setattr(Path, "rmdir", lambda path: (_ for _ in ()).throw(PermissionError("in use")))

    with caplog.at_level(logging.WARNING):
        release_deploy_lock(lock)

    assert "Deployment lock cleanup was deferred" in caplog.text
    assert json.loads((lock.path / "owner.json").read_text(encoding="utf-8")) == json.loads(owner)


def test_a_lock_that_is_busy_for_a_moment_is_still_removed(station: Path, monkeypatch, caplog) -> None:
    """A virus scanner looks at the folder just then."""
    lock = acquire_deploy_lock(station, 1)
    real_rmdir, refused = Path.rmdir, []

    def busy_twice(path: Path) -> None:
        if len(refused) < 2:
            refused.append(path)
            raise PermissionError("in use")
        real_rmdir(path)

    monkeypatch.setattr(Path, "rmdir", busy_twice)
    release_deploy_lock(lock)

    assert len(refused) == 2
    assert not lock.path.exists()
    assert caplog.text == ""


def test_a_scanner_that_opens_the_new_record_leaves_no_lock_behind(station: Path, monkeypatch) -> None:
    """It opens a new file for a moment, and Windows then refuses to rename or delete that file."""
    real_replace, opened = os.replace, []

    def scanned(source, target) -> None:
        opened.append(open(source, "rb"))
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", scanned)
    try:
        release_deploy_lock(acquire_deploy_lock(station, 1))
    finally:
        for handle in opened:
            handle.close()

    assert not (station / DEPLOY_LOCK_NAME).exists()


def test_a_lock_that_cannot_name_its_owner_is_not_kept(station: Path, monkeypatch) -> None:
    """With a full disk the deployment fails; the next one must not wait for it."""
    def full(handle: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", full)

    with pytest.raises(OSError, match="No space left"):
        acquire_deploy_lock(station, 1)

    assert not (station / DEPLOY_LOCK_NAME).exists()


def test_a_lock_removed_by_hand_is_not_an_error(station: Path, caplog) -> None:
    lock = acquire_deploy_lock(station, 1)
    (lock.path / "owner.json").unlink()
    lock.path.rmdir()

    release_deploy_lock(lock)

    assert caplog.text == ""


# -- the three ways to deploy ------------------------------------------------------


def _deploy_retrain(tmp_path: Path, monkeypatch):
    def verified(runtime: Path, training: Path, **_options):
        return verify_runtime_pair(runtime, training, comparison_runner=_passing_comparison)

    monkeypatch.setattr(deploy_module, "verify_runtime_pair", verified)
    _run_dir(tmp_path)
    config = _config(tmp_path)
    config["yolo_training"]["deploy"]["lock_timeout"] = 0.3
    return tmp_path / "models/PCBA1/A/yolo", lambda: deploy_module.run_deploy(config, SimpleNamespace())


def _deploy_pair(tmp_path: Path, monkeypatch):
    runtime, training = _create_pair(tmp_path)
    verification = verify_runtime_pair(runtime, training, comparison_runner=_passing_comparison)
    return tmp_path / "models/Cable1/A/yolo", lambda: deploy_runtime_pair(
        verification, inference_models_dir=tmp_path / "models", product="Cable1", area="A", lock_timeout=0.3
    )


def _deploy_anomalib(tmp_path: Path, monkeypatch):
    checkpoint = tmp_path / "run" / "weights" / "lightning" / "model.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("checkpoint", encoding="utf-8")
    monkeypatch.setattr(anomalib_trainer.anomalib_compat, "compute_stamp", lambda *_a, **_k: {"artifact_schema": 2})
    real = deploy_lock.acquire_deploy_lock
    monkeypatch.setattr(deploy_lock, "acquire_deploy_lock", lambda folder, timeout_seconds: real(folder, 0.3))
    return tmp_path / "models/PCBA1/B/anomalib", lambda: anomalib_trainer.deploy_anomalib_run(
        tmp_path / "run", inference_root=tmp_path, product="PCBA1", area="B", allow_unvalidated=True, force=True
    )


def _station_files(station: Path) -> dict[str, bytes]:
    return {
        path.relative_to(station).as_posix(): path.read_bytes()
        for path in station.rglob("*") if path.is_file()
    }


@pytest.fixture(params=[_deploy_retrain, _deploy_pair, _deploy_anomalib])
def deployment(request, tmp_path: Path, monkeypatch):
    station, deploy = request.param(tmp_path, monkeypatch)
    station.mkdir(parents=True)
    (station / "config.yaml").write_text(yaml.safe_dump({"weights": "old.onnx"}), encoding="utf-8")
    return station, deploy


def test_every_deployment_goes_on_after_a_killed_one(deployment) -> None:
    station, deploy = deployment
    _leave_lock(station, _owner(pid=_dead_pid()))
    before = _station_files(station)

    deploy()

    assert not (station / DEPLOY_LOCK_NAME).exists()
    assert _station_files(station)["config.yaml"] != before["config.yaml"]


def test_every_deployment_waits_for_a_lock_without_an_owner(deployment) -> None:
    """The inspection program is switching versions, or an older release is deploying."""
    station, deploy = deployment
    _leave_lock(station, None)
    before = _station_files(station)

    with pytest.raises((TimeoutError, RuntimeError), match="Timed out waiting for deploy lock"):
        deploy()

    assert _station_files(station) == before
    assert (station / DEPLOY_LOCK_NAME).is_dir()
