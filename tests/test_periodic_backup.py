"""Deterministic acceptance matrix for process-local periodic backups.

The tests use real LCMEngine construction and production backup entry points.
Interleavings are controlled with Events; no correctness assertion depends on a
sleep.  Every test has bounded waits and the autouse fixture proves teardown.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
import hermes_lcm.periodic_backup as pb


@pytest.fixture(autouse=True)
def clean_registry():
    pb._reset_registry_for_tests()
    yield
    pb._reset_registry_for_tests()
    assert not [
        thread
        for thread in threading.enumerate()
        if thread.name.startswith("lcm-periodic-backup")
    ]


def _private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    return path


def _config(tmp_path: Path, **overrides) -> tuple[LCMConfig, Path, Path]:
    home = _private_dir(tmp_path / "home")
    root = _private_dir(home / "lcm-large-outputs")
    destination = _private_dir(tmp_path / "backup")
    values = {
        "database_path": str(tmp_path / "lcm.db"),
        "periodic_backup_enabled": True,
        "periodic_backup_interval_seconds": 3600.0,
        "periodic_backup_keep_last": 2,
        "periodic_backup_destination": str(destination),
    }
    values.update(overrides)
    return LCMConfig(**values), home, root


def _blocking_worker(monkeypatch, *, ignore_cancel: bool = False):
    entered = threading.Event()
    exit_worker = threading.Event()
    calls: list[str] = []

    def blocked(snapshot, *, cancel, fault_hook=None):
        calls.append(snapshot.worker_token)
        entered.set()
        if ignore_cancel:
            assert exit_worker.wait(2)
        else:
            cancel.wait(2)
        raise pb.PublicationCancelled("test worker exit")

    monkeypatch.setattr(pb, "run_periodic_backup", blocked)
    return entered, exit_worker, calls


def _snapshot(engine: LCMEngine) -> pb.BackupSnapshot:
    source_key = str(Path(engine._store.db_path).resolve(strict=True))
    with pb._REGISTRY_LOCK:
        return pb._snapshot_locked(pb._SOURCES[source_key])


def _namespace(snapshot: pb.BackupSnapshot) -> Path:
    return pb._source_namespace(snapshot, create=False)


def _publish(original_run, snapshot, *, hook=None):
    return original_run(snapshot, cancel=threading.Event(), fault_hook=hook)


def _pointer_bytes(snapshot: pb.BackupSnapshot) -> bytes | None:
    pointer = _namespace(snapshot) / "latest-good.json"
    return pointer.read_bytes() if pointer.exists() and pointer.is_file() else None


def _generation_names(snapshot: pb.BackupSnapshot) -> list[str]:
    namespace = _namespace(snapshot)
    if not namespace.exists():
        return []
    return sorted(
        entry.name for entry in namespace.iterdir()
        if entry.name.startswith("generation-") and entry.is_dir()
    )


def test_default_off_has_no_backup_record_thread_or_filesystem_io(tmp_path):
    missing_destination = tmp_path / "must-not-exist"
    engine = LCMEngine(
        config=LCMConfig(
            database_path=str(tmp_path / "disabled.db"),
            periodic_backup_enabled=False,
            periodic_backup_destination=str(missing_destination),
        )
    )
    try:
        assert engine._periodic_backup_registration.status == "disabled"
        assert engine._periodic_backup_lease_handle is None
        assert pb._SOURCES == {}
        assert not missing_destination.exists()
        engine._store.append("s", {"role": "user", "content": "available"})
    finally:
        engine.shutdown()


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("periodic_backup_interval_seconds", 0, "invalid_interval"),
        ("periodic_backup_interval_seconds", float("inf"), "invalid_interval"),
        ("periodic_backup_interval_seconds", "not-a-number", "invalid_interval"),
        ("periodic_backup_keep_last", 0, "invalid_keep_last"),
        ("periodic_backup_keep_last", 1.5, "invalid_keep_last"),
        ("periodic_backup_destination", "", "invalid_destination"),
    ],
)
def test_invalid_configuration_is_typed_and_engine_remains_usable(
    tmp_path, monkeypatch, field, value, reason
):
    config, home, _root = _config(tmp_path)
    setattr(config, field, value)
    engine = LCMEngine(config=config, hermes_home=str(home))
    try:
        assert engine._periodic_backup_registration == pb.Registration("error", reason)
        assert engine._periodic_backup_lease_handle is None
        assert pb._SOURCES == {}
        assert engine._store.append("s", {"role": "user", "content": reason}) > 0
    finally:
        engine.shutdown()


def test_strict_backup_environment_values_are_not_coerced(monkeypatch):
    monkeypatch.setenv("LCM_PERIODIC_BACKUP_ENABLED", "true")
    monkeypatch.setenv("LCM_PERIODIC_BACKUP_INTERVAL_SECONDS", "bogus")
    monkeypatch.setenv("LCM_PERIODIC_BACKUP_KEEP_LAST", "2.5")
    config = LCMConfig.from_env()
    assert config.periodic_backup_enabled == "true"
    assert config.periodic_backup_interval_seconds == "bogus"
    assert config.periodic_backup_keep_last == "2.5"


def test_accepted_max_finite_interval_keeps_real_worker_active(tmp_path, monkeypatch):
    completed = threading.Event()
    failures: list[type[BaseException]] = []

    def one_backup(snapshot, *, cancel, fault_hook=None):
        completed.set()
        return {}

    def capture(args: threading.ExceptHookArgs) -> None:
        failures.append(args.exc_type)

    monkeypatch.setattr(pb, "run_periodic_backup", one_backup)
    monkeypatch.setattr(threading, "excepthook", capture)
    config, home, _root = _config(
        tmp_path,
        periodic_backup_interval_seconds=sys.float_info.max,
    )
    engine = LCMEngine(config=config, hermes_home=str(home))
    try:
        assert completed.wait(2)
        key = str(Path(engine._store.db_path).resolve(strict=True))
        status = pb.periodic_backup_source_status(key)
        assert failures == []
        assert status and status["state"] == "ACTIVE" and status["worker_alive"]
    finally:
        engine.shutdown()


def test_r2_compatible_clone_shares_one_source_root_and_worker(tmp_path, monkeypatch):
    entered, _exit, calls = _blocking_worker(monkeypatch)
    config, home, _root = _config(tmp_path)
    first = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    clone = first.clone_for_agent()
    try:
        key = str(Path(first._store.db_path).resolve())
        status = pb.periodic_backup_source_status(key)
        assert status is not None
        assert status["state"] == "ACTIVE"
        assert status["lease_count"] == 2
        assert status["worker_alive"]
        assert len(calls) == 1
        assert clone._periodic_backup_lease_handle != first._periodic_backup_lease_handle
        assert clone._periodic_backup_registration.status == "active"
    finally:
        clone.shutdown()
        first.shutdown()


def test_n1_different_root_rebind_suspends_source_and_never_readmits(tmp_path, monkeypatch):
    entered, _exit, _calls = _blocking_worker(monkeypatch)
    config, home, _root = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    original_handle = engine._periodic_backup_lease_handle
    other_home = _private_dir(tmp_path / "other-home")
    _private_dir(other_home / "lcm-large-outputs")

    assert engine._rebind_storage_for_home(str(other_home))
    key = str(Path(engine._store.db_path).resolve())
    suspended = pb.periodic_backup_source_status(key)
    assert suspended is not None
    assert suspended["state"] == "SUSPENDED"
    assert suspended["root_continuity"] == "broken"
    assert suspended["epoch"] >= 1
    assert engine._periodic_backup_lease_handle == original_handle
    assert engine._periodic_backup_registration.status == "suspended"

    registration, handle = pb.acquire_backup_lease(engine)
    assert registration.status == "suspended"
    assert handle is None
    engine.shutdown()


def test_root_pin_survives_shared_leases_and_draining_worker(tmp_path, monkeypatch):
    entered, exit_worker, _ = _blocking_worker(monkeypatch, ignore_cancel=True)
    config, home, root = _config(tmp_path)
    pin_root = pb._pin_root
    released = []

    def trace_pin(candidate, pin):
        pin_root(candidate, pin)
        pin.callback(released.append, candidate)

    monkeypatch.setattr(pb, "_pin_root", trace_pin)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    key = _snapshot(engine).source_key
    first = pb._SOURCES[key].candidate
    try:
        (root / "payload").write_bytes(b"new content")
        registration, extra = pb.acquire_backup_lease(engine)
        assert registration.status == "active" and extra is not None
        pb.release_backup_lease(extra)
        engine.shutdown()
        assert len(released) == 1 and released[0] is not first
    finally:
        exit_worker.set()
        engine.shutdown()
    pb._reset_registry_for_tests()
    assert len(released) == 2 and released[1] is first


def test_descriptor_exhaustion_rejects_only_new_lease(tmp_path, monkeypatch):
    entered, exit_worker, _ = _blocking_worker(monkeypatch)
    config, home, _ = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    pin_root = pb._pin_root
    attempts = []

    def fail_pin(candidate, pin):
        def exhausted(path, *args):
            attempts.append(path)
            raise OSError(errno.EMFILE, "descriptor limit")

        with monkeypatch.context() as fault:
            if os.name == "nt":
                fault.setattr(Path, "lstat", exhausted)
            else:
                fault.setattr(os, "open", exhausted)
            pin_root(candidate, pin)

    try:
        assert entered.wait(2)
        snapshot = _snapshot(engine)
        owner = pb._SOURCES[snapshot.source_key]
        with monkeypatch.context() as fault:
            fault.setattr(pb, "_pin_root", fail_pin)
            registration, handle = pb.acquire_backup_lease(engine)
        assert attempts == [snapshot.root_path]
        assert handle is None and registration.status == "error"
        assert not owner.cancel.is_set()
        retry, extra = pb.acquire_backup_lease(engine)
        assert retry.status == "active" and extra is not None
        pb.release_backup_lease(extra)
    finally:
        exit_worker.set()
        engine.shutdown()


def test_replaced_root_after_candidate_validation_suspends_owner(tmp_path, monkeypatch):
    entered, exit_worker, _ = _blocking_worker(monkeypatch)
    config, home, root = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    build = pb.build_backup_candidate
    moved = root.with_name("original-root")

    def swap_after_validation(owner):
        candidate = build(owner)
        root.rename(moved)
        _private_dir(root)
        assert not root.samefile(moved)
        return candidate

    monkeypatch.setattr(pb, "build_backup_candidate", swap_after_validation)
    try:
        registration, handle = pb.acquire_backup_lease(engine)
        assert moved.is_dir()
        assert registration.status == "suspended"
        assert handle is None
    finally:
        exit_worker.set()
        engine.shutdown()


def test_r1_deleted_recreated_root_does_not_restore_authority(tmp_path, monkeypatch):
    entered, exit_worker, _calls = _blocking_worker(monkeypatch, ignore_cancel=True)
    config, home, root = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    old_observation = _snapshot(engine).root_observation
    shutil.rmtree(root)
    _private_dir(root)
    if sys.platform == "linux":
        # The live source must keep the unlinked inode from being recycled.
        replacement = root.stat()
        assert (replacement.st_dev, replacement.st_ino) != old_observation

    registration, handle = pb.acquire_backup_lease(engine)
    assert registration.status == "suspended"
    assert handle is None
    key = str(Path(engine._store.db_path).resolve())
    status = pb.periodic_backup_source_status(key)
    assert status and status["root_continuity"] == "broken"
    # Even an injected equal observation cannot convert the terminal tombstone.
    with pb._REGISTRY_LOCK:
        pb._SOURCES[key].candidate = pb.BackupCandidate(
            **{
                **pb._SOURCES[key].candidate.__dict__,
                "root_observation": old_observation,
            }
        )
    registration, handle = pb.acquire_backup_lease(engine)
    assert registration.status == "suspended"
    assert handle is None
    engine.shutdown()
    exit_worker.set()


def test_l1_only_exact_handle_releases_and_conflict_cannot_release_owner(tmp_path, monkeypatch):
    entered, _exit, _calls = _blocking_worker(monkeypatch)
    config, home, _root = _config(tmp_path)
    owner = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    key = str(Path(owner._store.db_path).resolve())
    pb.release_backup_lease(owner._periodic_backup_registration)  # presentation is inert
    assert pb.periodic_backup_source_status(key)["lease_count"] == 1

    conflicting = LCMEngine(
        config=LCMConfig(
            **{**config.__dict__, "periodic_backup_keep_last": 99}
        ),
        hermes_home=str(home),
    )
    try:
        assert conflicting._periodic_backup_registration.reason == "policy_conflict"
        assert conflicting._periodic_backup_lease_handle is None
        assert pb.periodic_backup_source_status(key)["lease_count"] == 1
    finally:
        conflicting.shutdown()
        assert pb.periodic_backup_source_status(key)["lease_count"] == 1
        owner.shutdown()
        pb.release_backup_lease(owner._periodic_backup_lease_handle)


@pytest.mark.parametrize("source_state", ["ACTIVE", "STOPPING", "SUSPENDED", "ERROR"])
def test_l2_policy_conflict_precedes_state_and_never_creates_a_second_source(
    tmp_path, monkeypatch, source_state
):
    entered, _exit, _calls = _blocking_worker(monkeypatch)
    config, home, _root = _config(tmp_path)
    owner = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    key = str(Path(owner._store.db_path).resolve())
    with pb._REGISTRY_LOCK:
        source = pb._SOURCES[key]
        source.state = source_state
        if source_state == "SUSPENDED":
            source.root_continuity = "broken"
    conflicting = LCMEngine(
        config=LCMConfig(
            **{**config.__dict__, "periodic_backup_interval_seconds": 99.0}
        ),
        hermes_home=str(home),
    )
    try:
        assert conflicting._periodic_backup_registration == pb.Registration(
            "error", "policy_conflict"
        )
        assert conflicting._periodic_backup_lease_handle is None
        assert list(pb._SOURCES) == [key]
        assert pb.periodic_backup_source_status(key)["lease_count"] == 1
    finally:
        conflicting.shutdown()
        owner.shutdown()


def test_n2_delayed_stop_admits_pending_and_starts_one_successor(tmp_path, monkeypatch):
    entered, exit_worker, calls = _blocking_worker(monkeypatch, ignore_cancel=True)
    config, home, _root = _config(tmp_path)
    first = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    first.shutdown()
    key = str(Path(first._store.db_path).resolve())
    assert pb.periodic_backup_source_status(key)["state"] == "STOPPING"

    second = LCMEngine(config=config, hermes_home=str(home))
    third = LCMEngine(config=config, hermes_home=str(home))
    try:
        assert second._periodic_backup_registration.status == "pending"
        assert third._periodic_backup_registration.status == "pending"
        third.shutdown()  # exact cancellation leaves second pending
        assert pb.periodic_backup_source_status(key)["lease_count"] == 1
        exit_worker.set()
        deadline = time.monotonic() + 2
        while len(calls) < 2 and time.monotonic() < deadline:
            threading.Event().wait(0.01)
        assert len(calls) == 2
        status = pb.periodic_backup_source_status(key)
        assert status and status["state"] == "ACTIVE" and status["lease_count"] == 1
    finally:
        second.shutdown()


def test_n2_source_slot_is_retained_until_old_worker_actual_exit(tmp_path, monkeypatch):
    first_entered = threading.Event()
    successor_entered = threading.Event()
    let_body_return = threading.Event()
    finalizer_entered = threading.Event()
    let_thread_exit = threading.Event()
    calls: list[str] = []

    def controlled(snapshot, *, cancel, fault_hook=None):
        calls.append(snapshot.worker_token)
        if len(calls) == 1:
            first_entered.set()
            assert let_body_return.wait(2)
            return {}
        successor_entered.set()
        cancel.wait(2)
        raise pb.PublicationCancelled("successor stop")

    real_finished = pb._worker_finished
    old_worker: list[threading.Thread] = []

    def pause_in_finalizer(source_key, worker_token, worker):
        real_finished(source_key, worker_token, worker)
        if old_worker and worker is old_worker[0]:
            finalizer_entered.set()
            assert let_thread_exit.wait(2)

    monkeypatch.setattr(pb, "run_periodic_backup", controlled)
    monkeypatch.setattr(pb, "_worker_finished", pause_in_finalizer)
    config, home, _root = _config(tmp_path)
    first = LCMEngine(config=config, hermes_home=str(home))
    second = None
    try:
        assert first_entered.wait(2)
        key = str(Path(first._store.db_path).resolve(strict=True))
        with pb._REGISTRY_LOCK:
            old_worker.append(pb._SOURCES[key].worker)
        first.shutdown()
        let_body_return.set()
        assert finalizer_entered.wait(2)
        assert old_worker[0].is_alive()

        second = LCMEngine(config=config, hermes_home=str(home))
        assert second._periodic_backup_registration.status == "pending"
        assert not successor_entered.wait(0.05)
        with pb._REGISTRY_LOCK:
            assert pb._SOURCES[key].worker is old_worker[0]
        workers = [
            thread
            for thread in threading.enumerate()
            if thread.is_alive()
            and thread.name.startswith("lcm-periodic-backup-")
            and "watcher" not in thread.name
        ]
        assert workers == old_worker

        let_thread_exit.set()
        assert successor_entered.wait(2)
        old_worker[0].join(2)
        assert not old_worker[0].is_alive()
        status = pb.periodic_backup_source_status(key)
        assert status and status["state"] == "ACTIVE" and status["worker_alive"]
    finally:
        let_body_return.set()
        let_thread_exit.set()
        if second is not None:
            second.shutdown()


def test_pending_all_cancelled_prevents_successor(tmp_path, monkeypatch):
    entered, exit_worker, calls = _blocking_worker(monkeypatch, ignore_cancel=True)
    config, home, _root = _config(tmp_path)
    first = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    first.shutdown()
    second = LCMEngine(config=config, hermes_home=str(home))
    second.shutdown()
    exit_worker.set()
    pb._reset_registry_for_tests()
    assert len(calls) == 1


@pytest.mark.parametrize("fault_name", ["initial", "watcher", "successor"])
def test_n4_thread_start_faults_are_typed_usable_and_leak_free(
    tmp_path, monkeypatch, fault_name
):
    entered, exit_worker, _calls = _blocking_worker(monkeypatch, ignore_cancel=True)
    real_start = threading.Thread.start
    armed = {"value": True}

    def start(thread):
        name = thread.name
        should_fail = (
            (fault_name == "initial" and name.startswith("lcm-periodic-backup-") and "watcher" not in name and "successor" not in name)
            or (fault_name == "watcher" and "backup-watcher" in name)
            or (fault_name == "successor" and "backup-successor" in name)
        )
        if armed["value"] and should_fail:
            armed["value"] = False
            raise RuntimeError(f"{fault_name}-start")
        return real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    config, home, _root = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    key = str(Path(engine._store.db_path).resolve())
    if fault_name == "initial":
        assert engine._periodic_backup_registration.status == "error"
        assert "worker_start_failed" in engine._periodic_backup_registration.reason
        assert engine._store.append("s", {"role": "user", "content": "usable"}) > 0
        engine.shutdown()
        return

    assert entered.wait(2)
    engine.shutdown()
    if fault_name == "watcher":
        status = pb.periodic_backup_source_status(key)
        assert status and status["state"] == "ERROR"
        exit_worker.set()
        return

    pending = LCMEngine(config=config, hermes_home=str(home))
    armed["value"] = True
    exit_worker.set()
    deadline = time.monotonic() + 2
    status = None
    while time.monotonic() < deadline:
        status = pb.periodic_backup_source_status(key)
        if status and status["state"] == "ERROR":
            break
        threading.Event().wait(0.01)
    assert status and status["state"] == "ERROR"
    assert "worker_start_failed" in status["last_error"]
    assert pending._store.append("s", {"role": "user", "content": "usable"}) > 0
    pending.shutdown()


def test_n4_watcher_start_fault_retains_slot_until_actual_exit(tmp_path, monkeypatch):
    first_entered = threading.Event()
    successor_entered = threading.Event()
    let_body_return = threading.Event()
    finalizer_entered = threading.Event()
    let_thread_exit = threading.Event()
    calls = 0

    def controlled(snapshot, *, cancel, fault_hook=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            first_entered.set()
            assert let_body_return.wait(2)
            return {}
        successor_entered.set()
        cancel.wait(2)
        raise pb.PublicationCancelled("replacement stop")

    real_finished = pb._worker_finished
    old_worker: list[threading.Thread] = []

    def pause_in_finalizer(source_key, worker_token, worker):
        real_finished(source_key, worker_token, worker)
        if old_worker and worker is old_worker[0]:
            finalizer_entered.set()
            assert let_thread_exit.wait(2)

    real_start = threading.Thread.start
    fail_watcher = {"armed": True}

    def start(thread):
        if fail_watcher["armed"] and "backup-watcher" in thread.name:
            fail_watcher["armed"] = False
            raise RuntimeError("watcher-start")
        return real_start(thread)

    monkeypatch.setattr(pb, "run_periodic_backup", controlled)
    monkeypatch.setattr(pb, "_worker_finished", pause_in_finalizer)
    monkeypatch.setattr(threading.Thread, "start", start)
    config, home, _root = _config(tmp_path)
    first = LCMEngine(config=config, hermes_home=str(home))
    replacement = None
    try:
        assert first_entered.wait(2)
        key = str(Path(first._store.db_path).resolve(strict=True))
        with pb._REGISTRY_LOCK:
            old_worker.append(pb._SOURCES[key].worker)
        first.shutdown()
        status = pb.periodic_backup_source_status(key)
        assert status and status["state"] == "ERROR" and status["lease_count"] == 0
        let_body_return.set()
        assert finalizer_entered.wait(2)
        assert old_worker[0].is_alive()

        contained = LCMEngine(config=config, hermes_home=str(home))
        assert contained._periodic_backup_registration.status == "error"
        assert contained._periodic_backup_lease_handle is None
        assert not successor_entered.wait(0.05)
        with pb._REGISTRY_LOCK:
            assert pb._SOURCES[key].worker is old_worker[0]
        contained.shutdown()

        let_thread_exit.set()
        old_worker[0].join(2)
        assert not old_worker[0].is_alive()
        replacement = LCMEngine(config=config, hermes_home=str(home))
        assert replacement._periodic_backup_registration.status == "active"
        assert successor_entered.wait(2)
    finally:
        let_body_return.set()
        let_thread_exit.set()
        if replacement is not None:
            replacement.shutdown()


def test_n3_publication_pointer_verification_and_retention(tmp_path, monkeypatch):
    original_run = pb.run_periodic_backup
    entered, _exit, _calls = _blocking_worker(monkeypatch)
    config, home, _root = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    try:
        snapshots = []
        pointer = None
        for _ in range(3):
            snapshot = _snapshot(engine)
            snapshots.append(snapshot)
            pointer = _publish(original_run, snapshot)
            assert pointer == pb.read_verified_pointer(snapshot)
        assert len(_generation_names(snapshots[-1])) == 2
        assert pointer["generation"] in _generation_names(snapshots[-1])
    finally:
        engine.shutdown()


def test_n3_same_size_staged_mutation_rejects_without_pointer_or_retention_change(
    tmp_path, monkeypatch
):
    original_run = pb.run_periodic_backup
    entered, _exit, _calls = _blocking_worker(monkeypatch)
    config, home, root = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    payload_name = "payload.json"
    (root / payload_name).write_text(json.dumps({"content": "AAAA"}))
    (root / payload_name).chmod(0o600)
    engine._store.append(
        "s",
        {"role": "tool", "content": f"[Externalized payload: chars=4; ref={payload_name}]"},
    )
    first = _snapshot(engine)
    _publish(original_run, first)
    pointer_before = _pointer_bytes(first)
    generations_before = _generation_names(first)

    second = _snapshot(engine)

    def mutate(stage, snapshot):
        if stage == "after_initial_validation":
            path = _namespace(snapshot) / f".stage-{snapshot.generation_id}" / payload_name
            data = path.read_bytes()
            path.write_bytes(data[:-1] + (b" " if data[-1:] != b" " else b"x"))
            path.chmod(0o600)

    with pytest.raises(pb.BackupError, match="generation_byte_mismatch"):
        _publish(original_run, second, hook=mutate)
    assert _pointer_bytes(first) == pointer_before
    assert _generation_names(first) == generations_before
    engine.shutdown()


def test_n3_post_final_hash_mutation_preserves_prior_verified_generation(
    tmp_path, monkeypatch
):
    original_run = pb.run_periodic_backup
    entered, _exit, _calls = _blocking_worker(monkeypatch)
    config, home, root = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    payload_name = "final-race.json"
    (root / payload_name).write_text(json.dumps({"content": "AAAA"}))
    (root / payload_name).chmod(0o600)
    engine._store.append(
        "s",
        {"role": "tool", "content": f"[Externalized payload: chars=4; ref={payload_name}]"},
    )
    first = _snapshot(engine)
    pointer_before = _publish(original_run, first)
    raw_pointer_before = _pointer_bytes(first)
    generations_before = _generation_names(first)
    second = _snapshot(engine)
    mutated = threading.Event()

    def mutate(stage, snapshot):
        if stage == "after_final_validation_before_commit_claim":
            path = _namespace(snapshot) / f".stage-{snapshot.generation_id}" / payload_name
            data = path.read_bytes()
            path.write_bytes(data.replace(b"AAAA", b"BBBB", 1))
            path.chmod(0o600)
            mutated.set()

    with pytest.raises(pb.BackupError, match="generation_"):
        _publish(original_run, second, hook=mutate)
    assert mutated.is_set()
    assert _pointer_bytes(first) == raw_pointer_before
    assert pb.read_verified_pointer(first) == pointer_before
    assert _generation_names(first) == generations_before
    engine.shutdown()


def test_n3_verified_pointer_rejects_altered_published_generation(
    tmp_path, monkeypatch
):
    original_run = pb.run_periodic_backup
    entered, _exit, _calls = _blocking_worker(monkeypatch)
    config, home, _root = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    snapshot = _snapshot(engine)
    pointer = _publish(original_run, snapshot)
    raw_pointer = _pointer_bytes(snapshot)
    database = _namespace(snapshot) / pointer["generation"] / "lcm.db"
    data = database.read_bytes()
    database.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    database.chmod(0o600)

    with pytest.raises(pb.UnsafeExistingPointer):
        pb.read_verified_pointer(snapshot)
    assert _pointer_bytes(snapshot) == raw_pointer
    engine.shutdown()


@pytest.mark.parametrize("failure", ["crash", "lcm.db", "manifest.json", "rmdir"])
def test_retention_retries_interrupted_delete(tmp_path, monkeypatch, failure):
    publish = pb.run_periodic_backup
    entered, _, _ = _blocking_worker(monkeypatch)
    config, home, _ = _config(tmp_path, periodic_backup_keep_last=1)
    engine = LCMEngine(config=config, hermes_home=str(home))
    try:
        assert entered.wait(2)
        first = _snapshot(engine)
        old = _publish(publish, first)["generation"]
        namespace = _namespace(first)
        second = _snapshot(engine)
        unlink, rmdir = Path.unlink, Path.rmdir

        def interrupt(point, snapshot):
            if failure == "crash" and point == "after_pointer_durable_before_retention":
                raise PermissionError("interrupted")

        def locked(path, *args, **kwargs):
            if old in str(path) and (failure == "rmdir" or path.name == failure):
                raise PermissionError("interrupted")
            return (rmdir if failure == "rmdir" else unlink)(path, *args, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(Path, "rmdir" if failure == "rmdir" else "unlink", locked)
            with pytest.raises(PermissionError, match="interrupted"):
                _publish(publish, second, hook=interrupt)
        current = pb.read_verified_pointer(second)
        assert current["generation"] != old
        assert any(old in path.name for path in namespace.iterdir())
        latest = _publish(publish, _snapshot(engine))
        assert latest == pb.read_verified_pointer(first)
        assert not any(old in path.name for path in namespace.iterdir())
        assert _generation_names(first) == [latest["generation"]]
    finally:
        engine.shutdown()


def test_retention_preserves_unrecognized_generation_directory(tmp_path, monkeypatch):
    original_run = pb.run_periodic_backup
    entered, _exit, _calls = _blocking_worker(monkeypatch)
    config, home, _root = _config(tmp_path, periodic_backup_keep_last=1)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    first = _snapshot(engine)
    _publish(original_run, first)
    foreign = _namespace(first) / ("generation-" + "f" * 32)
    foreign.mkdir(mode=0o700)
    (foreign / "operator-data").write_text("preserve")
    (foreign / "operator-data").chmod(0o600)

    _publish(original_run, _snapshot(engine))
    assert (foreign / "operator-data").read_text() == "preserve"
    engine.shutdown()


def test_g2_release_before_claim_cannot_publish(tmp_path, monkeypatch):
    original_run = pb.run_periodic_backup
    entered, exit_worker, _calls = _blocking_worker(monkeypatch, ignore_cancel=True)
    config, home, _root = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    snapshot = _snapshot(engine)
    at_g2 = threading.Event()
    continue_g2 = threading.Event()
    result: list[BaseException] = []
    real_claim = snapshot.commit_claim

    def barrier_claim(snapshot_value):
        at_g2.set()
        assert continue_g2.wait(2)
        return real_claim(snapshot_value)

    snapshot = replace(snapshot, commit_claim=barrier_claim)

    def publish():
        try:
            _publish(original_run, snapshot)
        except BaseException as exc:
            result.append(exc)

    thread = threading.Thread(target=publish)
    thread.start()
    assert at_g2.wait(2)
    started = time.monotonic()
    engine.shutdown()
    assert time.monotonic() - started < 0.5
    continue_g2.set()
    thread.join(2)
    assert not thread.is_alive()
    assert len(result) == 1 and isinstance(result[0], pb.PublicationCancelled)
    assert _pointer_bytes(snapshot) is None
    assert _generation_names(snapshot) == []
    exit_worker.set()


def test_n1_different_root_suspension_at_g2_blocks_old_root_publish(
    tmp_path, monkeypatch
):
    original_run = pb.run_periodic_backup
    entered, exit_worker, _calls = _blocking_worker(monkeypatch, ignore_cancel=True)
    config, home, _root = _config(tmp_path)
    owner = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    snapshot = _snapshot(owner)
    at_g2 = threading.Event()
    continue_g2 = threading.Event()
    result: list[BaseException] = []
    real_claim = snapshot.commit_claim

    def barrier_claim(snapshot_value):
        at_g2.set()
        assert continue_g2.wait(2)
        return real_claim(snapshot_value)

    snapshot = replace(snapshot, commit_claim=barrier_claim)

    def publish():
        try:
            _publish(original_run, snapshot)
        except BaseException as exc:
            result.append(exc)

    thread = threading.Thread(target=publish)
    thread.start()
    assert at_g2.wait(2)
    other_home = _private_dir(tmp_path / "other-home-g2")
    _private_dir(other_home / "lcm-large-outputs")
    conflicting = LCMEngine(config=config, hermes_home=str(other_home))
    assert conflicting._periodic_backup_registration.status == "suspended"
    assert conflicting._periodic_backup_lease_handle is None
    continue_g2.set()
    thread.join(2)
    assert not thread.is_alive()
    assert len(result) == 1 and isinstance(result[0], pb.PublicationCancelled)
    assert _pointer_bytes(snapshot) is None
    assert _generation_names(snapshot) == []
    conflicting.shutdown()
    owner.shutdown()
    exit_worker.set()


def test_g1_blocked_final_validation_is_source_local_and_other_source_publishes(
    tmp_path, monkeypatch
):
    original_run = pb.run_periodic_backup
    entered, exit_worker, calls = _blocking_worker(monkeypatch, ignore_cancel=True)
    config_a, home_a, _root_a = _config(tmp_path / "a")
    config_b, home_b, _root_b = _config(tmp_path / "b")
    engine_a = LCMEngine(config=config_a, hermes_home=str(home_a))
    engine_b = LCMEngine(config=config_b, hermes_home=str(home_b))
    deadline = time.monotonic() + 2
    while len(calls) < 2 and time.monotonic() < deadline:
        threading.Event().wait(0.01)
    assert len(calls) == 2
    snapshot_a = _snapshot(engine_a)
    snapshot_b = _snapshot(engine_b)
    blocked = threading.Event()
    finish = threading.Event()
    result_a: list[BaseException] = []

    def barrier(stage, _snapshot_value):
        if stage == "before_final_validation":
            blocked.set()
            assert finish.wait(2)

    def publish_a():
        try:
            _publish(original_run, snapshot_a, hook=barrier)
        except BaseException as exc:
            result_a.append(exc)

    thread = threading.Thread(target=publish_a)
    thread.start()
    assert blocked.wait(2)
    started = time.monotonic()
    engine_a.shutdown()
    assert time.monotonic() - started < 0.5
    pointer_b = _publish(original_run, snapshot_b)
    assert pb.read_verified_pointer(snapshot_b) == pointer_b
    finish.set()
    thread.join(2)
    assert not thread.is_alive()
    assert len(result_a) == 1 and isinstance(result_a[0], pb.PublicationCancelled)
    assert _pointer_bytes(snapshot_a) is None
    engine_b.shutdown()
    exit_worker.set()


def test_g2_claim_first_may_finish_after_responsive_release(tmp_path, monkeypatch):
    original_run = pb.run_periodic_backup
    entered, exit_worker, _calls = _blocking_worker(monkeypatch, ignore_cancel=True)
    config, home, _root = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    snapshot = _snapshot(engine)
    claimed = threading.Event()
    finish = threading.Event()
    result: list[object] = []

    def barrier(stage, _snapshot_value):
        if stage == "after_commit_claim":
            claimed.set()
            assert finish.wait(2)

    thread = threading.Thread(
        target=lambda: result.append(_publish(original_run, snapshot, hook=barrier))
    )
    thread.start()
    assert claimed.wait(2)
    started = time.monotonic()
    engine.shutdown()
    assert time.monotonic() - started < 0.5
    finish.set()
    thread.join(2)
    assert not thread.is_alive()
    assert result and pb.read_verified_pointer(snapshot) == result[0]
    exit_worker.set()


def test_g3_retention_never_blocks_release_and_preserves_current(tmp_path, monkeypatch):
    original_run = pb.run_periodic_backup
    entered, exit_worker, _calls = _blocking_worker(monkeypatch, ignore_cancel=True)
    config, home, _root = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    snapshot = _snapshot(engine)
    retention = threading.Event()
    finish = threading.Event()

    def barrier(stage, _snapshot_value):
        if stage == "after_pointer_durable_before_retention":
            retention.set()
            assert finish.wait(2)

    thread = threading.Thread(target=lambda: _publish(original_run, snapshot, hook=barrier))
    thread.start()
    assert retention.wait(2)
    raw_before = _pointer_bytes(snapshot)
    started = time.monotonic()
    engine.shutdown()
    assert time.monotonic() - started < 0.5
    assert _pointer_bytes(snapshot) == raw_before
    finish.set()
    thread.join(2)
    assert not thread.is_alive()
    pointer = pb.read_verified_pointer(snapshot)
    assert pointer and pointer["generation"] in _generation_names(snapshot)
    exit_worker.set()


@pytest.mark.parametrize("kind", ["directory", "hardlink", "foreign_json"] + (["junction"] if os.name == "nt" else ["dangling_symlink", "fifo"]))
def test_f1_f2_unsafe_pointer_is_preserved_and_fails_closed(
    tmp_path, monkeypatch, kind, request
):
    original_run = pb.run_periodic_backup
    entered, _exit, _calls = _blocking_worker(monkeypatch)
    config, home, _root = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    snapshot = _snapshot(engine)
    _publish(original_run, snapshot)
    pointer = _namespace(snapshot) / "latest-good.json"
    pointer.unlink()
    if kind == "junction":
        import _winapi
        _winapi.CreateJunction(str(home), str(pointer))
        request.addfinalizer(lambda: os.rmdir(pointer))
    elif kind == "dangling_symlink":
        pointer.symlink_to("missing")
    elif kind == "directory":
        pointer.mkdir()
    elif kind == "fifo":
        os.mkfifo(pointer, 0o600)
    elif kind == "hardlink":
        other = _namespace(snapshot) / "other-pointer"
        other.write_text("{}")
        other.chmod(0o600)
        os.link(other, pointer)
    else:
        pointer.write_text('{"foreign":true}')
        pointer.chmod(0o600)
    observed = pointer.lstat()

    with pytest.raises(pb.UnsafeExistingPointer):
        pb.read_verified_pointer(snapshot)
    with pytest.raises(pb.UnsafeExistingPointer):
        _publish(original_run, _snapshot(engine))
    assert pointer.lstat().st_ino == observed.st_ino
    engine.shutdown()


def test_f2_lstat_to_open_replacement_is_rejected_and_preserved(tmp_path, monkeypatch):
    original_run = pb.run_periodic_backup
    entered, _exit, _calls = _blocking_worker(monkeypatch)
    config, home, _root = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    snapshot = _snapshot(engine)
    _publish(original_run, snapshot)
    pointer = _namespace(snapshot) / "latest-good.json"
    replacement = _namespace(snapshot) / "replacement"
    replacement.write_bytes(pointer.read_bytes())
    replacement.chmod(0o600)
    real_open = pb.os.open
    replaced = {"done": False}

    def racing_open(path, flags, *args, **kwargs):
        if Path(path).name == "latest-good.json" and not replaced["done"]:
            replaced["done"] = True
            os.replace(replacement, pointer)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(pb.os, "open", racing_open)
    with pytest.raises(pb.UnsafeExistingPointer, match="mismatch"):
        pb.read_verified_pointer(snapshot)
    assert pointer.exists()
    engine.shutdown()


def test_f2_after_open_hardlink_race_is_rejected_and_pointer_preserved(
    tmp_path, monkeypatch
):
    original_run = pb.run_periodic_backup
    entered, _exit, _calls = _blocking_worker(monkeypatch)
    config, home, _root = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    assert entered.wait(2)
    snapshot = _snapshot(engine)
    pointer_value = _publish(original_run, snapshot)
    namespace = _namespace(snapshot)
    pointer = namespace / "latest-good.json"
    raw_pointer = pointer.read_bytes()
    added_link = namespace / "pointer-race-link"
    real_read = pb.os.read
    raced = threading.Event()

    def link_after_open(fd, size):
        opened = os.fstat(fd)
        current = pointer.stat()
        if not raced.is_set() and (opened.st_dev, opened.st_ino) == (
            current.st_dev,
            current.st_ino,
        ):
            os.link(pointer, added_link)
            raced.set()
        return real_read(fd, size)

    monkeypatch.setattr(pb.os, "read", link_after_open)
    try:
        with pytest.raises(pb.UnsafeExistingPointer, match="changed"):
            pb.read_verified_pointer(snapshot)
        assert raced.is_set()
        assert pointer.read_bytes() == raw_pointer
    finally:
        if added_link.exists():
            added_link.unlink()
    assert pb.read_verified_pointer(snapshot) == pointer_value
    engine.shutdown()

def test_opt_in_status(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_PERIODIC_BACKUP_ENABLED", "true")
    monkeypatch.setenv("LCM_PERIODIC_BACKUP_KEEP_LAST", "0")
    config = LCMConfig.from_env()
    config.database_path = str(tmp_path / "status.db")
    engine = LCMEngine(config=config, hermes_home=str(tmp_path))
    try:
        from hermes_lcm.tools import lcm_status
        engine.on_session_start("status", platform="cli", context_length=200000)
        assert engine.get_status().get("periodic_backup") == {
            "status": "error", "reason": "invalid_keep_last"
        }
        assert json.loads(lcm_status({}, engine=engine)).get("periodic_backup") == pb.backup_status(engine)
    finally:
        engine.shutdown()


def test_private_policy(tmp_path):
    config, home, root = _config(tmp_path)
    assert pb._private(root, root.lstat())
    engine = LCMEngine(config=config, hermes_home=str(home))
    try:
        assert pb.build_backup_candidate(engine).root_path == root
    finally:
        engine.shutdown()


def test_real_worker_recovers_messages_and_payload_in_isolation(tmp_path):
    import sqlite3
    from contextlib import closing
    from hermes_lcm.externalize import externalize_ingest_payload, load_externalized_payload
    from hermes_lcm.command import _status_text

    config, home, root = _config(tmp_path, periodic_backup_enabled=False)
    engine = LCMEngine(config=config, hermes_home=str(home))
    content = "private \u2603 line\n" * 100000
    try:
        saved = externalize_ingest_payload(content, config=config, hermes_home=str(home), session_id="s")
        assert saved
        engine._store.append("s", {"role": "tool", "content": saved["placeholder"]})
        (root / "unrelated.json").write_text("{}")
    finally:
        engine.shutdown()
    config.periodic_backup_enabled = True
    config.periodic_backup_interval_seconds = 0.2
    engine = LCMEngine(config=config, hermes_home=str(home))
    try:
        deadline = time.monotonic() + 10
        successes = set()
        while time.monotonic() < deadline:
            status = pb.backup_status(engine)
            assert status["status"] == "active", status
            if status["last_success_ns"]:
                successes.add(status["last_success_ns"])
            if len(successes) >= 2:
                break
            threading.Event().wait(0.05)
        assert len(successes) >= 2
        assert "periodic_backup: " in _status_text(engine)
        snapshot = _snapshot(engine)
        pointer = pb.read_verified_pointer(snapshot)
        assert pointer and str(tmp_path) not in pointer["source_key"]
        generation = _namespace(snapshot) / pointer["generation"]
        assert not (generation / "unrelated.json").exists()
        restored = _private_dir(tmp_path / "restored")
        outputs = _private_dir(restored / "lcm-large-outputs")
        ref = saved["path"].name
        shutil.copyfile(generation / ref, outputs / ref)
        shutil.copyfile(generation / "lcm.db", restored / "lcm.db")
    finally:
        engine.shutdown()
    with closing(sqlite3.connect(restored / "lcm.db")) as db:
        assert db.execute("pragma integrity_check").fetchone() == ("ok",)
        assert db.execute("select content from messages where session_id='s'").fetchone() == (saved["placeholder"],)
    recovered = load_externalized_payload(ref, config=LCMConfig(), hermes_home=str(restored))
    assert recovered["content"] == content


def test_manifest_whitespace_change_cannot_break_last_good(tmp_path, monkeypatch):
    publish = pb.run_periodic_backup
    entered, _, _ = _blocking_worker(monkeypatch)
    config, home, _ = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    try:
        assert entered.wait(2)
        first = _snapshot(engine)
        good = _publish(publish, first)

        def change(stage, snap):
            if stage == "after_commit_claim":
                manifest = _namespace(snap) / f".stage-{snap.generation_id}" / "manifest.json"
                manifest.write_bytes(manifest.read_bytes() + b" ")

        with pytest.raises(pb.BackupError):
            _publish(publish, _snapshot(engine), hook=change)
        assert pb.read_verified_pointer(first) == good
    finally:
        engine.shutdown()


def test_swapped_stage_is_not_cleaned(tmp_path, monkeypatch):
    publish = pb.run_periodic_backup
    entered, _, _ = _blocking_worker(monkeypatch)
    config, home, _ = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    try:
        assert entered.wait(2)
        snap = _snapshot(engine)
        stage = _namespace(snap) / f".stage-{snap.generation_id}"

        def change(point, snapshot):
            if point == "before_final_validation":
                stage.rename(stage.with_name("moved"))
                _private_dir(stage)
                (stage / "lcm.db").write_bytes(b"operator")
                (stage / "lcm.db").chmod(0o600)
                (stage / "manifest.json").write_bytes(b"{}")
                (stage / "manifest.json").chmod(0o600)

        with pytest.raises(pb.BackupError):
            _publish(publish, snap, hook=change)
        assert (stage / "lcm.db").read_bytes() == b"operator"
    finally:
        engine.shutdown()


@pytest.mark.parametrize("bad_ref", ["../escape.json", "bad:stream.json", "CON.json", "manifest.json", "missing.json"])
def test_unsafe_or_missing_payload_preserves_pointer(tmp_path, monkeypatch, bad_ref):
    publish = pb.run_periodic_backup
    entered, _, _ = _blocking_worker(monkeypatch)
    config, home, _ = _config(tmp_path)
    engine = LCMEngine(config=config, hermes_home=str(home))
    try:
        assert entered.wait(2)
        snap = _snapshot(engine)
        pointer = _publish(publish, snap)
        engine._store.append("s", {"role": "tool", "content": f"[Externalized payload: chars=4; ref={bad_ref}]"})
        with pytest.raises((pb.BackupError, FileNotFoundError)):
            _publish(publish, _snapshot(engine))
        assert pb.read_verified_pointer(snap) == pointer
    finally:
        engine.shutdown()


def test_destination_redirect_rejected_and_unmodified(tmp_path):
    config, home, _ = _config(tmp_path)
    target = Path(config.periodic_backup_destination)
    redirected = tmp_path / "redirect"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(redirected))
    else:
        redirected.symlink_to(target, target_is_directory=True)
    try:
        assert redirected.samefile(target)
        config.periodic_backup_destination = str(redirected)
        engine = LCMEngine(config=config, hermes_home=str(home))
        try:
            assert pb.backup_status(engine) == {"status": "error", "reason": "unsafe_destination"}
            assert not list(target.iterdir())
        finally:
            engine.shutdown()
    finally:
        if os.name == "nt":
            os.rmdir(redirected)
        else:
            redirected.unlink()


def test_transient_failure_retries_without_leaking_error_text(tmp_path, monkeypatch):
    original = pb.run_periodic_backup
    failed = threading.Event()
    recovered = threading.Event()

    def fail_once(snapshot, **kwargs):
        if not failed.is_set():
            failed.set()
            raise OSError("private payload path")
        result = original(snapshot, **kwargs)
        recovered.set()
        return result

    monkeypatch.setattr(pb, "run_periodic_backup", fail_once)
    config, home, _ = _config(tmp_path, periodic_backup_interval_seconds=0.2)
    engine = LCMEngine(config=config, hermes_home=str(home))
    try:
        assert failed.wait(2)
        assert "private payload path" not in str(pb.backup_status(engine))
        assert recovered.wait(5)
        assert pb.read_verified_pointer(_snapshot(engine))
    finally:
        engine.shutdown()


def test_failed_pointer_publication_does_not_displace_prior_recovery_point(tmp_path, monkeypatch):
    publish = pb.run_periodic_backup
    entered, _, _ = _blocking_worker(monkeypatch)
    config, home, _ = _config(tmp_path, periodic_backup_keep_last=2)
    engine = LCMEngine(config=config, hermes_home=str(home))
    try:
        assert entered.wait(2)
        first = _snapshot(engine)
        good = _publish(publish, first)
        failed = _snapshot(engine)

        def fail_replace(src, dst):
            assert Path(dst).name == "latest-good.json"
            raise PermissionError("pointer locked")

        with monkeypatch.context() as patcher:
            patcher.setattr(pb.os, "replace", fail_replace)
            with pytest.raises(PermissionError, match="pointer locked"):
                _publish(publish, failed)
        assert pb.read_verified_pointer(first) == good
        newest = _publish(publish, _snapshot(engine))
        assert pb.read_verified_pointer(first) == newest
        assert good["generation"] in _generation_names(first)
    finally:
        engine.shutdown()
