"""Default-off, process-local publication of verified LCM backup generations.

This module is deliberately not a restore API.  Its registry and leases are
process-local scheduling authority; the destination is private implementation
data and is safe only on a local filesystem owned by the current user.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import threading
import time
import uuid
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, cast

from .externalize import (
    DEFAULT_LARGE_OUTPUT_DIRNAME,
    get_large_output_storage_dir,
    is_externalized_placeholder,
)
from .ingest_protection import (
    _refs_for_externalized_integrity_scan,
    is_externalized_ingest_placeholder,
)
from .sqlite_util import _prepare_private_sqlite_file

_POINTER = "latest-good.json"
_IDENTITY = "source.json"
_MAX_METADATA_BYTES = 1024 * 1024
_MAX_PAYLOAD_BYTES = 256 * 1024 * 1024
_GENERATION_PREFIX = "generation-"
_STAGE_PREFIX = ".stage-"
_MAX_CANCELLATION_WAIT_SECONDS = 24 * 60 * 60


class BackupError(RuntimeError):
    """Base class for typed optional-backup failures."""


class BackupConfigurationError(BackupError):
    def __init__(self, reason: str, *, source_key: str = "", root_path: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.source_key = source_key
        self.root_path = root_path


class UnsafeExistingPointer(BackupError):
    pass


class RootContinuityError(BackupError):
    pass


class PublicationCancelled(BackupError):
    pass


@dataclass(frozen=True)
class Registration:
    status: Literal["disabled", "active", "pending", "suspended", "error"]
    reason: str = ""


@dataclass(frozen=True)
class LeaseHandle:
    """Opaque exact lease authority.  Presentations are never releasable."""

    source_key: str
    lease_id: str


@dataclass(frozen=True)
class BackupCandidate:
    source_key: str
    database_path: Path
    root_path: Path
    destination_observation: tuple[int, int]
    database_observation: tuple[int, int]
    root_observation: tuple[int, int]
    destination: Path
    interval_seconds: float
    keep_last: int

    @property
    def policy(self) -> tuple[str, float, int]:
        return (str(self.destination), self.interval_seconds, self.keep_last)


@dataclass(frozen=True)
class BackupSnapshot:
    source_key: str
    database_path: Path
    root_path: Path
    destination_observation: tuple[int, int]
    database_observation: tuple[int, int]
    root_observation: tuple[int, int]
    destination: Path
    interval_seconds: float
    keep_last: int
    epoch: int
    worker_token: str
    generation_id: str
    commit_claim: Callable[["BackupSnapshot"], bool]
    commit_gate: threading.Lock = field(compare=False, repr=False)

    @property
    def source_id(self) -> str:
        return hashlib.sha256(self.source_key.encode()).hexdigest()


@dataclass
class _BackupSource:
    candidate: BackupCandidate
    root_pin: ExitStack
    state: str = "ACTIVE"
    root_continuity: str = "continuous"
    epoch: int = 0
    leases: dict[str, LeaseHandle] = field(default_factory=dict)
    worker: threading.Thread | None = None
    worker_token: str = ""
    cancel: threading.Event = field(default_factory=threading.Event)
    watcher: threading.Thread | None = None
    commit_gate: threading.Lock = field(default_factory=threading.Lock)
    commit_claim: tuple[int, str, str] | None = None
    last_error: str = ""
    last_success_ns: int | None = None


_REGISTRY_LOCK = threading.RLock()
_SOURCES: dict[str, _BackupSource] = {}


def _strict_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise BackupConfigurationError("invalid_enabled")


def _strict_positive_float(value: Any) -> float:
    if isinstance(value, bool):
        raise BackupConfigurationError("invalid_interval")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BackupConfigurationError("invalid_interval") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise BackupConfigurationError("invalid_interval")
    return parsed


def _strict_positive_int(value: Any) -> int:
    if isinstance(value, bool):
        raise BackupConfigurationError("invalid_keep_last")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and re.fullmatch(r"[+]?[0-9]+", value.strip()):
        try:
            parsed = int(value)
        except ValueError as exc:
            raise BackupConfigurationError("invalid_keep_last") from exc
    else:
        raise BackupConfigurationError("invalid_keep_last")
    if parsed <= 0:
        raise BackupConfigurationError("invalid_keep_last")
    return parsed


def _windows_private(path: Path) -> bool:
    """Accept private ACLs like Python's Windows mkdir(mode=0o700), not chmod."""
    import ctypes as ct
    from ctypes import wintypes as wt

    adv = ct.windll.advapi32
    kernel = ct.windll.kernel32
    token = wt.HANDLE()
    if not adv.OpenProcessToken(wt.HANDLE(-1), 8, ct.byref(token)):  # TOKEN_QUERY
        return False
    user = ct.create_string_buffer(1024)
    size = wt.DWORD()
    try:
        if not adv.GetTokenInformation(token, 1, user, len(user), ct.byref(size)):
            return False
    finally:
        kernel.CloseHandle(token)
    sid = ct.c_wchar_p()
    if not adv.ConvertSidToStringSidW(ct.c_void_p.from_buffer(user), ct.byref(sid)):
        return False
    try:
        owner = sid.value
    finally:
        kernel.LocalFree(sid)
    descriptor = ct.create_string_buffer(65536)
    # OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION
    if not adv.GetFileSecurityW(str(path), 5, descriptor, len(descriptor), ct.byref(size)):
        return False
    text = ct.c_wchar_p()
    if not adv.ConvertSecurityDescriptorToStringSecurityDescriptorW(
        descriptor, 1, 5, ct.byref(text), None
    ):
        return False
    try:
        sddl = text.value or ""
    finally:
        kernel.LocalFree(text)
    if not sddl.startswith(f"O:{owner}D:"):
        return False
    entries = re.findall(r"\(([^()]*)\)", sddl)
    return bool(entries) and all(
        ace.startswith("A;") and ace.split(";")[-1] in {owner, "OW", "SY", "BA"}
        for ace in entries
    )


def _private(path: Path, info: os.stat_result) -> bool:
    if os.name == "nt":
        return _windows_private(path)
    return info.st_uid == os.geteuid() and not info.st_mode & 0o077


def _redirect(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _assert_no_symlink_components(path: Path, *, reason: str) -> None:
    if not path.is_absolute() or ".." in path.parts:
        raise BackupConfigurationError(reason)
    if os.name == "nt":
        import ctypes
        if not re.fullmatch("[a-zA-Z]:", path.drive) or ctypes.windll.kernel32.GetDriveTypeW(path.anchor) != 3:
            raise BackupConfigurationError(reason)
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        try:
            if _redirect(current.lstat()):
                raise BackupConfigurationError(reason)
        except OSError as exc:
            raise BackupConfigurationError(reason) from exc


def _assert_private_directory(path: Path, *, reason: str) -> os.stat_result:
    _assert_no_symlink_components(path, reason=reason)
    observed = path.lstat()
    if not stat.S_ISDIR(observed.st_mode) or not _private(path, observed):
        raise BackupConfigurationError(reason)
    return observed


def _configured_root(engine: Any) -> Path:
    configured = getattr(engine._config, "large_output_externalization_path", "")
    if configured:
        return Path(configured).expanduser().absolute()
    home = Path(engine._hermes_home).expanduser().absolute() if engine._hermes_home else Path("~/.hermes").expanduser().absolute()
    return home / DEFAULT_LARGE_OUTPUT_DIRNAME


def build_backup_candidate(engine: Any) -> BackupCandidate | Registration:
    """Validate and canonicalize configuration without creating anything."""

    config = engine._config
    enabled = _strict_bool(getattr(config, "periodic_backup_enabled", False))
    if not enabled:
        return Registration("disabled", "disabled_by_configuration")

    interval = _strict_positive_float(
        getattr(config, "periodic_backup_interval_seconds", 3600.0)
    )
    keep_last = _strict_positive_int(getattr(config, "periodic_backup_keep_last", 3))

    raw_destination = getattr(config, "periodic_backup_destination", "")
    if not isinstance(raw_destination, (str, os.PathLike)) or not str(raw_destination).strip():
        raise BackupConfigurationError("invalid_destination")
    destination_input = Path(raw_destination).expanduser().absolute()
    _assert_no_symlink_components(destination_input, reason="unsafe_destination")
    destination = destination_input.resolve(strict=True)
    dest_stat = _assert_private_directory(destination, reason="unsafe_destination")

    raw_db = Path(getattr(engine._store, "db_path", ""))
    try:
        _assert_no_symlink_components(raw_db.expanduser().absolute(), reason="invalid_database")
        database_path = raw_db.expanduser().resolve(strict=True)
        db_stat = database_path.stat()
    except OSError as exc:
        raise BackupConfigurationError("invalid_database") from exc
    if not stat.S_ISREG(db_stat.st_mode) or db_stat.st_nlink != 1:
        raise BackupConfigurationError("invalid_database")
    source_key = str(database_path)

    root_input = _configured_root(engine)
    try:
        _assert_no_symlink_components(root_input, reason="unsafe_root")
        try:
            root_path = get_large_output_storage_dir(config, engine._hermes_home, create=False)
        except (OSError, ValueError) as exc:
            raise BackupConfigurationError("unsafe_root") from exc
        root_stat = _assert_private_directory(root_path, reason="unsafe_root")
    except BackupConfigurationError as exc:
        exc.source_key = source_key
        exc.root_path = str(root_input)
        raise

    return BackupCandidate(
        source_key=source_key,
        database_path=database_path,
        root_path=root_path,
        destination_observation=(dest_stat.st_dev, dest_stat.st_ino),
        database_observation=(db_stat.st_dev, db_stat.st_ino),
        root_observation=(root_stat.st_dev, root_stat.st_ino),
        destination=destination,
        interval_seconds=interval,
        keep_last=keep_last,
    )


def _registration_for(source: _BackupSource) -> Registration:
    status = source.state.lower()
    if status == "stopping":
        status = "pending"
    if status not in {"active", "pending", "suspended", "error"}:
        status = "error"
    return Registration(
        cast(Literal["disabled", "active", "pending", "suspended", "error"], status),
        source.last_error,
    )


def _snapshot_locked(source: _BackupSource) -> BackupSnapshot:
    candidate = source.candidate
    return BackupSnapshot(
        source_key=candidate.source_key,
        database_path=candidate.database_path,
        root_path=candidate.root_path,
        destination_observation=candidate.destination_observation,
        database_observation=candidate.database_observation,
        root_observation=candidate.root_observation,
        destination=candidate.destination,
        interval_seconds=candidate.interval_seconds,
        keep_last=candidate.keep_last,
        epoch=source.epoch,
        worker_token=source.worker_token,
        generation_id=uuid.uuid4().hex,
        commit_claim=_commit_claim,
        commit_gate=source.commit_gate,
    )


def _commit_claim(snapshot: BackupSnapshot) -> bool:
    """G2 linearization point; only short registry state is touched here."""

    with _REGISTRY_LOCK:
        source = _SOURCES.get(snapshot.source_key)
        if (
            source is None
            or source.state != "ACTIVE"
            or source.root_continuity != "continuous"
            or source.epoch != snapshot.epoch
            or source.worker_token != snapshot.worker_token
            or not source.leases
            or source.cancel.is_set()
        ):
            return False
        source.commit_claim = (
            snapshot.epoch,
            snapshot.worker_token,
            snapshot.generation_id,
        )
        return True


def _start_worker_locked(source: _BackupSource, *, successor: bool = False) -> bool:
    source.cancel = threading.Event()
    source.worker_token = uuid.uuid4().hex
    source.state = "ACTIVE"
    source_key = source.candidate.source_key
    worker_token = source.worker_token

    def target() -> None:
        try:
            _worker_main(source_key, worker_token)
        finally:
            _worker_finished(source_key, worker_token, threading.current_thread())

    thread = threading.Thread(
        target=target,
        name=("lcm-periodic-backup-successor-" if successor else "lcm-periodic-backup-")
        + hashlib.sha256(source.candidate.source_key.encode()).hexdigest()[:10],
        daemon=True,
    )
    source.worker = thread
    try:
        thread.start()
    except Exception as exc:
        source.worker = None
        source.state = "ERROR"
        source.last_error = f"worker_start_failed:{type(exc).__name__}"
        source.epoch += 1
        source.cancel.set()
        return False
    return True


def _worker_finished(
    source_key: str,
    worker_token: str,
    worker: threading.Thread,
) -> None:
    """Leave ownership intact until an external observer can join this worker.

    A thread is still alive while its target's ``finally`` block runs.  Clearing
    the slot here would let a concurrent acquisition start a same-source worker
    before this one has actually exited.
    """


def _retire_source_locked(source_key: str) -> None:
    _SOURCES.pop(source_key).root_pin.close()


def _finalize_joined_worker_locked(
    source_key: str,
    source: _BackupSource,
    worker: threading.Thread,
) -> bool:
    """Finalize a worker that an external observer already joined."""

    if source.worker is not worker:
        return False
    source.worker = None
    if source.watcher is not None and not source.watcher.is_alive():
        source.watcher = None
    if not source.leases:
        _retire_source_locked(source_key)
        return True
    if source.state == "STOPPING":
        _start_worker_locked(source, successor=True)
    return False


def _join_exited_worker(source_key: str) -> None:
    """Observe and join an exited worker without holding the registry lock."""

    with _REGISTRY_LOCK:
        source = _SOURCES.get(source_key)
        worker = source.worker if source is not None else None
        if worker is None or worker.is_alive():
            return
    worker.join()
    with _REGISTRY_LOCK:
        source = _SOURCES.get(source_key)
        if source is not None:
            _finalize_joined_worker_locked(source_key, source, worker)


def _start_watcher_locked(source: _BackupSource, old_worker: threading.Thread) -> bool:
    if source.watcher is not None and source.watcher.is_alive():
        return True
    source_key = source.candidate.source_key
    watcher = threading.Thread(
        target=_watch_worker_exit,
        args=(source_key, old_worker),
        name="lcm-periodic-backup-watcher-"
        + hashlib.sha256(source_key.encode()).hexdigest()[:10],
        daemon=True,
    )
    source.watcher = watcher
    try:
        watcher.start()
    except Exception as exc:
        source.watcher = None
        source.state = "ERROR"
        source.last_error = f"watcher_start_failed:{type(exc).__name__}"
        source.epoch += 1
        return False
    return True


def _watch_worker_exit(source_key: str, old_worker: threading.Thread) -> None:
    old_worker.join()
    with _REGISTRY_LOCK:
        source = _SOURCES.get(source_key)
        if source is None or source.worker is not old_worker:
            return
        source.worker = None
        source.watcher = None
        if source.state == "STOPPING" and source.leases:
            _start_worker_locked(source, successor=True)
        elif source.leases:
            # SUSPENDED and ERROR are terminal until exact leases drain.
            return
        else:
            _retire_source_locked(source_key)


def _suspend_locked(source: _BackupSource, reason: str) -> None:
    if source.state == "SUSPENDED":
        return
    source.root_continuity = "broken"
    source.state = "SUSPENDED"
    source.last_error = reason
    source.epoch += 1
    source.cancel.set()


def _pin_root(candidate: BackupCandidate, pin: ExitStack) -> None:
    try:
        if os.name == "nt":
            current = candidate.root_path.lstat()
        else:
            # Keep the original inode allocated until the last worker and lease drain.
            fd = os.open(candidate.root_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            pin.callback(os.close, fd)
            current = os.fstat(fd)
    except OSError as exc:
        # Resource pressure denies this lease, not the existing owner's root identity.
        if exc.errno in (errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.EAGAIN, errno.EINTR):
            raise BackupConfigurationError("root_pin_unavailable") from exc
        raise BackupConfigurationError("unsafe_root", source_key=candidate.source_key) from exc
    if (_redirect(current) or not stat.S_ISDIR(current.st_mode)
            or (current.st_dev, current.st_ino) != candidate.root_observation):
        raise BackupConfigurationError("root_discontinuity", source_key=candidate.source_key)


def acquire_backup_lease(engine: Any) -> tuple[Registration, LeaseHandle | None]:
    """Acquire one exact lease and return presentation and authority separately."""

    with ExitStack() as pin:
        return _acquire_backup_lease(engine, pin)


def _acquire_backup_lease(engine: Any, pin: ExitStack) -> tuple[Registration, LeaseHandle | None]:
    try:
        candidate = build_backup_candidate(engine)
        if isinstance(candidate, Registration):
            return candidate, None
        _pin_root(candidate, pin)
    except BackupConfigurationError as exc:
        if exc.source_key:
            with _REGISTRY_LOCK:
                source = _SOURCES.get(exc.source_key)
                if source is not None:
                    _suspend_locked(source, exc.reason)
                    return _registration_for(source), None
        return Registration("error", exc.reason), None

    _join_exited_worker(candidate.source_key)
    with _REGISTRY_LOCK:
        source = _SOURCES.get(candidate.source_key)
        if source is not None:
            if source.candidate.policy != candidate.policy:
                return Registration("error", "policy_conflict"), None
            if source.root_continuity != "continuous" or source.state == "SUSPENDED":
                return _registration_for(source), None
            if (
                source.candidate.root_path != candidate.root_path
                or source.candidate.root_observation != candidate.root_observation
            ):
                _suspend_locked(source, "root_discontinuity")
                return _registration_for(source), None
            if (
                source.state == "ERROR"
                and not source.leases
                and source.worker is not None
                and source.worker.is_alive()
            ):
                # In particular this contains watcher-start failure: the old
                # source retains its slot until a later external observer sees
                # and joins the actual thread exit.
                return _registration_for(source), None
            lease = LeaseHandle(candidate.source_key, uuid.uuid4().hex)
            source.leases[lease.lease_id] = lease
            if source.state == "ACTIVE":
                return Registration("active"), lease
            if source.state == "STOPPING":
                return Registration("pending", "waiting_for_prior_worker_exit"), lease
            return _registration_for(source), lease

        lease = LeaseHandle(candidate.source_key, uuid.uuid4().hex)
        source = _BackupSource(candidate=candidate, root_pin=pin.pop_all(), leases={lease.lease_id: lease})
        _SOURCES[candidate.source_key] = source
        if not _start_worker_locked(source):
            return _registration_for(source), lease
        return Registration("active"), lease


def release_backup_lease(handle: LeaseHandle | None) -> None:
    """Release only the exact opaque handle; duplicate release is a no-op."""

    if not isinstance(handle, LeaseHandle):
        return
    with _REGISTRY_LOCK:
        source = _SOURCES.get(handle.source_key)
        if source is None or source.leases.pop(handle.lease_id, None) is None:
            return
        if source.leases:
            return
        source.epoch += 1
        source.cancel.set()
        worker = source.worker
        if worker is not None and worker.is_alive():
            if source.state == "ACTIVE":
                source.state = "STOPPING"
            _start_watcher_locked(source, worker)
        else:
            _retire_source_locked(handle.source_key)


def periodic_backup_source_status(source_key: str) -> dict[str, Any] | None:
    """Return a read-only diagnostic projection without exposing authority."""

    _join_exited_worker(source_key)
    with _REGISTRY_LOCK:
        source = _SOURCES.get(source_key)
        if source is None:
            return None
        return {
            "state": source.state,
            "epoch": source.epoch,
            "root_observation": source.candidate.root_observation,
            "root_continuity": source.root_continuity,
            "lease_count": len(source.leases),
            "worker_alive": bool(source.worker and source.worker.is_alive()),
            "watcher_alive": bool(source.watcher and source.watcher.is_alive()),
            "last_error": source.last_error,
        }


def backup_status(engine: Any) -> dict[str, Any]:
    registration = engine._periodic_backup_registration
    lease = engine._periodic_backup_lease_handle
    if lease and registration.status in {"active", "pending"}:
        with _REGISTRY_LOCK:
            source = _SOURCES.get(lease.source_key)
            if source and lease.lease_id in source.leases:
                registration = _registration_for(source)
                return {"status": registration.status, "reason": registration.reason,
                        "last_success_ns": source.last_success_ns}
    return {"status": registration.status, "reason": registration.reason}


def _worker_main(source_key: str, worker_token: str) -> None:
    while True:
        with _REGISTRY_LOCK:
            source = _SOURCES.get(source_key)
            if (
                source is None
                or source.worker_token != worker_token
                or source.state != "ACTIVE"
                or source.cancel.is_set()
                or not source.leases
            ):
                return
            snapshot = _snapshot_locked(source)
            cancel = source.cancel
        try:
            run_periodic_backup(snapshot, cancel=cancel)
            with _REGISTRY_LOCK:
                if source.state == "ACTIVE":
                    source.last_success_ns = time.time_ns()
                    source.last_error = ""
        except PublicationCancelled:
            pass
        except (RootContinuityError, UnsafeExistingPointer) as exc:
            with _REGISTRY_LOCK:
                source = _SOURCES.get(source_key)
                if source is not None and source.worker_token == worker_token:
                    _suspend_locked(source, f"{type(exc).__name__}")
            return
        except Exception as exc:
            with _REGISTRY_LOCK:
                source = _SOURCES.get(source_key)
                if source is not None and source.worker_token == worker_token:
                    if source.state == "ACTIVE":
                        source.last_error = f"backup_failed:{type(exc).__name__}"
        if _wait_for_cancellation(cancel, snapshot.interval_seconds):
            return


def _wait_for_cancellation(cancel: threading.Event, interval_seconds: float) -> bool:
    """Wait monotonically in platform-safe chunks for any accepted interval."""

    remaining = interval_seconds
    while remaining > 0:
        chunk = min(remaining, _MAX_CANCELLATION_WAIT_SECONDS, threading.TIMEOUT_MAX)
        started = time.monotonic()
        if cancel.wait(chunk):
            return True
        elapsed = time.monotonic() - started
        if elapsed <= 0:
            # Event.wait() is not specified to return spuriously, but keep a
            # mocked or unusual implementation from creating a hot loop.
            elapsed = chunk
        remaining -= elapsed
    return cancel.is_set()


def _call_fault(fault_hook: Callable[..., Any] | None, stage: str, snapshot: BackupSnapshot) -> None:
    if fault_hook is not None:
        fault_hook(stage, snapshot)


def _observe_root(snapshot: BackupSnapshot) -> None:
    try:
        info = _assert_private_directory(snapshot.root_path, reason="unsafe_root")
        _assert_no_symlink_components(snapshot.database_path, reason="unsafe_database")
        db = snapshot.database_path.lstat()
        if ((info.st_dev, info.st_ino) != snapshot.root_observation
                or (db.st_dev, db.st_ino) != snapshot.database_observation or db.st_nlink != 1):
            raise RootContinuityError("source_changed")
    except (OSError, BackupConfigurationError) as exc:
        raise RootContinuityError("source_unavailable") from exc


def _source_namespace(snapshot: BackupSnapshot, *, create: bool) -> Path:
    dest = _assert_private_directory(snapshot.destination, reason="unsafe_destination")
    if (dest.st_dev, dest.st_ino) != snapshot.destination_observation:
        raise BackupError("destination_changed")
    digest = snapshot.source_id
    namespace = snapshot.destination / ("lcm-" + digest[:24])
    expected = {"schema": 1, "source": digest}
    try:
        namespace.lstat()
    except FileNotFoundError:
        if not create:
            return namespace
        namespace.mkdir(mode=0o700)
        _assert_private_directory(namespace, reason="unsafe_namespace")
        _write_new_private_json(namespace, _IDENTITY, expected)
        _fsync_dir(namespace.parent)
    _assert_private_directory(namespace, reason="unsafe_namespace")
    if _read_private_json(namespace, _IDENTITY) != expected:
        raise BackupError("foreign_namespace_identity")
    return namespace


def _strict_json_bytes(data: bytes, limit: int = _MAX_METADATA_BYTES) -> Any:
    if len(data) > limit:
        raise BackupError("metadata_too_large")
    duplicates: list[str] = []

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                duplicates.append(key)
            result[key] = value
        return result

    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=pairs)
    except (ValueError, RecursionError) as exc:
        raise BackupError("invalid_json") from exc
    if duplicates:
        raise BackupError("duplicate_json_key")
    return value


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_nlink


def _regular(path: Path) -> os.stat_result:
    info = path.lstat()
    if (_redirect(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or not _private(path, info)):
        raise BackupError("unsafe_or_changed_file")
    return info


def _read_entry(path: Path, limit: int | None) -> tuple[bytes, str, int]:
    _assert_private_directory(path.parent, reason="unsafe_parent")
    initial = _regular(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags | getattr(os, "O_NONBLOCK", 0))
    digest = hashlib.sha256()
    data = bytearray()
    size = 0
    try:
        if _identity(initial) != _identity(os.fstat(fd)):
            raise BackupError("entry_identity_mismatch")
        while chunk := os.read(fd, 1024 * 1024):
            size += len(chunk)
            if size > initial.st_size or (limit is not None and size > limit):
                raise BackupError("entry_too_large")
            if limit is not None:
                data.extend(chunk)
            digest.update(chunk)
        if (size != initial.st_size or _identity(initial) != _identity(os.fstat(fd))
                or _identity(initial) != _identity(_regular(path))):
            raise BackupError("entry_changed")
    finally:
        os.close(fd)
    return bytes(data), digest.hexdigest(), size


def _read_private_json(directory: Path, name: str) -> Any:
    return _strict_json_bytes(_read_entry(directory / name, _MAX_METADATA_BYTES)[0])


def _pointer_entry(namespace: Path) -> tuple[str, bytes | None]:
    path = namespace / _POINTER
    try:
        path.lstat()
    except FileNotFoundError:
        return "ABSENT", None
    return "PRESENT", _read_entry(path, _MAX_METADATA_BYTES)[0]


def read_verified_pointer(snapshot: BackupSnapshot) -> dict[str, Any] | None:
    try:
        namespace = _source_namespace(snapshot, create=False)
        if not namespace.exists():
            return None
        state, raw = _pointer_entry(namespace)
        if state == "ABSENT":
            return None
        pointer = _strict_json_bytes(raw or b"")
        if not isinstance(pointer, dict) or set(pointer) - {"pending"} != {
            "schema", "source_key", "generation", "manifest_sha256", "history"
        }:
            raise BackupError("invalid_pointer_shape")
        generation = pointer.get("generation")
        if (
            pointer.get("schema") != 1
            or pointer.get("source_key") != snapshot.source_id
            or not isinstance(generation, str)
            or not generation.startswith(_GENERATION_PREFIX)
            or len(generation) != len(_GENERATION_PREFIX) + 32
            or any(ch not in "0123456789abcdef" for ch in generation[len(_GENERATION_PREFIX):])
            or not isinstance(pointer.get("manifest_sha256"), str)
        ):
            raise BackupError("foreign_pointer")
        seen = {generation}
        pending = pointer.get("pending", [])
        if not isinstance(pointer["history"], list) or not isinstance(pending, list):
            raise BackupError("invalid_pointer_history")
        for item in [*pointer["history"], *pending]:
            if (not isinstance(item, list) or len(item) != 2
                    or not all(isinstance(value, str) for value in item)
                    or not re.fullmatch(r"generation-[0-9a-f]{32}", item[0])
                    or not re.fullmatch(r"[0-9a-f]{64}", item[1]) or item[0] in seen):
                raise BackupError("invalid_pointer_history")
            seen.add(item[0])
        generation_dir = namespace / generation
        _assert_private_directory(
            generation_dir,
            reason="unsafe_generation_directory",
        )
        manifest_bytes = _read_entry(generation_dir / "manifest.json", _MAX_METADATA_BYTES)[0]
        if hashlib.sha256(manifest_bytes).hexdigest() != pointer["manifest_sha256"]:
            raise BackupError("pointer_manifest_mismatch")
        manifest = _strict_json_bytes(manifest_bytes)
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema") != 1
            or manifest.get("source_key") != snapshot.source_id
            or manifest.get("generation") != generation
        ):
            raise BackupError("manifest_identity_mismatch")
        _verify_generation(generation_dir, manifest)
        return pointer
    except UnsafeExistingPointer:
        raise
    except (BackupError, OSError, sqlite3.Error) as exc:
        raise UnsafeExistingPointer(str(exc)) from exc



def _sqlite_snapshot(source: Path, destination: Path, cancel: threading.Event) -> None:
    def progress(status: int, remaining: int, total: int) -> None:
        if cancel.is_set():
            raise PublicationCancelled("snapshot_cancelled")

    _assert_private_directory(destination.parent, reason="unsafe_stage")
    if any(os.path.lexists(str(destination) + suffix) for suffix in ("", "-wal", "-shm", "-journal")):
        raise BackupError("unexpected_sqlite_entry")
    _prepare_private_sqlite_file(destination)
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
        with closing(sqlite3.connect(destination)) as dst:
            src.backup(dst, pages=256, progress=progress)
    with destination.open("r+b") as handle:
        os.fsync(handle.fileno())


def _snapshot_payload_refs(database: Path) -> list[str]:
    refs: set[str] = set()
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        if conn.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise BackupError("snapshot_integrity_failed")
        for role, content, calls in conn.execute("SELECT role, content, tool_calls FROM messages"):
            for field, value in (("content", content), ("tool_calls", calls)):
                found = _refs_for_externalized_integrity_scan(value, role=role, field=field)
                if not found and (is_externalized_placeholder(value) or is_externalized_ingest_placeholder(value)):
                    raise BackupError("invalid_payload_ref")
                refs.update(found)
    for ref in refs:
        if (not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*\.json", ref)
                or ref.casefold() == "manifest.json"
                or re.match(r"(?i)^(con|aux|prn|nul|com\d|lpt\d)\.", ref)):
            raise BackupError("invalid_payload_ref")
    return sorted(refs)


def _write_new(path: Path, data: bytes) -> None:
    _assert_private_directory(path.parent, reason="unsafe_parent")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _write_new_private_json(directory: Path, name: str, value: Any) -> bytes:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    _write_new(directory / name, data)
    return data


def _verify_generation(directory: Path, manifest: dict[str, Any]) -> None:
    _assert_private_directory(directory, reason="unsafe_generation_directory")
    expected = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    if (set(manifest) != {"schema", "source_key", "generation", "created_ns", "payload_refs", "files"}
            or _read_entry(directory / "manifest.json", _MAX_METADATA_BYTES)[0] != expected
            or type(manifest.get("created_ns")) is not int or manifest.get("schema") != 1):
        raise BackupError("generation_manifest_changed")
    files = manifest.get("files")
    actual = {entry.name for entry in directory.iterdir()}
    if not isinstance(files, dict) or "lcm.db" not in files or actual != {"manifest.json", *files}:
        raise BackupError("generation_file_set_mismatch")
    for name, metadata in files.items():
        _, digest, size = _read_entry(directory / name, None)
        if metadata != {"sha256": digest, "size": size}:
            raise BackupError("generation_byte_mismatch")
    refs = _snapshot_payload_refs(directory / "lcm.db")
    if manifest.get("payload_refs") != refs or set(files) != {"lcm.db", *refs}:
        raise BackupError("generation_recovery_mismatch")


def _fsync_dir(path: Path) -> None:
    if os.name == "nt":  # Windows does not expose POSIX directory fsync.
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _pending_retention(namespace: Path, prior: dict[str, Any] | None) -> list[list[str]]:
    # Acknowledge completed deletes at the next atomic publication. Only a
    # confirmed absence of both names clears a previously published intent.
    pending = []
    for item in (prior or {}).get("pending", []):
        for path in (namespace / item[0], namespace / (".deleting-" + item[0])):
            try:
                path.lstat()
            except FileNotFoundError:
                continue
            except OSError:
                pass  # Inaccessible is not absent.
            pending.append(item)
            break
    return pending


def _retention(snapshot: BackupSnapshot, namespace: Path, pointer: dict[str, Any]) -> None:
    # Only prior publications can expire. Never adopt directories from a scan.
    if read_verified_pointer(snapshot) != pointer:
        raise BackupError("pointer_not_verified_for_retention")
    for name, expected_digest in pointer.get("pending", []):
        original = namespace / name
        retiring = namespace / (".deleting-" + name)
        try:
            try:
                original.lstat()
            except FileNotFoundError:
                generation = retiring
            else:
                generation = original
                if os.path.lexists(retiring):
                    continue
            observed = _assert_private_directory(generation, reason="unsafe_generation_directory")
            remaining = {entry.name for entry in generation.iterdir()}
            if remaining or generation == original:
                data, digest, _ = _read_entry(generation / "manifest.json", _MAX_METADATA_BYTES)
                if digest != expected_digest:
                    continue
                manifest = _strict_json_bytes(data)
                if (not isinstance(manifest, dict) or manifest.get("source_key") != snapshot.source_id
                        or manifest.get("generation") != name):
                    continue
                if generation == original:
                    _verify_generation(generation, manifest)
                    remaining = {"manifest.json", *manifest["files"]}
                else:
                    # A crash may have removed some files, including the DB.
                    # Never use untrusted manifest keys to construct paths.
                    files = manifest.get("files")
                    if not isinstance(files, dict) or not remaining <= {"manifest.json", *files}:
                        continue
                    for child in remaining - {"manifest.json"}:
                        _, digest, size = _read_entry(generation / child, None)
                        if files[child] != {"sha256": digest, "size": size}:
                            raise BackupError("generation_byte_mismatch")
        except (BackupError, OSError, sqlite3.Error):
            continue  # Preserve foreign or damaged generations for inspection.
        if name == pointer["generation"] or read_verified_pointer(snapshot) != pointer:
            raise BackupError("pointer_changed")
        if generation == original:
            # The rename marks a fully verified generation before any unlink.
            current = _assert_private_directory(original, reason="unsafe_generation_directory")
            if not os.path.samestat(observed, current):
                raise BackupError("generation_changed")
            original.rename(retiring)
            _fsync_dir(namespace)
        for child in sorted(remaining, key=lambda key: key == "manifest.json"):
            current = _assert_private_directory(retiring, reason="unsafe_generation_directory")
            if not os.path.samestat(observed, current):
                raise BackupError("generation_changed")
            _regular(retiring / child)
            (retiring / child).unlink()
        current = _assert_private_directory(retiring, reason="unsafe_generation_directory")
        if not os.path.samestat(observed, current):
            raise BackupError("generation_changed")
        retiring.rmdir()
    _fsync_dir(namespace)


def run_periodic_backup(
    snapshot: BackupSnapshot,
    *,
    cancel: threading.Event,
    fault_hook: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Stage, validate, claim, publish, and retain one immutable generation."""

    if not re.fullmatch(r"[0-9a-f]{32}", snapshot.generation_id):
        raise BackupError("invalid_generation_id")
    _observe_root(snapshot)
    if cancel.is_set():
        raise PublicationCancelled("cancelled_before_staging")
    namespace = _source_namespace(snapshot, create=True)
    # Unsafe is not absence and must be rejected before any generation commit.
    prior = read_verified_pointer(snapshot)
    stage = namespace / f"{_STAGE_PREFIX}{snapshot.generation_id}"
    final = namespace / f"{_GENERATION_PREFIX}{snapshot.generation_id}"
    stage.mkdir(mode=0o700)
    _fsync_dir(namespace)
    stage_identity = _assert_private_directory(stage, reason="unsafe_stage")
    created = {}
    try:
        database = stage / "lcm.db"
        _sqlite_snapshot(snapshot.database_path, database, cancel)
        created["lcm.db"] = _identity(_regular(database))
        refs = _snapshot_payload_refs(database)
        _, digest, size = _read_entry(database, None)
        files = {"lcm.db": {"sha256": digest, "size": size}}
        for ref in refs:
            data, digest, size = _read_entry(snapshot.root_path / ref, _MAX_PAYLOAD_BYTES)
            payload = _strict_json_bytes(data, _MAX_PAYLOAD_BYTES)
            if not isinstance(payload, dict) or not isinstance(payload.get("content"), str):
                raise BackupError("invalid_payload")
            _write_new(stage / ref, data)
            created[ref] = _identity(_regular(stage / ref))
            files[ref] = {"sha256": digest, "size": size}
        manifest = {
            "schema": 1,
            "source_key": snapshot.source_id,
            "generation": final.name,
            "created_ns": time.time_ns(),
            "payload_refs": refs,
            "files": files,
        }
        manifest_bytes = _write_new_private_json(stage, "manifest.json", manifest)
        created["manifest.json"] = _identity(_regular(stage / "manifest.json"))
        _fsync_dir(stage)
        _verify_generation(stage, manifest)
        _call_fault(fault_hook, "after_initial_validation", snapshot)
        _observe_root(snapshot)
        with snapshot.commit_gate:
            _call_fault(fault_hook, "before_final_validation", snapshot)
            _verify_generation(stage, manifest)
            _call_fault(fault_hook, "after_final_validation_before_commit_claim", snapshot)
            _observe_root(snapshot)
            # Keep the final trusted-child observation immediately adjacent to
            # the brief registry-only linearization claim.
            _verify_generation(stage, manifest)
            if not snapshot.commit_claim(snapshot):
                raise PublicationCancelled("commit_claim_rejected")
            _call_fault(fault_hook, "after_commit_claim", snapshot)
            _observe_root(snapshot)
            if not os.path.samestat(stage_identity, _assert_private_directory(stage, reason="unsafe_stage")):
                raise BackupError("stage_changed")
            if read_verified_pointer(snapshot) != prior or os.path.lexists(final):
                raise UnsafeExistingPointer("publication_conflict")
            _verify_generation(stage, manifest)
            stage.rename(final)
            _fsync_dir(namespace)
            history = []
            if prior:
                history = [[prior["generation"], prior["manifest_sha256"]], *prior["history"]]
            keep = snapshot.keep_last - 1
            pointer = {
                "schema": 1,
                "source_key": snapshot.source_id,
                "generation": final.name,
                "history": history[:keep],
                "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            }
            pending = history[keep:] + _pending_retention(namespace, prior)
            if pending:
                pointer["pending"] = pending
            temporary = f".pointer-{uuid.uuid4().hex}"
            _write_new_private_json(namespace, temporary, pointer)
            if _read_private_json(namespace, temporary) != pointer or read_verified_pointer(snapshot) != prior:
                raise UnsafeExistingPointer("pointer_changed")
            os.replace(namespace / temporary, namespace / _POINTER)
            _fsync_dir(namespace)
            _call_fault(fault_hook, "after_pointer_durable_before_retention", snapshot)
            _retention(snapshot, namespace, pointer)
            return pointer
    finally:
        if os.path.lexists(stage):
            try:
                if not os.path.samestat(stage_identity, _assert_private_directory(stage, reason="unsafe_stage")):
                    raise BackupError("stage_changed")
                for name, identity in created.items():
                    current = _assert_private_directory(stage, reason="unsafe_stage")
                    if not os.path.samestat(stage_identity, current) or _identity(_regular(stage / name)) != identity:
                        raise BackupError("stage_changed")
                    (stage / name).unlink()
                stage.rmdir()
            except (BackupError, OSError):
                pass  # Leave suspicious or incomplete entries for operator review.


def _reset_registry_for_tests(timeout: float = 2.0) -> None:
    """Test-only bounded cleanup; production release never waits."""

    with _REGISTRY_LOCK:
        handles = [handle for source in _SOURCES.values() for handle in source.leases.values()]
    for handle in handles:
        release_backup_lease(handle)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with _REGISTRY_LOCK:
            source_keys = list(_SOURCES)
        for source_key in source_keys:
            _join_exited_worker(source_key)
        with _REGISTRY_LOCK:
            source_threads = [
                thread
                for source in _SOURCES.values()
                for thread in (source.worker, source.watcher)
                if thread is not None and thread.is_alive()
            ]
        named_threads = [
            thread
            for thread in threading.enumerate()
            if thread is not threading.current_thread()
            and thread.name.startswith("lcm-periodic-backup")
            and thread.is_alive()
        ]
        threads = list({*source_threads, *named_threads})
        with _REGISTRY_LOCK:
            if not threads and not _SOURCES:
                return
        for thread in threads:
            thread.join(timeout=max(0.0, min(0.05, deadline - time.monotonic())))
    with _REGISTRY_LOCK:
        if _SOURCES:
            raise AssertionError(f"periodic backup registry leak: {periodic_backup_source_status(next(iter(_SOURCES)))}")
