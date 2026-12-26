"""Regression tests for KosLCM v1.1.0 hardening fixes."""

from __future__ import annotations

import json
import sqlite3
import sys

from hermes_lcm.config import LCMConfig
from hermes_lcm.db_bootstrap import (
    _default_sqlite_mmap_size,
    _run_background_integrity_scan,
    configure_connection,
)
from hermes_lcm.engine import LCMEngine, _SESSION_END_BUSY_TIMEOUT_MS
from hermes_lcm.store import MessageStore, build_message_fts_spec


def test_summary_target_ratio_attribute_present():
    assert hasattr(LCMEngine, "summary_target_ratio")
    assert LCMEngine.summary_target_ratio == 0.0


def test_session_end_busy_timeout_raised():
    assert _SESSION_END_BUSY_TIMEOUT_MS >= 500


def test_windows_mmap_size_defaults_zero_and_respects_override(monkeypatch, tmp_path):
    monkeypatch.delenv("LCM_SQLITE_MMAP_SIZE", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    assert _default_sqlite_mmap_size() == 0

    conn = sqlite3.connect(str(tmp_path / "win.db"))
    try:
        configure_connection(conn)
        assert conn.execute("PRAGMA mmap_size").fetchone()[0] == 0
    finally:
        conn.close()

    monkeypatch.setenv("LCM_SQLITE_MMAP_SIZE", "67108864")
    assert _default_sqlite_mmap_size() == 67_108_864


def test_compaction_catches_sqlite_database_error_and_preserves_messages(tmp_path, monkeypatch):
    config = LCMConfig(database_path=str(tmp_path / "compaction_err.db"))
    engine = LCMEngine(config=config)
    try:
        engine.on_session_start("sess-compaction-err", platform="local", context_length=200_000)

        def _boom(_messages):
            raise sqlite3.DatabaseError("database disk image is malformed")

        monkeypatch.setattr(engine, "_ingest_messages", _boom)
        msgs = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
        ]
        out = engine.compress(msgs, current_tokens=150_000)
        assert out == msgs
        assert engine._last_compression_status == "error"
        assert "malformed" in engine._last_compression_noop_reason
        assert engine._ingest_failure_count == 1
        assert engine._compress_boundary_marker is None
    finally:
        engine.shutdown()


def test_overflow_recovery_assembly_cap_does_not_collapse_to_one(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "overflow_cap.db"),
        max_assembly_tokens=98_304,
    )
    engine = LCMEngine(config=config)
    try:
        engine.on_session_start("sess-overflow", platform="local", context_length=196_608)
        msgs = [{"role": "user", "content": "short message"}]
        # Observed prompt tokens >> max_assembly_tokens (e.g. 140k system prompt overhead)
        cap = engine._overflow_recovery_assembly_cap(observed_tokens=180_000, messages=msgs)
        assert cap == 98_304
        # Normal case where overhead < cap still subtracts overhead
        cap_normal = engine._overflow_recovery_assembly_cap(observed_tokens=40_000, messages=msgs)
        assert 50_000 < cap_normal < 98_304
    finally:
        engine.shutdown()


def test_ignored_and_stateless_sessions_create_no_empty_lifecycle_row(tmp_path):
    for key in ("ignore_session_patterns", "stateless_session_patterns"):
        config = LCMConfig(
            database_path=str(tmp_path / f"{key}.db"),
            **{key: ["cron_*"]},
        )
        engine = LCMEngine(config=config)
        try:
            engine.on_session_start("cron_job_1", platform="cron", context_length=200_000)
            engine.on_session_end("cron_job_1", [{"role": "user", "content": "tick"}])
            assert engine._lifecycle.row_count() == 0
            doctor = json.loads(engine.handle_tool_call("lcm_doctor", {}))
            check = next(c for c in doctor["checks"] if c["check"] == "lifecycle_fragmentation")
            assert check["status"] == "pass"
        finally:
            engine.shutdown()


def test_two_stage_fts_search_uses_cte_and_deterministic_store_id_tiebreak(tmp_path):
    store = MessageStore(tmp_path / "search.db")
    try:
        fixed_ts = 1_700_000_000.0
        ids = []
        for i in range(30):
            ids.append(
                store.append(
                    "sess1",
                    {
                        "role": "assistant",
                        "content": f"commonword body {i}",
                        "timestamp": fixed_ts,
                    },
                )
            )
        store._conn.execute("UPDATE messages SET timestamp = ?", (fixed_ts,))
        store._conn.commit()

        statements: list[str] = []
        store._conn.set_trace_callback(statements.append)
        try:
            hits = store.search("commonword", session_id="sess1", limit=10, sort="recency")
        finally:
            store._conn.set_trace_callback(None)

        assert [h["store_id"] for h in hits] == list(reversed(ids))[:10]
        fts_sql = [s for s in statements if "WITH top(rid) AS (" in s]
        assert fts_sql, "Expected two-stage CTE FTS query"
        cte_body, outer = fts_sql[0].split("WITH top(rid) AS (", 1)[1].split(")\n", 1)
        assert "snippet(" not in cte_body
        assert "snippet(" in outer
    finally:
        store.close()


def test_background_integrity_scan_survives_metadata_write_error(tmp_path, monkeypatch):
    store = MessageStore(tmp_path / "bg_scan.db")
    store.append("s1", {"role": "user", "content": "hello world"})
    db_path = str(tmp_path / "bg_scan.db")
    store.close()

    import hermes_lcm.db_bootstrap as db_bootstrap

    monkeypatch.setattr(
        db_bootstrap,
        "_record_integrity_failed",
        lambda *a, **kw: (_ for _ in ()).throw(sqlite3.DatabaseError("metadata index corrupt")),
    )
    monkeypatch.setattr(
        db_bootstrap,
        "check_external_content_fts_integrity",
        lambda *a, **kw: {"status": "fail", "detail": "synthetic fts error"},
    )
    # Must not raise even when failure-recorder upsert hits sqlite3.DatabaseError
    _run_background_integrity_scan(db_path, build_message_fts_spec(), 1_700_000_000.0)
