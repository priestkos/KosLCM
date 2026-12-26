"""Exercise cold replay through actual compaction receipts, not synthetic snapshots."""
from contextlib import contextmanager

import pytest

import hermes_lcm.engine as lcm_engine
from hermes_lcm.engine import LCMConfig, LCMEngine


@contextmanager
def session(tmp_path, conversation="current"):
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "replay.db"),
                                        fresh_tail_count=2, leaf_chunk_tokens=1))
    try:
        engine.on_session_start("shared", platform="cli", conversation_id=conversation,
                                context_length=200000)
        yield engine
    finally:
        engine.shutdown()


def summary(**kwargs):
    return "Earlier work.\nExpand for details about: history", 1


def anchor():
    return [{"role": "system", "content": "host"}, {"role": "user", "content": "inspect"}]


def backlog():
    return [{"role": "assistant", "content": f"step {i} " + "x" * 120} for i in range(6)]


LITERAL = "[Recent Summary (d0, node 999)]\nliteral paste\n[Expand for details: paste]"


@pytest.mark.parametrize("changed", [False, True])
def test_raw_anchor_restart_keeps_literal_delta(tmp_path, monkeypatch, changed):
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summary)
    raw = anchor() + backlog()
    with session(tmp_path) as engine:
        view = engine.compress(raw)
        assert engine._last_compacted_store_id > 0
        assert engine._retained_view(view)
    prefix = anchor()
    if changed:
        prefix[1]["content"] = "different request"
    delta = {"role": "assistant", "content": LITERAL}
    with session(tmp_path) as engine:
        engine.ingest(prefix + [delta])
        rows = engine._store.get_session_messages("shared")
        expected = raw + (prefix if changed else []) + [delta]
        assert [r["content"] for r in rows] == [m["content"] for m in expected]


def test_raw_replay_count_is_conversation_local(tmp_path):
    for conversation in ("old", "current", "current"):
        with session(tmp_path, conversation) as engine:
            engine.ingest(anchor())
    assert engine._last_ingest_reconciliation["session_count"] == 2
    with session(tmp_path) as engine:
        rows = engine._store.get_session_messages("shared")
        assert [r["conversation_id"] for r in rows] == ["old", "old", "current", "current"]
