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


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_literal_summary_in_raw_backlog_has_expandable_lineage(tmp_path, monkeypatch, role):
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summary)
    with session(tmp_path) as engine:
        engine.compress([anchor()[0], {"role": role, "content": LITERAL}, *backlog(),
                         {"role": "user", "content": "new task"}])
        row = engine._store.get_session_messages("shared")[1]
        assert row["content"] == LITERAL
        node = engine._dag.get_session_nodes("shared")[0]
        assert row["store_id"] in node.source_ids


def test_merged_tool_call_is_not_discardable_scaffolding(tmp_path):
    with session(tmp_path) as engine:
        merged = {"role": "assistant", "content": LITERAL + "\n\n---\n\nchecking",
                  "tool_calls": [{"id": "a", "function": {"name": "check", "arguments": "{}"}}]}
        assert not engine._is_replayed_context_scaffold_message(merged)


def test_local_rendering_quoted_as_prompt_only_appears_once(tmp_path, monkeypatch):
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summary)
    with session(tmp_path) as engine:
        engine.compress(anchor() + backlog())
        node = engine._dag.get_session_nodes("shared")[0]
        quoted = (f"[Recent Summary (d0, node {node.node_id})]\n{node.summary}\n"
                  f"[Expand for details: {node.expand_hint}]")
        prompt = {"role": "user", "content": quoted}
        view = engine._assemble_context(anchor()[0], [prompt, *backlog()[-2:]], preserve_leading_user=True)
        assert view[1] == prompt
        assert sum(m["content"].count(quoted) for m in view) == 1


@pytest.mark.parametrize("changed", [False, True])
def test_serialized_system_annotation_requires_original_row(tmp_path, changed):
    import json

    parts = [{"type": "text", "text": "original"},
             {"type": "image_url", "image_url": {"url": "https://example.test/system.png"}}]
    with session(tmp_path) as engine:
        engine.ingest([{"role": "system", "content": parts}, anchor()[1]])
        emitted = engine._append_lcm_note_to_content(parts)
    if changed:
        emitted[0] = {"type": "text", "text": "new policy"}
    replay = json.dumps(emitted, ensure_ascii=False, sort_keys=True)
    with session(tmp_path) as engine:
        engine.ingest([{"role": "system", "content": replay}])
        systems = [r for r in engine._store.get_session_messages("shared") if r["role"] == "system"]
        assert len(systems) == (2 if changed else 1)
        if changed:
            assert systems[-1]["content"] == replay


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("changed", [False, True])
def test_annotated_system_requires_matching_scoped_source(tmp_path, structured, changed):
    def system(text):
        content = [{"type": "text", "text": text}] if structured else text
        return {"role": "system", "content": content}

    with session(tmp_path) as engine:
        engine.ingest([system("original"), anchor()[1]])
        message = system("different" if changed else "original")
        message["content"] = engine._append_lcm_note_to_content(message["content"])
    with session(tmp_path) as engine:
        engine.ingest([message])
        rows = engine._store.get_session_messages("shared")
        assert len(rows) == (3 if changed else 2)
        if changed:
            assert "different" in rows[-1]["content"]


@pytest.mark.parametrize("partial", [False, True])
def test_changed_system_only_credits_complete_retained_body(tmp_path, monkeypatch, partial):
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summary)
    raw = anchor() + backlog()
    with session(tmp_path) as engine:
        view = engine.compress(raw)
        assert len(view) > 2 and engine._retained_view(view)
    changed = {"role": "system", "content": "new host policy"}
    delta = {"role": "user", "content": "continue"}
    body = view[1:-1] if partial else view[1:]
    incoming = [changed, *body, delta]
    with session(tmp_path) as engine:
        engine.ingest(incoming)
        rows = engine._store.get_session_messages("shared")
        expected = raw + (incoming if partial else [changed, delta])
        assert [r["content"] for r in rows] == [m["content"] for m in expected]
    if not partial:
        with session(tmp_path) as engine:
            engine.ingest(incoming + [{"role": "assistant", "content": "done"}])
            rows = engine._store.get_session_messages("shared")
            assert [r["content"] for r in rows] == [m["content"] for m in expected] + ["done"]


def test_replacement_system_after_already_durable_suffix(tmp_path, monkeypatch):
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summary)
    raw = anchor() + backlog()
    suffix = {"role": "assistant", "content": "already sent"}
    with session(tmp_path) as engine:
        view = engine.compress(raw)
        engine.ingest([*view, suffix])
        assert engine._store.get_session_count("shared") == len(raw) + 1
    replacement = {"role": "system", "content": "replacement"}
    delta = {"role": "user", "content": "next"}
    for _ in range(2):
        with session(tmp_path) as engine:
            engine.ingest([replacement, *view[1:], suffix, delta])
            rows = engine._store.get_session_messages("shared")
            expected = raw + [suffix, replacement, delta]
            assert [r["content"] for r in rows] == [m["content"] for m in expected]


def test_legacy_retained_suffix_is_not_appended_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summary)
    suffix = {"role": "assistant", "content": "already durable"}
    with session(tmp_path) as engine:
        view = engine.compress(anchor() + backlog())
        engine.ingest([*view, suffix])
        engine._store._conn.execute("UPDATE messages SET conversation_id = '' WHERE session_id = 'shared'")
        engine._store._conn.commit()
        before = engine._store.get_session_messages("shared")
        assert before[-1]["content"] == suffix["content"]
    with session(tmp_path) as engine:
        engine.ingest([*view, suffix, {"role": "user", "content": "continue"}])
        rows = engine._store.get_session_messages("shared")
        assert rows[:-1] == before
        assert rows[-1]["content"] == "continue"


@pytest.mark.parametrize("shared", [False, True])
def test_legacy_rebind_requires_unambiguous_scope(tmp_path, monkeypatch, shared):
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summary)
    with session(tmp_path) as engine:
        view = engine.compress(anchor() + backlog())
        receipt = engine._retained_view(view)
        assert receipt and receipt["frontier"] > receipt["prompt"]
        engine._store._conn.execute("UPDATE messages SET conversation_id = '' WHERE session_id = 'shared'")
        engine._store._conn.commit()
        if shared:
            engine._store.append_batch("shared", anchor(), conversation_id="other")
    with session(tmp_path) as engine:
        if shared:
            assert engine._retained_view(view) is None
            return
        engine.compress([*view, {"role": "user", "content": "next task"}, *backlog()[:2]])
        node = engine._dag.get_session_nodes("shared")[-1]
        assert receipt["prompt"] in node.source_ids
        assert engine._last_compacted_store_id >= receipt["frontier"]
        rows = engine._store.get_session_messages("shared")
        assert sum(r["content"] == "inspect" for r in rows) == 1
