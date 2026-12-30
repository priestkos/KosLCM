"""Regression coverage for interactive summary cost and deferred merges."""
import pytest

from hermes_lcm import escalation
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_tokens


@pytest.mark.parametrize("level", [1, 2, 3])
def test_requested_and_stored_budgets(monkeypatch, level):
    requests = []

    def generate(prompt, max_tokens, **kwargs):
        requests.append(max_tokens)
        return "start " + "文" * 150 + " end" if len(requests) == level else None

    monkeypatch.setattr(escalation, "_invoke_summary_llm_chain", generate)
    text, used = escalation.summarize_with_escalation("raw " * 5000, 5000, 64)
    assert used == level
    assert requests == [64, 32][:level]
    assert 0 < count_tokens(text) <= (32 if level == 2 else 64)


def test_configured_cap_applies_to_merge(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_SUMMARY_MAX_TOKENS", "512")
    config = LCMConfig.from_env()
    config.database_path = str(tmp_path / "test.db")
    engine = LCMEngine(config=config)
    engine._session_id = "test"
    nodes = seed(engine)
    requested = []

    def generate(prompt, max_tokens, **kwargs):
        requested.append(max_tokens)
        return "summary " * 1600

    monkeypatch.setattr(escalation, "_invoke_summary_llm_chain", generate)
    _, size, _ = engine._condense_summary_nodes(nodes)
    assert requested == [512]
    assert 0 < size <= 512


def seed(engine):
    nodes = []
    for i in range(4):
        node = SummaryNode(session_id="test", depth=0, summary="old " * 4000,
                           source_ids=[i + 1], token_count=4000, source_token_count=9000,
                           source_type="messages", created_at=i + 1)
        engine._dag.add_node(node)
        nodes.append(node)
    return nodes

@pytest.mark.parametrize("stale", [False, True])
def test_deferred_merge_does_not_block_or_publish_stale_sources(tmp_path, monkeypatch, stale):
    import threading
    import hermes_lcm.engine as module

    config = LCMConfig(database_path=str(tmp_path / "defer.db"))
    config.defer_condensation_enabled = True
    engine = LCMEngine(config=config)
    engine._session_id = "test"
    nodes = seed(engine)
    started, release = threading.Event(), threading.Event()
    caller = threading.get_ident()

    def generate(**kwargs):
        assert threading.get_ident() != caller, "interactive merge"
        started.set()
        assert release.wait(5)
        return "bounded merge", 1

    monkeypatch.setattr(module, "summarize_with_escalation", generate)
    try:
        engine._maybe_condense(leaf_compacted_this_turn=True)
        assert engine._last_condensation_suppressed_reason == "deferred"
        assert engine.schedule_deferred_condensation("test")
        assert started.wait(3)
        assert engine._dag.count_at_depth("test", 1) == 0
        engine._session_id = "other"
        if stale:
            engine._dag.delete_session_nodes("test")
    finally:
        release.set()
    assert engine.drain_deferred_condensation(timeout=5)
    assert not engine._dag.get_session_nodes("other")
    if stale:
        assert not engine._dag.get_session_nodes("test")
    else:
        parents = engine._dag.get_uncondensed_at_depth("test", 1)
        assert len(parents) == 1
        assert parents[0].source_ids == [n.node_id for n in nodes]
        assert engine._dag.count_at_depth("test", 0) == 4


@pytest.mark.parametrize("reason", ["force_overflow", "critical_budget_pressure"])
def test_pressure_still_merges_inline(tmp_path, monkeypatch, reason):
    config = LCMConfig(database_path=str(tmp_path / "pressure.db"))
    config.defer_condensation_enabled = True
    engine = LCMEngine(config=config)
    engine._session_id = "test"
    seed(engine)
    monkeypatch.setattr("hermes_lcm.engine.summarize_with_escalation", lambda **kw: ("ok", 1))
    engine._maybe_condense(leaf_compacted_this_turn=True, **{reason: True})
    assert engine._dag.count_at_depth("test", 1) == 1

def test_leaf_cap_and_provenance(tmp_path, monkeypatch):
    config = LCMConfig(database_path=str(tmp_path / "leaf.db"), summary_max_tokens=512)
    engine = LCMEngine(config=config)
    engine._session_id = "test"
    messages = [{"role": "user", "content": "context " * 8000}]
    engine._current_compress_store_ids_by_message_id = {id(messages[0]): 71}
    calls = []

    def generate(prompt, max_tokens, **kwargs):
        calls.append(max_tokens)
        return "oversize " * 1000

    monkeypatch.setattr(escalation, "_invoke_summary_llm_chain", generate)
    chunk, _, summary, level, attempts = engine._summarize_leaf_chunk_with_rescue(messages)
    assert calls == [512] and level == attempts == 1
    assert chunk == messages and count_tokens(summary) <= 512
    assert engine._current_compress_store_ids_by_message_id[id(chunk[0])] == 71


def test_optional_merge_never_replaces_sources_with_truncated_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_DEFER_CONDENSATION_ENABLED", "true")
    config = LCMConfig.from_env()
    config.database_path = str(tmp_path / "outage.db")
    engine = LCMEngine(config=config)
    engine._session_id = "test"
    seed(engine)
    monkeypatch.setattr("hermes_lcm.engine.summarize_with_escalation", lambda **kw: ("cut", 3))
    engine._maybe_condense(leaf_compacted_this_turn=True)
    assert not engine.schedule_deferred_condensation("other")
    assert engine.schedule_deferred_condensation("test")
    assert engine.drain_deferred_condensation(timeout=5)
    assert len(engine._dag.get_uncondensed_at_depth("test", 0)) == 4
