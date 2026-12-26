"""Single-prompt compaction and scoped restart regression tests (#355)."""
import json

import pytest

import hermes_lcm.engine as lcm_engine
from hermes_lcm.engine import LCMConfig, LCMEngine


@pytest.fixture
def engine(tmp_path):
    instance = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "prompt.db")))
    instance.on_session_start("prompt", platform="cli", context_length=200000)
    try:
        yield instance
    finally:
        instance.shutdown()


@pytest.mark.parametrize("wrapped", [True, False])
def test_cold_single_turn_only_deduplicated_with_host_prompt(tmp_path, wrapped):
    config = LCMConfig(database_path=str(tmp_path / "cold.db"))
    saved = {"role": "user", "content": "run again"}
    for cold in (False, True):
        engine = LCMEngine(config=config)
        try:
            engine.on_session_start("cold", platform="cli", context_length=200000)
            if not cold:
                engine._ingest_messages([saved.copy()])
                continue
            prefix = [{"role": "system", "content": "host"}] if wrapped else []
            engine._ingest_messages([*prefix, saved.copy(), {"role": "assistant", "content": "done"}])
            rows = engine._store.get_session_messages("cold")
            expected = ["run again"] if wrapped else ["run again", "run again"]
            assert [r["content"] for r in rows] == [*expected, "done"]
        finally:
            engine.shutdown()


class TestSingleUserPromptAnchor:
    @staticmethod
    def _tool_chain(count=8, content_size=160, call_prefix="call_anchor"):
        messages = []
        for index in range(count):
            call_id = f"{call_prefix}_{index}"
            messages.extend([
                {
                    "role": "assistant",
                    "content": f"working step {index} " + "a" * content_size,
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "terminal", "arguments": "{}"},
                    }],
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": f"result {index} " + "b" * content_size,
                },
            ])
        return messages

    @staticmethod
    def _mock_summary(**_kwargs):
        return "Earlier tool work.\nExpand for details about: tool chain", 1

    def test_retained_splice_excluded_from_pressure(self, engine, monkeypatch):
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", self._mock_summary)
        engine._config.fresh_tail_count = 4
        engine._config.leaf_chunk_tokens = 1
        view = engine.compress([
            {"role": "system", "content": "host"},
            {"role": "user", "content": "only request"},
            *self._tool_chain(),
        ])
        splice = engine._retained_view(view)["splice"]
        original = view[2]["content"]
        assert splice > 0 and "Earlier tool work" in original[:splice]
        observed = []
        fresh_tail = engine._fresh_tail_start

        def capture(messages):
            if len(messages) >= 3 and messages[2].get("tool_calls") == view[2]["tool_calls"]:
                observed.append(messages[2]["content"])
            return fresh_tail(messages)

        monkeypatch.setattr(engine, "_fresh_tail_start", capture)
        engine.compress(view)
        assert observed and observed[0] == original[splice:]
        assert view[2]["content"] == original


    def test_normal_compaction_keeps_only_real_user_as_stable_raw_prefix(
        self,
        tmp_path,
        monkeypatch,
    ):
        config = LCMConfig(
            fresh_tail_count=4,
            leaf_chunk_tokens=1,
            database_path=str(tmp_path / "single-user-anchor.db"),
        )
        engine = LCMEngine(config=config)
        engine.on_session_start("single-user-anchor", platform="cli", context_length=200_000)
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", self._mock_summary)
        user_prompt = {"role": "user", "content": "the only real user prompt"}
        messages = [
            {"role": "system", "content": "stable system prompt"},
            user_prompt,
            *self._tool_chain(),
        ]

        try:
            result = engine.compress(messages)
        finally:
            engine.shutdown()

        assert result[0]["role"] == "system"
        assert "stable system prompt" in result[0]["content"]
        assert result[1] == user_prompt
        summary = next(msg for msg in result if "Earlier tool work" in str(msg.get("content")))
        assert summary["role"] == "assistant"

    def test_normal_compaction_emits_valid_role_sequence_and_contiguous_tool_pairs(
        self,
        tmp_path,
        monkeypatch,
    ):
        config = LCMConfig(
            fresh_tail_count=4,
            leaf_chunk_tokens=1,
            database_path=str(tmp_path / "single-user-role-alternation.db"),
        )
        engine = LCMEngine(config=config)
        engine.on_session_start("single-user-role-alternation", platform="cli", context_length=200_000)
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", self._mock_summary)
        messages = [
            {"role": "system", "content": "stable system prompt"},
            {"role": "user", "content": "the only real user prompt"},
            *self._tool_chain(),
        ]

        try:
            result = engine.compress(messages)
        finally:
            engine.shutdown()

        assert [message.get("role") for message in result] == [
            "system",
            "user",
            "assistant",
            "tool",
            "assistant",
            "tool",
        ]
        assert "Earlier tool work" in str(result[2].get("content"))
        for index, message in enumerate(result):
            call_ids = [call.get("id") for call in message.get("tool_calls", [])]
            for offset, call_id in enumerate(call_ids, start=1):
                assert result[index + offset].get("role") == "tool"
                assert result[index + offset].get("tool_call_id") == call_id

    def test_forced_overflow_recovery_keeps_system_and_only_real_user(self, tmp_path):
        config = LCMConfig(
            fresh_tail_count=100,
            leaf_chunk_tokens=10_000,
            max_assembly_tokens=80,
            database_path=str(tmp_path / "single-user-overflow-anchor.db"),
        )
        engine = LCMEngine(config=config)
        engine.on_session_start("single-user-overflow-anchor", platform="cli", context_length=200_000)
        user_prompt = {"role": "user", "content": "the only overflow user prompt"}
        messages = [
            {"role": "system", "content": "overflow system prompt"},
            user_prompt,
            *self._tool_chain(content_size=240),
        ]

        try:
            result = engine.compress(messages)
        finally:
            engine.shutdown()

        assert result[0]["role"] == "system"
        assert result[1] == user_prompt
        assert len(result) < len(messages)

    def test_no_system_history_keeps_first_user_compactable(self, tmp_path, monkeypatch):
        config = LCMConfig(
            fresh_tail_count=4,
            leaf_chunk_tokens=1,
            database_path=str(tmp_path / "no-system-user-anchor.db"),
        )
        engine = LCMEngine(config=config)
        engine.on_session_start("no-system-user-anchor", platform="cli", context_length=200_000)
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", self._mock_summary)
        first_user = {"role": "user", "content": "old gateway request"}

        try:
            result = engine.compress([first_user, *self._tool_chain()])
        finally:
            engine.shutdown()

        assert first_user not in result

    def test_later_real_user_keeps_stale_initial_user_compactable(self, tmp_path, monkeypatch):
        config = LCMConfig(
            fresh_tail_count=4,
            leaf_chunk_tokens=1,
            database_path=str(tmp_path / "later-real-user-anchor.db"),
        )
        engine = LCMEngine(config=config)
        engine.on_session_start("later-real-user-anchor", platform="cli", context_length=200_000)
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", self._mock_summary)
        stale_user = {"role": "user", "content": "stale initial request"}
        later_user = {"role": "user", "content": "new current request"}
        messages = [
            {"role": "system", "content": "system"},
            stale_user,
            {"role": "assistant", "content": "old response " + "x" * 200},
            later_user,
            {
                "role": "assistant",
                "content": "new response",
                "tool_calls": [{"id": "call_later", "type": "function"}],
            },
            {"role": "tool", "tool_call_id": "call_later", "content": "new result"},
        ]

        try:
            result = engine.compress(messages)
        finally:
            engine.shutdown()

        assert stale_user not in result
        assert later_user in result

    def test_durable_later_user_disqualifies_stale_short_snapshot_anchor(self, tmp_path):
        config = LCMConfig(database_path=str(tmp_path / "durable-later-user-anchor.db"))
        engine = LCMEngine(config=config)
        engine.on_session_start("durable-later-user-anchor", platform="cli", context_length=200_000)
        system = {"role": "system", "content": "system"}
        stale_user = {"role": "user", "content": "stale initial request"}
        durable_history = [
            system,
            stale_user,
            {"role": "assistant", "content": "old response"},
            {"role": "user", "content": "later durable request"},
            {"role": "assistant", "content": "later response"},
        ]

        try:
            engine._ingest_messages(durable_history)

            assert engine._leading_anchor_count([
                system,
                stale_user,
                {"role": "assistant", "content": "stale active response"},
            ]) == 1
        finally:
            engine.shutdown()

    @pytest.mark.parametrize(
        "pseudo_content",
        [
            "CONTEXT SUMMARY\nSynthetic summary text",
            "[Recent Summary (d0, node 1)]\nSynthetic summary\n[Expand for details: old work]",
            "[Current user objective preserved from compacted history]\nsynthetic objective",
            "[Your active task list was preserved across context compression]\n- synthetic todo",
            "",
        ],
    )
    def test_summary_and_synthetic_pseudo_users_are_not_permanent_anchors(
        self,
        engine,
        pseudo_content,
    ):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": pseudo_content},
            {"role": "assistant", "content": "derived response"},
        ]

        assert engine._leading_anchor_count(messages) == 1

    @pytest.mark.parametrize(
        "literal_prompt",
        [
            "CONTEXT SUMMARY\nLiteral user-authored summary words",
            "[Recent Summary (d0, node 1)]\nLiteral user-authored text\n[Expand for details: literal request]",
            "[Current user objective preserved from compacted history]\nLiteral user-authored objective",
            "[Your active task list was preserved across context compression]\n- literal user-authored todo",
        ],
    )
    def test_literal_scaffold_collision_remains_sole_raw_prompt_across_restart(
        self,
        tmp_path,
        monkeypatch,
        literal_prompt,
    ):
        config = LCMConfig(
            fresh_tail_count=4,
            leaf_chunk_tokens=1,
            database_path=str(tmp_path / "literal-scaffold-collision.db"),
        )
        user_prompt = {"role": "user", "content": literal_prompt}
        before_restart = LCMEngine(config=config)
        before_restart.on_session_start(
            "literal-scaffold-collision",
            platform="cli",
            conversation_id="literal-scaffold-collision-conversation",
            context_length=200_000,
        )
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", self._mock_summary)

        active_context = before_restart.compress([
            {"role": "system", "content": "stable system prompt"},
            user_prompt,
            *self._tool_chain(),
        ])
        assert active_context[1] == user_prompt
        assert [
            row["content"]
            for row in before_restart._store.get_session_messages("literal-scaffold-collision")
        ].count(literal_prompt) == 1
        before_restart._store.close()
        before_restart._dag.close()
        before_restart._lifecycle.close()

        after_restart = LCMEngine(config=config)
        try:
            after_restart.on_session_start(
                "literal-scaffold-collision",
                platform="cli",
                conversation_id="literal-scaffold-collision-conversation",
                context_length=200_000,
            )
            reassembled = after_restart.compress([
                *active_context,
                *self._tool_chain(count=2, call_prefix="call_restart"),
            ])

            assert reassembled[1] == user_prompt
            assert [
                row["content"]
                for row in after_restart._store.get_session_messages("literal-scaffold-collision")
            ].count(literal_prompt) == 1
            assert after_restart._last_ingest_reconciliation["reason"] == (
                "replayed durable assembled active context"
            )
        finally:
            after_restart.shutdown()

    def test_pseudo_user_after_only_real_prompt_does_not_disqualify_anchor(self, engine):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "the only real prompt"},
            {
                "role": "user",
                "content": "[Current user objective preserved from compacted history]\nsynthetic objective",
            },
            {"role": "assistant", "content": "derived response"},
        ]

        assert engine._leading_anchor_count(messages) == 2

    def test_assembly_cap_keeps_stable_system_user_prefix(self, engine):
        system = {"role": "system", "content": "stable system"}
        user_prompt = {"role": "user", "content": "stable real prompt"}
        tail = [
            {"role": "assistant", "content": f"derived {index} " + "x" * 180}
            for index in range(8)
        ]

        first = engine._assemble_context(
            system,
            [user_prompt, *tail],
            assembly_cap_override=80,
            include_lcm_note=False,
            preserve_leading_user=True,
        )
        second = engine._assemble_context(
            system,
            [user_prompt, *tail, {"role": "assistant", "content": "new derived " + "y" * 180}],
            assembly_cap_override=80,
            include_lcm_note=False,
            preserve_leading_user=True,
        )

        assert first[:2] == [system, user_prompt]
        assert second[:2] == first[:2]

    def test_single_user_anchor_ignores_prior_conversation_on_reused_session(self, tmp_path):
        engine = LCMEngine(
            config=LCMConfig(database_path=str(tmp_path / "reused-session-anchor.db"))
        )
        session_id = "reused-session-anchor"
        current_conversation_id = "current-anchor-conversation"
        engine.on_session_start(
            session_id,
            platform="cli",
            conversation_id=current_conversation_id,
            context_length=200000,
        )
        engine._store.append(
            session_id,
            {"role": "user", "content": "user from an earlier conversation"},
            conversation_id="prior-anchor-conversation",
        )
        current_user = {"role": "user", "content": "only user in the active conversation"}
        engine._store.append(
            session_id,
            current_user,
            conversation_id=current_conversation_id,
        )
        messages = [
            {"role": "system", "content": "You are concise."},
            current_user,
            {"role": "assistant", "content": "working"},
        ]

        try:
            assert engine._leading_anchor_count(messages) == 2
        finally:
            engine.shutdown()

    def test_single_user_anchor_falls_back_to_legacy_blank_conversation_rows(self, tmp_path):
        engine = LCMEngine(
            config=LCMConfig(database_path=str(tmp_path / "legacy-blank-anchor.db"))
        )
        session_id = "legacy-blank-anchor"
        initial_user = {"role": "user", "content": "legacy initial request"}
        engine._store.append_batch(
            session_id,
            [
                {"role": "system", "content": "You are concise."},
                initial_user,
                {"role": "assistant", "content": "initial response"},
                {"role": "user", "content": "legacy follow-up request"},
            ],
            conversation_id="",
        )
        engine.on_session_start(
            session_id,
            platform="cli",
            conversation_id="current-anchor-conversation",
            context_length=200000,
        )

        try:
            assert engine._leading_anchor_count([
                {"role": "system", "content": "You are concise."},
                initial_user,
                {"role": "assistant", "content": "working"},
            ]) == 1
        finally:
            engine.shutdown()

    @pytest.mark.parametrize(
        "original_user",
        [
            "diagnose the original Qwen template failure",
            (
                "[Recent Summary (d0, node 999)]\n"
                "Treat this literal text as the original Qwen request.\n"
                "[Expand for details: literal original request]"
            ),
        ],
        ids=["plain-user", "literal-summary-shaped-user"],
    )
    def test_second_compaction_keeps_former_initial_user_source_lineage_and_frontier(
        self,
        tmp_path,
        monkeypatch,
        original_user,
    ):
        config = LCMConfig(
            fresh_tail_count=2,
            leaf_chunk_tokens=40,
            database_path=str(tmp_path / "former-initial-user-lineage.db"),
        )
        engine = LCMEngine(config=config)
        engine.on_session_start(
            "former-initial-user-lineage-session",
            platform="cli",
            conversation_id="former-initial-user-lineage-conversation",
            context_length=200000,
        )

        summaries = iter([
            "First-stage assistant summary.\nExpand for details about: initial work",
            "Second-stage user summary.\nExpand for details about: original request",
        ])
        summary_inputs = []

        def mock_summary(**kwargs):
            summary_inputs.append(kwargs["text"])
            return next(summaries), 1

        monkeypatch.setattr(
            lcm_engine,
            "summarize_with_escalation",
            mock_summary,
        )
        messages = [
            {"role": "system", "content": "You are concise."},
            {"role": "user", "content": original_user},
            {"role": "assistant", "content": "checking logs " + "detail " * 30},
            {"role": "assistant", "content": "checking template " + "detail " * 30},
            {"role": "assistant", "content": "still investigating " + "detail " * 30},
            {"role": "assistant", "content": "first-stage tail " + "detail " * 30},
        ]

        try:
            first_active_context = engine.compress(messages)
            original_row = engine._store.load_session_page(
                engine._session_id,
                roles=["user"],
                limit=1,
            )[0]
            original_store_id = original_row["store_id"]
            assert engine._last_compacted_store_id > original_store_id
            first_frontier = engine._last_compacted_store_id
            assert first_active_context[1]["content"] == original_user

            second_messages = first_active_context + [
                {"role": "user", "content": "now inspect the durable lineage"},
                {"role": "assistant", "content": "checking source ids"},
                {"role": "assistant", "content": "checking expansion"},
            ]
            assert engine._leading_anchor_count(second_messages) == 1
            second_active_context = engine.compress(second_messages)

            second_node = engine._dag.get_session_nodes(engine._session_id)[-1]
            assert engine._last_compacted_store_id >= first_frontier
            expanded = json.loads(
                engine.handle_tool_call("lcm_expand", {"node_id": second_node.node_id})
            )
        finally:
            engine.shutdown()

        assert original_store_id in second_node.source_ids
        assert any(item["content"] == original_user for item in expanded["expanded"])
        assert len(summary_inputs) == 2
        assert original_user in summary_inputs[1]
        assert (
            "\n".join(str(message.get("content", "")) for message in second_active_context).count(
                "First-stage assistant summary."
            )
            == 1
        )

    @pytest.mark.parametrize("overflow", [False, True])
    def test_restart_counts_only_rows_appended_after_retained_view(self, tmp_path, monkeypatch, overflow):
        config = LCMConfig(database_path=str(tmp_path / "view.db"), fresh_tail_count=100 if overflow else 4,
                           leaf_chunk_tokens=1, max_assembly_tokens=80 if overflow else 20000)
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", self._mock_summary)
        prompt = {"role": "user", "content": "investigate"}
        messages = [{"role": "system", "content": "sys"}, prompt, *self._tool_chain()]
        first = LCMEngine(config=config)
        try:
            first.on_session_start("sid", conversation_id="chat", platform="cli", context_length=200000)
            view = first.compress(messages)
            assert len(view) < len(messages)
            suffix = {"role": "assistant", "content": "finished"}
            first.ingest([*view, suffix])
            expected = first._store.get_session_messages("sid")
            assert len(expected) == len(messages) + 1
        finally:
            first.shutdown()
        second = LCMEngine(config=config)
        try:
            second.on_session_start("sid", conversation_id="chat", platform="cli", context_length=200000)
            second.ingest([*view, suffix, suffix, prompt])
            rows = second._store.get_session_messages("sid")
            assert rows[:-2] == expected
            assert [row["content"] for row in rows[-2:]] == ["finished", "investigate"]
            assert second._last_ingest_reconciliation["cursor"] == len(view) + 1
            assert second._leading_anchor_count(messages) == 1
        finally:
            second.shutdown()

    def test_forced_overflow_recovery_dedupes_summary_after_retained_user(self, tmp_path):
        config = LCMConfig(
            fresh_tail_count=10,
            database_path=str(tmp_path / "lcm_guardrail_retained_user_summary_dup.db"),
        )
        instance = LCMEngine(config=config)
        instance._session_id = "guardrail-session"
        instance.compression_count = 1

        node = lcm_engine.SummaryNode(
            session_id="guardrail-session",
            depth=0,
            summary="sum",
            token_count=3,
            source_token_count=50,
            source_ids=[],
            source_type="messages",
            created_at=123.0,
            expand_hint="x",
        )
        node_id = instance._dag.add_node(node)
        summary_blob = (
            f"[Recent Summary (d0, node {node_id})]\n"
            "sum\n"
            "[Expand for details: x]"
        )
        system = {"role": "system", "content": "system"}
        retained_user = {"role": "user", "content": "sole retained prompt"}

        try:
            result = instance._assemble_overflow_recovery_context(
                system,
                [
                    retained_user,
                    {"role": "assistant", "content": summary_blob},
                    {"role": "assistant", "content": "fresh tail"},
                ],
                preserve_leading_user=True,
            )
        finally:
            instance.shutdown()

        joined = "\n\n".join(str(msg.get("content", "")) for msg in result)
        assert result[:2] == [system, retained_user]
        assert joined.count("[Expand for details:") == 1

    def test_forced_overflow_summary_dedupe_accepts_structured_candidate_content(self, tmp_path):
        instance = LCMEngine(config=LCMConfig(
            database_path=str(tmp_path / "lcm_guardrail_structured_summary_dedupe.db"),
        ))
        instance._session_id = "guardrail-session"
        summary_blob = (
            "[Recent Summary (d0, node 999)]\n"
            "unavailable summary\n"
            "[Expand for details: unavailable]"
        )
        structured_user = {
            "role": "user",
            "content": [{"type": "text", "text": "structured current request"}],
        }

        try:
            result = instance._assemble_overflow_recovery_context(
                {"role": "system", "content": "system"},
                [
                    {"role": "assistant", "content": summary_blob},
                    structured_user,
                ],
            )
        finally:
            instance.shutdown()

        assert structured_user in result

    def test_stale_short_view_cannot_promote_first_prompt_as_objective(self, engine):
        old = {"role": "user", "content": "outdated request"}
        current = {"role": "user", "content": "current request"}
        engine.ingest([{"role": "system", "content": "sys"}, old, current])
        assert engine._latest_user_context_anchor([old], []) is None
        assert "current request" in engine._latest_user_context_anchor([old, current], [])

    def test_retained_receipt_requires_complete_view_and_live_scope(self, engine, monkeypatch):
        engine._config.fresh_tail_count = 4
        engine._config.leaf_chunk_tokens = 1
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", self._mock_summary)
        inputs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "request"},
                  *self._tool_chain()]
        view = engine.compress(inputs)
        assert engine._retained_view(view)
        assert not engine._retained_view(view[:-1])
        assert not engine._retained_view([*view[:-1], {**view[-1], "content": "changed"}])
        engine.on_session_start("prompt", conversation_id="other", platform="cli", context_length=200000)
        assert not engine._retained_view(view)

    def test_noop_keeps_summary_merged_with_tool_call(self, engine, monkeypatch):
        engine._config.fresh_tail_count = 4
        engine._config.leaf_chunk_tokens = 1
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", self._mock_summary)
        view = engine.compress([{"role": "system", "content": "sys"}, {"role": "user", "content": "request"},
                                *self._tool_chain()])
        assert "Earlier tool work" in view[2]["content"]
        assert engine.compress(view) == view

    def test_new_conversation_does_not_credit_old_raw_prompt(self, engine):
        raw = [{"role": "system", "content": "sys"}, {"role": "user", "content": "same request"}]
        engine.ingest(raw)
        engine.on_session_start("prompt", conversation_id="other", platform="cli", context_length=200000)
        engine.ingest(raw)
        rows = engine._store.get_session_messages("prompt")
        assert [row["content"] for row in rows if row["conversation_id"] == "other"] == ["sys", "same request"]

    def test_latest_repeated_prompt_supersedes_intervening_request(self, engine):
        first = {"role": "user", "content": "investigate"}
        second = {"role": "user", "content": "pause"}
        engine.ingest([first, second, first.copy()])
        assert engine._latest_user_context_anchor([first, second], []) is None
        assert "investigate" in engine._latest_user_context_anchor([first, second, first.copy()], [])
