"""Tests for acp_adapter.events — callback factories for ACP notifications."""

import asyncio
import contextvars
import gc
import json
import threading
import uuid
import warnings
from concurrent.futures import Future
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import acp
from acp.schema import AgentPlanUpdate

from acp_adapter.events import (
    _send_update,
    flush_open_tool_calls,
    make_message_cb,
    make_step_cb,
    make_thinking_cb,
    make_tool_progress_cb,
)


@pytest.fixture()
def mock_conn():
    """Mock ACP Client connection."""
    conn = MagicMock(spec=acp.Client)
    conn.session_update = AsyncMock()
    return conn


@pytest.fixture()
def event_loop_fixture():
    """Create a real event loop for testing threadsafe coroutine submission."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# ---------------------------------------------------------------------------
# Tool progress callback
# ---------------------------------------------------------------------------


class TestToolProgressCallback:

    def test_tool_updates_keep_their_original_prompt_identity(self, mock_conn, event_loop_fixture):
        """A late callback must not be attributed to a later prompt."""
        first_id = str(uuid.uuid4())
        second_id = str(uuid.uuid4())
        first = make_tool_progress_cb(mock_conn, "session-1", event_loop_fixture, {}, {})
        second = make_tool_progress_cb(mock_conn, "session-1", event_loop_fixture, {}, {})
        source_turn = contextvars.ContextVar("test_prompt_identity", default=None)
        with patch("acp_adapter.events._prompt_message_id", source_turn, create=True), \
                patch("acp_adapter.events._send_update", return_value=True) as sent:
            source_turn.set(first_id)
            first("tool.started", "terminal", None, {"command": "first"}, tool_call_id="a")
            source_turn.set(second_id)
            second("tool.started", "terminal", None, {"command": "second"}, tool_call_id="b")
            # A delayed worker can read the newly installed callback from the
            # shared agent. Its captured source context still belongs to A.
            source_turn.set(first_id)
            second("tool.started", "terminal", None, {"command": "late"}, tool_call_id="late")
            first("tool.completed", "terminal", None, None, tool_call_id="a", result="done")
        updates = [call.args[3] for call in sent.call_args_list]
        assert [u.field_meta["switchboard"]["promptMessageId"] for u in updates] == [first_id, second_id, first_id, first_id]
        assert updates[-1].field_meta["switchboard"]["toolResultObserved"] is True

    def test_legacy_tool_updates_do_not_invent_a_prompt_identity(self, mock_conn, event_loop_fixture):
        progress = make_tool_progress_cb(mock_conn, "session-1", event_loop_fixture, {}, {})
        with patch("acp_adapter.events._send_update", return_value=True) as sent:
            progress("tool.started", "terminal", None, {"command": "x"}, tool_call_id="a")
        assert sent.call_args.args[3].field_meta is None

    def test_legacy_completion_with_missing_metadata_does_not_duplicate_flush(self, mock_conn, event_loop_fixture):
        from collections import deque
        ids, meta = {"terminal": deque(["old"])}, {}
        progress = make_tool_progress_cb(mock_conn, "session-1", event_loop_fixture, ids, meta)
        with patch("acp_adapter.events._send_update", return_value=True) as sent:
            progress("tool.completed", "terminal", None, None, tool_call_id="old", result="done")
            make_step_cb(mock_conn, "session-1", event_loop_fixture, ids, meta)(1, [{"name":"terminal", "result":"done"}])
        assert sent.call_count == 0

    def test_old_worker_context_survives_callback_replacement(self, mock_conn, event_loop_fixture):
        """A worker left behind by one prompt cannot acquire the next prompt's ID."""
        from acp_adapter import events
        from tools.thread_context import propagate_context_to_thread

        old_id, new_id = str(uuid.uuid4()), str(uuid.uuid4())
        current = {"callback": None}
        tokens = events._bind_turn_updates([], old_id)
        try:
            with patch("tools.thread_context._callback_api", return_value=()):
                worker = propagate_context_to_thread(lambda: current["callback"](
                    "tool.started", "terminal", None, {"command": "x"}, tool_call_id="old"))
        finally:
            events._reset_turn_updates(tokens)
        current["callback"] = make_tool_progress_cb(mock_conn, "session-1", event_loop_fixture, {}, {},
            turn_state={"switchboard_prompt_message_id": new_id})
        with patch("acp_adapter.events._send_update", return_value=True) as sent:
            thread = threading.Thread(target=worker)
            thread.start()
            thread.join(timeout=2)
        assert not thread.is_alive()
        assert sent.call_args.args[3].field_meta["switchboard"]["promptMessageId"] == old_id

    def test_forced_flush_is_not_an_observed_tool_result(self, mock_conn, event_loop_fixture):
        from acp_adapter import events
        prompt_id = str(uuid.uuid4())
        ids, meta = {}, {}
        progress = make_tool_progress_cb(mock_conn, "session-1", event_loop_fixture, ids, meta)
        tokens = events._bind_turn_updates([], prompt_id)
        try:
            with patch("acp_adapter.events._send_update", return_value=True) as sent:
                progress("tool.started", "terminal", None, {"command": "x"}, tool_call_id="a")
                assert flush_open_tool_calls(mock_conn, "session-1", event_loop_fixture, ids, meta,
                    {"switchboard_prompt_message_id": prompt_id}) == 1
        finally:
            events._reset_turn_updates(tokens)
        finish = sent.call_args.args[3]
        assert finish.field_meta["switchboard"]["promptMessageId"] == prompt_id
        assert finish.field_meta["switchboard"]["toolResultObserved"] is False

    def test_late_old_start_is_not_closed_as_the_new_turn(self, mock_conn, event_loop_fixture):
        from acp_adapter import events
        old_id, new_id = str(uuid.uuid4()), str(uuid.uuid4())
        ids, meta = {}, {}
        state = {"switchboard_prompt_message_id": new_id}
        progress = make_tool_progress_cb(mock_conn, "session-1", event_loop_fixture, ids, meta, turn_state=state)
        step = make_step_cb(mock_conn, "session-1", event_loop_fixture, ids, meta, turn_state=state)
        with patch("acp_adapter.events._send_update", return_value=True) as sent:
            tokens = events._bind_turn_updates([], old_id)
            try:
                progress("tool.started", "terminal", None, {"command": "old"}, tool_call_id="old")
            finally:
                events._reset_turn_updates(tokens)
            tokens = events._bind_turn_updates([], new_id)
            try:
                step(1, [{"name": "terminal", "result": "new turn result"}])
                assert sent.call_count == 1, "the new turn must not consume the old start"
                progress("tool.completed", "terminal", None, None, result="new turn result")
                assert sent.call_count == 1, "a fast completion must not consume the old start"
                flush_open_tool_calls(mock_conn, "session-1", event_loop_fixture, ids, meta, state)
            finally:
                events._reset_turn_updates(tokens)
        finish = sent.call_args.args[3]
        assert finish.field_meta["switchboard"]["promptMessageId"] == old_id
        assert finish.field_meta["switchboard"]["toolResultObserved"] is False

    def test_stamped_prompt_preserves_native_child_completion(self, mock_conn, event_loop_fixture):
        from acp_adapter import events
        progress = make_tool_progress_cb(mock_conn, "session-1", event_loop_fixture, {}, {})
        tokens = events._bind_turn_updates([], str(uuid.uuid4()))
        try:
            with patch("acp_adapter.events._send_update", return_value=True) as sent:
                progress("subagent.start", None, "goal", None, subagent_id="child")
                progress("subagent.complete", None, "done", None, subagent_id="child", status="completed")
        finally:
            events._reset_turn_updates(tokens)
        assert sent.call_count == 2
        assert sent.call_args_list[0].args[3].tool_call_id == sent.call_args_list[1].args[3].tool_call_id
        assert sent.call_args_list[1].args[3].status == "completed"

    def test_same_name_fast_completion_selects_its_own_prompt(self, mock_conn, event_loop_fixture):
        from acp_adapter import events
        old_id, new_id = str(uuid.uuid4()), str(uuid.uuid4())
        ids, meta = {}, {}
        progress = make_tool_progress_cb(mock_conn, "session-1", event_loop_fixture, ids, meta)
        with patch("acp_adapter.events._send_update", return_value=True) as sent:
            tokens = events._bind_turn_updates([], old_id)
            try:
                progress("tool.started", "terminal", None, {}, tool_call_id="old")
            finally:
                events._reset_turn_updates(tokens)
            tokens = events._bind_turn_updates([], new_id)
            try:
                progress("tool.started", "terminal", None, {}, tool_call_id="new")
                progress("tool.completed", "terminal", None, None, result="new result")
                assert sent.call_args.args[3].tool_call_id == "new"
                flush_open_tool_calls(mock_conn, "session-1", event_loop_fixture, ids, meta)
            finally:
                events._reset_turn_updates(tokens)
        assert sent.call_args.args[3].tool_call_id == "old"
        assert sent.call_args.args[3].field_meta["switchboard"]["promptMessageId"] == old_id

    def test_old_completion_does_not_disable_new_step_fallback(self, mock_conn, event_loop_fixture):
        from acp_adapter import events
        old_id, new_id = str(uuid.uuid4()), str(uuid.uuid4())
        ids, meta, state = {}, {}, {"switchboard_prompt_message_id": new_id}
        progress = make_tool_progress_cb(mock_conn, "session-1", event_loop_fixture, ids, meta, turn_state=state)
        step = make_step_cb(mock_conn, "session-1", event_loop_fixture, ids, meta, turn_state=state)
        with patch("acp_adapter.events._send_update", return_value=True) as sent:
            tokens = events._bind_turn_updates([], old_id)
            try:
                progress("tool.started", "terminal", None, {}, tool_call_id="old")
                progress("tool.completed", "terminal", None, None, tool_call_id="old", result="old")
            finally:
                events._reset_turn_updates(tokens)
            tokens = events._bind_turn_updates([], new_id)
            try:
                progress("tool.started", "terminal", None, {}, tool_call_id="new")
                step(1, [{"name":"terminal", "result":"new"}])
            finally:
                events._reset_turn_updates(tokens)
        assert sent.call_count == 4
        assert sent.call_args.args[3].tool_call_id == "new"
        assert sent.call_args.args[3].field_meta["switchboard"]["toolResultObserved"] is True

    def test_real_sequential_executor_preserves_old_worker_identity(self, mock_conn, event_loop_fixture, monkeypatch):
        """The actual daemon executor propagates the old turn through a late worker."""
        from acp_adapter import events
        from agent import tool_executor
        from agent.tool_executor import _ManagedToolResult

        class Agent:
            _interrupt_requested = False
            def __init__(self):
                self._tool_worker_threads = set()
                self._tool_worker_threads_lock = threading.Lock()
                self.tool_progress_callback = None
            def _touch_activity(self, _message):
                pass

        agent = Agent()
        started, release = threading.Event(), threading.Event()
        old_id, new_id = str(uuid.uuid4()), str(uuid.uuid4())
        def middleware(current, **_kwargs):
            started.set()
            assert release.wait(5)
            current.tool_progress_callback("tool.started", "terminal", None, {"command":"x"}, tool_call_id="late")
            return _ManagedToolResult(result="done", args={}, middleware_trace=[], blocked=False, dispatched=True)
        monkeypatch.setattr(tool_executor, "_run_agent_tool_execution_middleware", middleware)
        monkeypatch.setattr(tool_executor, "_resolve_sequential_tool_timeout", lambda: 10)
        monkeypatch.setattr("tools.thread_context._callback_api", lambda: ())
        def run_old():
            tokens = events._bind_turn_updates([], old_id)
            try:
                tool_executor._run_sequential_tool_execution_middleware(agent, function_name="web_search",
                    function_args={}, effective_task_id="test", tool_call_id="old", execute=lambda _args: "unused")
            finally:
                events._reset_turn_updates(tokens)
        with patch("acp_adapter.events._send_update", return_value=True) as sent:
            worker = threading.Thread(target=run_old)
            worker.start()
            assert started.wait(5)
            agent.tool_progress_callback = make_tool_progress_cb(mock_conn, "session-1", event_loop_fixture, {}, {},
                turn_state={"switchboard_prompt_message_id":new_id})
            release.set()
            worker.join(timeout=5)
        assert not worker.is_alive()
        assert sent.call_args.args[3].field_meta["switchboard"]["promptMessageId"] == old_id

    def test_acp_router_carries_message_id_into_tool_updates(self, tmp_path):
        """Exercise the SDK router, prompt handler and real executor thread."""
        from acp.agent.router import build_agent_router
        from acp_adapter.server import HermesACPAgent
        from acp_adapter.session import SessionManager

        def factory():
            mock = MagicMock(name="MockAIAgent")
            mock._required_delegation_launching = False
            mock._has_unconsumed_required_delegations.return_value = False
            return mock

        async def run():
            server = HermesACPAgent(session_manager=SessionManager(agent_factory=factory))
            created = await server.new_session(cwd=str(tmp_path))
            state = server.session_manager.get_session(created.session_id)
            conn = MagicMock(spec=acp.Client)
            conn.session_update = AsyncMock()
            server._conn = conn
            def conversation(*_args, **_kwargs):
                state.agent.tool_progress_callback("tool.started", "terminal", None, {"command":"x"}, tool_call_id="call")
                state.agent.tool_progress_callback("tool.completed", "terminal", None, None, tool_call_id="call", result="done")
                return {"final_response":"ok", "messages":[]}
            state.agent.run_conversation = conversation
            prompt_id = str(uuid.uuid4())
            await build_agent_router(server)("session/prompt", {"sessionId":created.session_id,
                "messageId":prompt_id,"prompt":[{"type":"text","text":"synthetic"}]}, False)
            updates = [call.kwargs.get("update") or call.args[1] for call in conn.session_update.await_args_list]
            tools = [u for u in updates if getattr(u,"session_update",None) in {"tool_call","tool_call_update"}]
            assert len(tools)==2
            assert all(u.field_meta["switchboard"]["promptMessageId"]==prompt_id for u in tools)
            assert tools[1].field_meta["switchboard"]["toolResultObserved"] is True
        asyncio.run(run())



    def test_duplicate_same_name_tool_calls_use_fifo_ids(self, mock_conn, event_loop_fixture):
        """Multiple same-name tool calls should be tracked independently in order."""
        tool_call_ids = {}
        tool_call_meta = {}
        loop = event_loop_fixture

        progress_cb = make_tool_progress_cb(mock_conn, "session-1", loop, tool_call_ids, tool_call_meta)
        step_cb = make_step_cb(mock_conn, "session-1", loop, tool_call_ids, tool_call_meta)

        with patch("acp_adapter.events.asyncio.run_coroutine_threadsafe") as mock_rcts:
            future = MagicMock(spec=Future)
            future.result.return_value = None
            mock_rcts.return_value = future

            progress_cb("tool.started", "terminal", "$ ls", {"command": "ls"})
            progress_cb("tool.started", "terminal", "$ pwd", {"command": "pwd"})
            assert len(tool_call_ids["terminal"]) == 2

            step_cb(1, [{"name": "terminal", "result": "ok-1"}])
            assert len(tool_call_ids["terminal"]) == 1

            step_cb(2, [{"name": "terminal", "result": "ok-2"}])
            assert "terminal" not in tool_call_ids

    def test_completion_events_pair_same_name_calls_by_id_exactly_once(
        self, mock_conn, event_loop_fixture
    ):
        tool_call_ids = {}
        tool_call_meta = {}
        progress_cb = make_tool_progress_cb(
            mock_conn, "session-1", event_loop_fixture, tool_call_ids, tool_call_meta
        )
        step_cb = make_step_cb(
            mock_conn, "session-1", event_loop_fixture, tool_call_ids, tool_call_meta
        )

        with patch("acp_adapter.events._send_update") as send_update:
            progress_cb(
                "tool.started", "terminal", "$ first", {"command": "first"},
                tool_call_id="call-first",
            )
            progress_cb(
                "tool.started", "terminal", "$ second", {"command": "second"},
                tool_call_id="call-second",
            )
            progress_cb(
                "tool.completed", "terminal", None, None,
                tool_call_id="call-second", result='{"output":"second"}',
            )
            progress_cb(
                "tool.completed", "terminal", None, None,
                tool_call_id="call-first", result='{"output":"first"}',
            )

            # The next-step replay and end-turn safety flush must not duplicate
            # terminal updates already projected by tool.completed.
            step_cb(1, [
                {"name": "terminal", "result": '{"output":"first"}'},
                {"name": "terminal", "result": '{"output":"second"}'},
            ])
            assert flush_open_tool_calls(
                mock_conn, "session-1", event_loop_fixture, tool_call_ids, tool_call_meta
            ) == 0

        updates = [call.args[3] for call in send_update.call_args_list]
        assert [update.session_update for update in updates] == [
            "tool_call", "tool_call", "tool_call_update", "tool_call_update",
        ]
        assert [update.tool_call_id for update in updates] == [
            "call-first", "call-second", "call-second", "call-first",
        ]
        assert [update.status for update in updates[2:]] == ["completed", "completed"]

    def test_completion_render_failure_stays_tracked_for_end_turn_flush(
        self, mock_conn, event_loop_fixture
    ):
        tool_call_ids = {}
        tool_call_meta = {}
        progress_cb = make_tool_progress_cb(
            mock_conn, "session-1", event_loop_fixture, tool_call_ids, tool_call_meta
        )

        with patch("acp_adapter.events._send_update") as send_update:
            progress_cb(
                "tool.started", "terminal", "$ pwd", {"command": "pwd"},
                tool_call_id="call-render-failure",
            )
            with patch(
                "acp_adapter.events.build_tool_complete",
                side_effect=ValueError("bad completion payload"),
            ):
                progress_cb(
                    "tool.completed", "terminal", None, None,
                    tool_call_id="call-render-failure", result="bad result",
                )

            assert list(tool_call_ids["terminal"]) == ["call-render-failure"]
            assert "call-render-failure" in tool_call_meta
            assert flush_open_tool_calls(
                mock_conn, "session-1", event_loop_fixture, tool_call_ids, tool_call_meta
            ) == 1

        updates = [call.args[3] for call in send_update.call_args_list]
        assert [update.session_update for update in updates] == [
            "tool_call", "tool_call_update",
        ]
        assert updates[-1].tool_call_id == "call-render-failure"
        # Switchboard preserves the observed snapshot and terminalizes the card.
        assert updates[-1].status == "completed"

    def test_completion_schedule_failure_stays_tracked_for_end_turn_flush(
        self, mock_conn, event_loop_fixture
    ):
        tool_call_ids = {}
        tool_call_meta = {}
        progress_cb = make_tool_progress_cb(
            mock_conn, "session-1", event_loop_fixture, tool_call_ids, tool_call_meta
        )

        with patch("acp_adapter.events._send_update"):
            progress_cb(
                "tool.started", "terminal", "$ pwd", {"command": "pwd"},
                tool_call_id="call-schedule-failure",
            )
        with patch("acp_adapter.events._send_update", return_value=False):
            progress_cb(
                "tool.completed", "terminal", None, None,
                tool_call_id="call-schedule-failure", result="done",
            )

        assert list(tool_call_ids["terminal"]) == ["call-schedule-failure"]
        assert "call-schedule-failure" in tool_call_meta


# ---------------------------------------------------------------------------
# Thinking callback
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Step callback
# ---------------------------------------------------------------------------


class TestStepCallback:

    @pytest.mark.parametrize("raw, observed", [(None, False), ("", True), (0, True), (False, True)])
    def test_step_evidence_matches_actual_previous_tool_round(self, mock_conn, event_loop_fixture, raw, observed):
        from agent.turn_iteration_prep import _previous_tool_round
        messages = [{"role":"assistant", "tool_calls":[{"id":"call", "function":{"name":"terminal"}}]}]
        if raw is not None:
            messages.append({"role":"tool", "tool_call_id":"call", "content":raw})
        ids, meta = {}, {}
        progress = make_tool_progress_cb(mock_conn, "session-1", event_loop_fixture, ids, meta)
        step = make_step_cb(mock_conn, "session-1", event_loop_fixture, ids, meta)
        with patch("acp_adapter.events._send_update", return_value=True) as sent:
            progress("tool.started", "terminal", None, {}, tool_call_id="call")
            step(1, _previous_tool_round(messages))
        assert sent.call_args.args[3].field_meta["switchboard"]["toolResultObserved"] is observed


    @pytest.mark.parametrize("raw, expected", [("", ""), (0, "0"), (False, "False")])
    def test_falsey_result_reaches_client_unchanged(self, mock_conn, event_loop_fixture, raw, expected):
        """A present-but-falsey ``result`` is the tool's real output, not a missing key (#10845)."""
        from collections import deque

        cb = make_step_cb(mock_conn, "session-1", event_loop_fixture, {"terminal": deque(["tc-f"])}, {"tc-f": {}})
        with patch("acp_adapter.events.asyncio.run_coroutine_threadsafe") as mock_rcts, \
             patch("acp_adapter.events.build_tool_complete") as mock_btc:
            mock_rcts.return_value = MagicMock(spec=Future)
            cb(1, [{"name": "terminal", "result": raw}])
        mock_btc.assert_called_once_with("tc-f", "terminal", result=expected, function_args=None, snapshot=None)


    def test_native_vision_list_result_emits_completion_location(self, mock_conn, event_loop_fixture, tmp_path):
        from collections import deque
        from agent.turn_iteration_prep import _previous_tool_round

        image_path = tmp_path / "native.png"
        tool_call_ids = {"vision_analyze": deque(["tc-native-vision"])}
        tool_call_meta = {"tc-native-vision": {"args": {"image_url": str(image_path)}}}
        cb = make_step_cb(mock_conn, "session-1", event_loop_fixture, tool_call_ids, tool_call_meta)
        native_content = [
            {"type": "text", "text": "Image loaded into your context."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]

        messages = [
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call-native-vision",
                    "function": {
                        "name": "vision_analyze",
                        "arguments": json.dumps({"image_url": str(image_path), "question": "describe"}),
                    },
                }],
            },
            {"role": "tool", "tool_call_id": "call-native-vision", "content": native_content},
        ]

        prev_tools = _previous_tool_round(messages)
        assert isinstance(prev_tools[0]["arguments"], str)

        with patch("acp_adapter.events._send_update") as send_update:
            cb(1, prev_tools)

        update = send_update.call_args.args[3]
        assert update.locations[0].path == str(image_path)



    def test_tool_progress_captures_snapshot_metadata(self, mock_conn, event_loop_fixture):
        tool_call_ids = {}
        tool_call_meta = {}
        loop = event_loop_fixture

        with patch("acp_adapter.events.make_tool_call_id", return_value="tc-meta"), \
             patch("acp_adapter.events._send_update") as mock_send, \
             patch("agent.display.capture_local_edit_snapshot", return_value="snapshot"):
            cb = make_tool_progress_cb(mock_conn, "session-1", loop, tool_call_ids, tool_call_meta)
            cb("tool.started", "write_file", None, {"path": "diff-test.txt", "content": "hello"})

        assert list(tool_call_ids["write_file"]) == ["tc-meta"]
        assert tool_call_meta["tc-meta"] == {
            "args": {"path": "diff-test.txt", "content": "hello"},
            "snapshot": "snapshot",
        }
        mock_send.assert_called_once()

    def test_todo_completion_emits_native_plan_update_after_tool_completion(self, mock_conn, event_loop_fixture):
        from collections import deque

        tool_call_ids = {"todo": deque(["tc-todo"])}
        loop = event_loop_fixture
        cb = make_step_cb(mock_conn, "session-1", loop, tool_call_ids, {"tc-todo": {}})
        todo_result = (
            '{"todos":['
            '{"id":"inspect","content":"Inspect ACP","status":"completed"},'
            '{"id":"patch","content":"Patch renderer","status":"in_progress"},'
            '{"id":"old","content":"Drop stale task","status":"cancelled"}'
            '],"summary":{"total":3}}'
        )

        with patch("acp_adapter.events._send_update") as mock_send:
            cb(1, [{"name": "todo", "result": todo_result}])

        updates = [call.args[3] for call in mock_send.call_args_list]
        assert [getattr(update, "session_update", None) for update in updates] == [
            "tool_call_update",
            "plan",
        ]
        plan = updates[1]
        assert isinstance(plan, AgentPlanUpdate)
        assert [entry.content for entry in plan.entries] == [
            "Inspect ACP",
            "Patch renderer",
            "[cancelled] Drop stale task",
        ]
        assert [entry.status for entry in plan.entries] == ["completed", "in_progress", "completed"]
        assert [entry.priority for entry in plan.entries] == ["medium", "medium", "medium"]




# ---------------------------------------------------------------------------
# Message callback
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Scheduler-failure regression
# ---------------------------------------------------------------------------

class TestSendUpdate:
    def test_scheduler_failure_closes_update_coroutine(self, event_loop_fixture):
        """If run_coroutine_threadsafe raises, _send_update must close the coro."""
        created = {"coro": None}

        async def _session_update(session_id, update):
            return None

        conn = MagicMock()

        def _capture_update(session_id, update):
            created["coro"] = _session_update(session_id, update)
            return created["coro"]

        conn.session_update = _capture_update

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with patch(
                "agent.async_utils.asyncio.run_coroutine_threadsafe",
                side_effect=RuntimeError("scheduler down"),
            ):
                _send_update(conn, "session-1", event_loop_fixture, {"type": "noop"})
            gc.collect()

        assert created["coro"] is not None
        assert created["coro"].cr_frame is None
        # Only count warnings about THIS test's coroutine; other tests
        #  may emit unrelated
        # "coroutine was never awaited" warnings that bleed through.
        runtime_warnings = [
            w for w in caught
            if issubclass(w.category, RuntimeWarning)
            and "was never awaited" in str(w.message)
            and "_session_update" in str(w.message)
        ]
        assert runtime_warnings == []


class TestAssistantMessageIds:
    """Streamed chunks carry a per-message ACP messageId; the None flush sentinel starts a new one."""

    def test_deltas_share_one_uuid_until_flush(self, mock_conn, event_loop_fixture):
        from acp_adapter.events import AssistantMessageIdAllocator

        ids = AssistantMessageIdAllocator()
        cb = make_message_cb(mock_conn, "s", event_loop_fixture, ids)
        sent = []
        with patch("acp_adapter.events._send_update",
                   side_effect=lambda c, s, l, u: sent.append(u)):
            cb("Hello ")
            cb("")  # empty delta is ignored, not a flush
            cb("world")
            cb(None)  # flush sentinel — closes the message
            cb("next turn")
        assert sent[0].message_id == sent[1].message_id
        assert sent[2].message_id != sent[0].message_id
        # ACP requires UUID-format message ids.
        assert uuid.UUID(sent[0].message_id) and uuid.UUID(sent[2].message_id)

    def test_thought_chunks_carry_id(self, mock_conn, event_loop_fixture):
        from acp_adapter.events import AssistantMessageIdAllocator

        ids = AssistantMessageIdAllocator()
        think = make_thinking_cb(mock_conn, "s", event_loop_fixture, ids)
        msg = make_message_cb(mock_conn, "s", event_loop_fixture, ids)
        sent = []
        with patch("acp_adapter.events._send_update",
                   side_effect=lambda c, s, l, u: sent.append(u)):
            think("pondering")
            msg("answer")
        # Reasoning and answer of the same reply share one message id.
        assert sent[0].message_id == sent[1].message_id

    def test_no_allocator_keeps_legacy_shape(self, mock_conn, event_loop_fixture):
        cb = make_message_cb(mock_conn, "s", event_loop_fixture)
        sent = []
        with patch("acp_adapter.events._send_update",
                   side_effect=lambda c, s, l, u: sent.append(u)):
            cb("text")
        assert sent[0].message_id is None


class TestToolCallsAlwaysReachATerminalStatus:
    """A tool call left ``in_progress`` makes a finished turn look like it ran nothing.

    Two invariants: every call is closed exactly once from its own ``tool.completed``
    (the ``prev_tools`` step closer stands down once completions arrive), and whatever
    is still open at turn end is completed with BOTH per-turn dicts drained together."""

    def _patch(self):
        return patch("acp_adapter.events.asyncio.run_coroutine_threadsafe")

    def test_tool_completed_closes_the_call_once_and_the_step_closer_stands_down(self, mock_conn, event_loop_fixture):
        from collections import deque

        ids, meta, turn_state = {"read": deque(["tc-1", "tc-2"])}, {"tc-1": {"args": {"path": "a"}}}, {}
        progress = make_tool_progress_cb(mock_conn, "s", event_loop_fixture, ids, meta, turn_state=turn_state)
        step = make_step_cb(mock_conn, "s", event_loop_fixture, ids, meta, turn_state)
        with self._patch() as rcts, patch("acp_adapter.events.build_tool_complete") as btc:
            rcts.return_value = MagicMock(spec=Future)
            progress("tool.completed", "read", None, None, result="file body")
            step(2, [{"name": "read", "result": "file body", "arguments": '{"path": "a"}'}])
        btc.assert_called_once_with(
            "tc-1", "read", result="file body", function_args={"path": "a"}, snapshot=None, is_error=False,
        )
        assert list(ids["read"]) == ["tc-2"] and "tc-1" not in meta

    def test_step_fallback_coerces_wire_arguments_and_turn_end_flush_closes_what_is_still_open(
        self, mock_conn, event_loop_fixture,
    ):
        """No completion projected: the step closer must survive the JSON-string ``arguments``
        the wire carries (a real ``write_file`` close raised on ``.get`` and was swallowed);
        an unresolved edit is then terminalized at turn end, draining ``tool_call_ids`` AND ``tool_call_meta``."""
        from collections import deque

        from acp_adapter.events import flush_open_tool_calls

        ids = {"write_file": deque(["tc-1"]), "edit": deque(["tc-denied"])}
        meta = {"tc-1": {"args": {"path": "a"}, "snapshot": None}, "tc-denied": {"args": {}}}
        step = make_step_cb(mock_conn, "s", event_loop_fixture, ids, meta, {})
        with self._patch() as rcts:
            rcts.return_value = MagicMock(spec=Future)
            step(2, [{"name": "write_file", "result": "ok", "arguments": '{"path": "a", "content": "x"}'}])
            assert [c.args[1].status for c in mock_conn.session_update.call_args_list] == ["completed"]
            assert flush_open_tool_calls(mock_conn, "s", event_loop_fixture, ids, meta) == 1
            assert flush_open_tool_calls(mock_conn, "s", event_loop_fixture, ids, meta) == 0
        statuses = [c.args[1].status for c in mock_conn.session_update.call_args_list]
        assert statuses == ["completed", "completed"]
        assert ids == {} and meta == {}

    def test_tool_completed_is_error_flag_closes_the_call_as_failed(self, mock_conn, event_loop_fixture):
        """``tool.completed`` carries the executor's ``is_error``; a cancelled tool's plain-text
        result trips no heuristic, so dropping the flag showed an interrupted call green."""
        from collections import deque

        ids = {"terminal": deque(["tc-1"])}
        progress = make_tool_progress_cb(mock_conn, "s", event_loop_fixture, ids, {"tc-1": {}})
        with self._patch() as rcts:
            rcts.return_value = MagicMock(spec=Future)
            progress("tool.completed", "terminal", None, None, is_error=True,
                     result="[Tool execution cancelled — terminal was skipped. User sent a new message]")
        assert [c.args[1].status for c in mock_conn.session_update.call_args_list] == ["failed"]
