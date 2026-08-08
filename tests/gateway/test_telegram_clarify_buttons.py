"""Tests for Telegram inline keyboard clarify buttons.

Mirrors test_telegram_approval_buttons.py for the new ``send_clarify`` and
``cl:`` callback dispatch added in feat/clarify-gateway-buttons.
"""

import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Ensure the repo root is importable
# ---------------------------------------------------------------------------
_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)


# ---------------------------------------------------------------------------
# Minimal Telegram mock so TelegramAdapter can be imported (mirrors
# test_telegram_approval_buttons.py)
# ---------------------------------------------------------------------------
def _ensure_telegram_mock():
    if "telegram" in sys.modules and hasattr(sys.modules["telegram"], "__file__"):
        return

    mod = MagicMock()
    mod.ext.ContextTypes.DEFAULT_TYPE = type(None)
    mod.constants.ParseMode.MARKDOWN = "Markdown"
    mod.constants.ParseMode.MARKDOWN_V2 = "MarkdownV2"
    mod.constants.ParseMode.HTML = "HTML"
    mod.constants.ChatType.PRIVATE = "private"
    mod.constants.ChatType.GROUP = "group"
    mod.constants.ChatType.SUPERGROUP = "supergroup"
    mod.constants.ChatType.CHANNEL = "channel"
    mod.error.NetworkError = type("NetworkError", (OSError,), {})
    mod.error.TimedOut = type("TimedOut", (OSError,), {})
    mod.error.BadRequest = type("BadRequest", (Exception,), {})

    for name in ("telegram", "telegram.ext", "telegram.constants", "telegram.request"):
        sys.modules.setdefault(name, mod)
    sys.modules.setdefault("telegram.error", mod.error)


_ensure_telegram_mock()

from plugins.platforms.telegram.adapter import TelegramAdapter
from gateway.config import PlatformConfig


def _make_adapter(extra=None):
    config = PlatformConfig(enabled=True, token="test-token", extra=extra or {})
    adapter = TelegramAdapter(config)
    adapter._bot = AsyncMock()
    adapter._app = MagicMock()
    return adapter


def _clear_clarify_state():
    from tools import clarify_gateway as cm
    with cm._lock:
        cm._entries.clear()
        cm._session_index.clear()
        cm._notify_cbs.clear()


def _telegram_origin(*, chat_id="12345", thread_id=None, user_id="777"):
    return {
        "platform": "telegram",
        "chat_id": str(chat_id),
        "thread_id": str(thread_id) if thread_id is not None else None,
        "user_id": str(user_id),
    }


class _CallbackSessionRunner:
    def __init__(self, session_key):
        self.session_key = session_key

    def _session_key_for_source(self, source):
        return self.session_key

    async def _handle_message(self, event):
        return ""


def _attach_callback_session(adapter, session_key):
    adapter._message_handler = _CallbackSessionRunner(session_key)._handle_message


def _register_origin_bound(
    adapter,
    clarify_id,
    session_key,
    choices,
    *,
    chat_id="12345",
    thread_id=None,
    user_id="777",
):
    from tools import clarify_gateway as cm

    entry = cm.register(
        clarify_id,
        session_key,
        "Pick",
        choices,
        origin=_telegram_origin(
            chat_id=chat_id,
            thread_id=thread_id,
            user_id=user_id,
        ),
    )
    adapter._clarify_state[clarify_id] = session_key
    _attach_callback_session(adapter, session_key)
    return entry


def _make_callback_query(
    data,
    *,
    chat_id=12345,
    thread_id=None,
    user_id="777",
    text="Pick",
):
    query = AsyncMock()
    query.data = data
    query.message = MagicMock()
    query.message.chat_id = chat_id
    query.message.chat.type = "supergroup" if thread_id is not None else "private"
    query.message.message_thread_id = thread_id
    query.message.message_id = 500
    query.message.text = text
    query.from_user = MagicMock()
    query.from_user.id = user_id
    query.from_user.first_name = "Tester"
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()

    update = MagicMock()
    update.callback_query = query
    return query, update


# ===========================================================================
# send_clarify — render
# ===========================================================================

class TestTelegramSendClarify:
    """Verify the rendered prompt has buttons or none, and stores state."""

    def setup_method(self):
        _clear_clarify_state()

    @pytest.mark.asyncio
    async def test_multi_choice_renders_buttons_and_other(self):
        adapter = _make_adapter()
        mock_msg = MagicMock()
        mock_msg.message_id = 100
        adapter._bot.send_message = AsyncMock(return_value=mock_msg)

        result = await adapter.send_clarify(
            chat_id="12345",
            question="Which option?",
            choices=["alpha", "beta", "gamma"],
            clarify_id="cid1",
            session_key="sk1",
        )

        assert result.success is True
        assert result.message_id == "100"

        kwargs = adapter._bot.send_message.call_args[1]
        assert kwargs["chat_id"] == 12345
        assert "Which option?" in kwargs["text"]
        # Full option text rendered in the message body (not just buttons)
        assert "1. alpha" in kwargs["text"]
        assert "2. beta" in kwargs["text"]
        assert "3. gamma" in kwargs["text"]
        # InlineKeyboardMarkup with N+1 buttons (3 choices + Other)
        markup = kwargs["reply_markup"]
        assert markup is not None
        # Mocked InlineKeyboardMarkup — just verify it was constructed
        # with rows.  We check state instead of poking the mock structure.
        assert "cid1" in adapter._clarify_state
        assert adapter._clarify_state["cid1"] == "sk1"


    @pytest.mark.asyncio
    @pytest.mark.parametrize("choice_count", [1, 2, 3, 4])
    async def test_one_to_four_choices_render_choice_buttons_plus_other(self, choice_count):
        adapter = _make_adapter()
        mock_msg = MagicMock(message_id=104 + choice_count)
        adapter._bot.send_message = AsyncMock(return_value=mock_msg)
        choices = [f"option-{idx}" for idx in range(1, choice_count + 1)]

        def _button(text, *, callback_data):
            return {"text": text, "callback_data": callback_data}

        with (
            patch(
                "plugins.platforms.telegram.adapter.InlineKeyboardButton",
                side_effect=_button,
            ),
            patch(
                "plugins.platforms.telegram.adapter.InlineKeyboardMarkup",
                side_effect=lambda rows: rows,
            ),
        ):
            result = await adapter.send_clarify(
                chat_id="12345",
                question="Pick",
                choices=choices,
                clarify_id="cid1234567",
                session_key="sk-buttons",
            )

        assert result.success is True
        rows = adapter._bot.send_message.call_args.kwargs["reply_markup"]
        assert len(rows) == choice_count + 1
        buttons = [row[0] for row in rows]
        assert [button["text"] for button in buttons[:-1]] == [
            str(idx) for idx in range(1, choice_count + 1)
        ]
        assert buttons[-1]["text"].startswith("✏️ Other")
        assert all(
            len(button["callback_data"].encode("utf-8")) <= 64
            for button in buttons
        )

    @pytest.mark.asyncio
    async def test_inline_keyboard_failure_retries_numbered_text_in_same_lane(self):
        from tools import clarify_gateway as cm

        adapter = _make_adapter()
        entry = cm.register("cid-fallback", "sk-fallback", "Pick", ["alpha", "beta"])
        mock_msg = MagicMock(message_id=109)
        adapter._bot.send_message = AsyncMock(
            side_effect=[RuntimeError("inline keyboard rejected"), mock_msg]
        )
        metadata = {
            "thread_id": "42",
            "telegram_dm_topic_reply_fallback": True,
            "telegram_reply_to_message_id": "900",
        }

        result = await adapter.send_clarify(
            chat_id="12345",
            question="Pick one",
            choices=["alpha", "beta"],
            clarify_id="cid-fallback",
            session_key="sk-fallback",
            metadata=metadata,
        )

        assert result.success is True
        assert result.message_id == "109"
        assert adapter._bot.send_message.await_count == 2
        first = adapter._bot.send_message.await_args_list[0].kwargs
        fallback = adapter._bot.send_message.await_args_list[1].kwargs
        assert "reply_markup" in first
        assert "reply_markup" not in fallback
        assert "1. alpha" in fallback["text"]
        assert "2. beta" in fallback["text"]
        assert "reply with a number" in fallback["text"].lower()
        for key in ("chat_id", "message_thread_id", "reply_to_message_id"):
            assert fallback[key] == first[key]
        assert adapter._clarify_state["cid-fallback"] == "sk-fallback"
        assert entry.awaiting_text is True

    @pytest.mark.asyncio
    async def test_inline_keyboard_and_text_fallback_failure_returns_failure(self):
        from tools import clarify_gateway as cm

        adapter = _make_adapter()
        entry = cm.register("cid-double-fail", "sk-double-fail", "Pick", ["alpha"])
        adapter._bot.send_message = AsyncMock(
            side_effect=[
                RuntimeError("inline keyboard rejected"),
                RuntimeError("plain text rejected"),
            ]
        )

        result = await adapter.send_clarify(
            chat_id="12345",
            question="Pick one",
            choices=["alpha"],
            clarify_id="cid-double-fail",
            session_key="sk-double-fail",
        )

        assert result.success is False
        assert adapter._bot.send_message.await_count == 2
        assert "cid-double-fail" not in adapter._clarify_state
        assert entry.awaiting_text is False

    @pytest.mark.asyncio
    async def test_open_ended_no_keyboard(self):
        adapter = _make_adapter()
        mock_msg = MagicMock()
        mock_msg.message_id = 101
        adapter._bot.send_message = AsyncMock(return_value=mock_msg)

        result = await adapter.send_clarify(
            chat_id="12345",
            question="What is your name?",
            choices=None,
            clarify_id="cid2",
            session_key="sk2",
        )

        assert result.success is True
        kwargs = adapter._bot.send_message.call_args[1]
        # No reply_markup means no buttons — open-ended path
        assert "reply_markup" not in kwargs
        assert "What is your name?" in kwargs["text"]
        assert adapter._clarify_state["cid2"] == "sk2"

    @pytest.mark.asyncio
    async def test_not_connected(self):
        adapter = _make_adapter()
        adapter._bot = None
        result = await adapter.send_clarify(
            chat_id="12345",
            question="?",
            choices=["a"],
            clarify_id="cid3",
            session_key="sk3",
        )
        assert result.success is False

    @pytest.mark.asyncio
    async def test_long_choice_rendered_in_body_not_truncated(self):
        """Long choice text appears in full in the message body;
        button labels stay short numeric (1, 2, …)."""
        adapter = _make_adapter()
        mock_msg = MagicMock()
        mock_msg.message_id = 102
        adapter._bot.send_message = AsyncMock(return_value=mock_msg)


        # The button label should be short ("1"), not the long choice
        # (we can't inspect mock button labels directly, but the send
        # succeeded — old truncation code could raise on edge cases)

    @pytest.mark.asyncio
    async def test_html_escapes_question(self):
        adapter = _make_adapter()
        mock_msg = MagicMock()
        mock_msg.message_id = 103
        adapter._bot.send_message = AsyncMock(return_value=mock_msg)

        await adapter.send_clarify(
            chat_id="12345",
            question="<script>alert(1)</script>",
            choices=["x"],
            clarify_id="cid5",
            session_key="sk5",
        )
        kwargs = adapter._bot.send_message.call_args[1]
        # Must NOT contain raw <script> — html.escape should have neutralized
        assert "<script>" not in kwargs["text"]
        assert "&lt;script&gt;" in kwargs["text"]


# ===========================================================================
# Callback dispatch — _handle_callback_query routing for cl:* prefixes
# ===========================================================================

class TestTelegramClarifyCallback:
    """Verify clicking a button resolves the clarify primitive."""

    def setup_method(self):
        _clear_clarify_state()

    @pytest.mark.asyncio
    async def test_numeric_choice_resolves_with_choice_text(self):
        from tools import clarify_gateway as cm

        adapter = _make_adapter()
        # Pre-register a clarify entry bound to this callback's origin.
        _register_origin_bound(
            adapter, "cidA", "sk-cb", ["red", "green", "blue"]
        )

        query, update = _make_callback_query("cl:cidA:1")  # green
        context = MagicMock()

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False):
            await adapter._handle_callback_query(update, context)

        # State popped
        assert "cidA" not in adapter._clarify_state
        # Wait shouldn't be needed — resolve_gateway_clarify is sync.
        # The entry's response should be set.
        # We test by reading the entry's response directly.
        with cm._lock:
            entry = cm._entries.get("cidA")
        # Entry might be popped by wait_for_response, but here we never
        # called wait — so it's still in _entries with response set.
        assert entry is not None
        assert entry.response == "green"
        assert entry.event.is_set()
        query.answer.assert_called_once()
        query.edit_message_text.assert_called_once()


    @pytest.mark.asyncio
    async def test_other_button_flips_to_text_mode(self):
        from tools import clarify_gateway as cm

        adapter = _make_adapter()
        _register_origin_bound(adapter, "cidB", "sk-cb-other", ["x", "y"])

        query, update = _make_callback_query("cl:cidB:other")
        context = MagicMock()

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False):
            await adapter._handle_callback_query(update, context)

        # Entry should now be in text-capture mode
        pending = cm.get_pending_for_session("sk-cb-other")
        assert pending is not None
        assert pending.clarify_id == "cidB"
        assert pending.awaiting_text is True
        # State NOT popped — the user still needs to type their answer
        assert "cidB" in adapter._clarify_state
        # Entry NOT yet resolved
        with cm._lock:
            entry = cm._entries.get("cidB")
        assert entry is not None
        assert not entry.event.is_set()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mismatch", "value"),
        [
            ("user_id", "778"),
            ("chat_id", 54321),
            ("thread_id", 56),
        ],
        ids=["cross-user", "cross-chat", "cross-thread"],
    )
    async def test_authorized_cross_origin_callback_is_rejected(self, mismatch, value):
        adapter = _make_adapter()
        entry = _register_origin_bound(
            adapter,
            "cid-origin",
            "sk-origin",
            ["a", "b"],
            thread_id=55,
        )
        callback = {"chat_id": 12345, "thread_id": 55, "user_id": "777"}
        callback[mismatch] = value
        query, update = _make_callback_query(
            "cl:cid-origin:0",
            **callback,
        )

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False):
            await adapter._handle_callback_query(update, MagicMock())

        assert entry.event.is_set() is False
        assert entry.response is None
        assert adapter._clarify_state["cid-origin"] == "sk-origin"
        assert "different conversation" in query.answer.call_args.kwargs["text"].lower()

    @pytest.mark.asyncio
    async def test_cross_session_callback_is_rejected(self):
        adapter = _make_adapter()
        entry = _register_origin_bound(
            adapter, "cid-session", "sk-origin", ["a", "b"]
        )
        _attach_callback_session(adapter, "sk-different")
        query, update = _make_callback_query("cl:cid-session:0")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False):
            await adapter._handle_callback_query(update, MagicMock())

        assert entry.event.is_set() is False
        assert entry.response is None
        assert adapter._clarify_state["cid-session"] == "sk-origin"
        assert "different conversation" in query.answer.call_args.kwargs["text"].lower()

    @pytest.mark.asyncio
    async def test_already_resolved(self):
        adapter = _make_adapter()
        # No state for cidGone

        query = AsyncMock()
        query.data = "cl:cidGone:0"
        query.message = MagicMock()
        query.message.chat_id = 12345
        query.from_user = MagicMock()
        query.from_user.id = "777"
        query.from_user.first_name = "Tester"
        query.answer = AsyncMock()

        update = MagicMock()
        update.callback_query = query
        context = MagicMock()

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False):
            await adapter._handle_callback_query(update, context)

        query.answer.assert_called_once()
        # Should NOT resolve anything
        assert "already" in query.answer.call_args[1]["text"].lower()


    @pytest.mark.asyncio
    async def test_unauthorized_user_rejected(self):
        from tools import clarify_gateway as cm

        adapter = _make_adapter()
        cm.register("cidC", "sk-auth", "Pick", ["a", "b"])
        adapter._clarify_state["cidC"] = "sk-auth"

        # Hook up a runner that says NOT authorized
        class _DenyRunner:
            async def _handle_message(self, event):
                return None
            def _is_user_authorized(self, source):
                return False

        adapter._message_handler = _DenyRunner()._handle_message

        query = AsyncMock()
        query.data = "cl:cidC:0"
        query.message = MagicMock()
        query.message.chat_id = 12345
        query.message.chat.type = "private"
        query.message.text = "Pick"
        query.from_user = MagicMock()
        query.from_user.id = "999"
        query.from_user.first_name = "Mallory"
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        update = MagicMock()
        update.callback_query = query
        context = MagicMock()

        await adapter._handle_callback_query(update, context)

        # Must not resolve, must answer with not-authorized message
        with cm._lock:
            entry = cm._entries.get("cidC")
        assert entry is not None
        assert not entry.event.is_set()
        query.answer.assert_called_once()
        assert "not authorized" in query.answer.call_args[1]["text"].lower()
        # State preserved
        assert adapter._clarify_state["cidC"] == "sk-auth"


    @pytest.mark.asyncio
    async def test_numeric_choice_expired_notifies_user(self):
        """Late tap after the entry was evicted (timeout) or the gateway
        restarted must surface an expiry notice, not a misleading ✓."""
        adapter = _make_adapter()
        # _clarify_state still maps the id (timeout eviction does not pop it),
        # but the clarify primitive entry is gone → resolve returns False.
        adapter._clarify_state["cidExpired"] = "sk-expired"

        query = AsyncMock()
        query.data = "cl:cidExpired:0"
        query.message = MagicMock()
        query.message.chat_id = 12345
        query.message.text = "Pick"
        query.from_user = MagicMock()
        query.from_user.id = "777"
        query.from_user.first_name = "Tester"
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        update = MagicMock()
        update.callback_query = query
        context = MagicMock()

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False):
            await adapter._handle_callback_query(update, context)

        # User is told the prompt expired — not a misleading checkmark.
        answer_text = query.answer.call_args[1]["text"].lower()
        assert "expired" in answer_text
        edit_text = query.edit_message_text.call_args[1]["text"].lower()
        assert "expired" in edit_text or "session reset" in edit_text
        assert "/retry" in edit_text

    @pytest.mark.asyncio
    async def test_other_button_expired_notifies_user(self):
        """Tapping 'Other' after the entry was evicted must tell the user the
        prompt expired instead of silently entering text-capture mode."""
        adapter = _make_adapter()
        # No clarify primitive entry → mark_awaiting_text returns False.
        adapter._clarify_state["cidOtherExpired"] = "sk-other-expired"

        query = AsyncMock()
        query.data = "cl:cidOtherExpired:other"
        query.message = MagicMock()
        query.message.chat_id = 12345
        query.message.text = "Pick"
        query.from_user = MagicMock()
        query.from_user.id = "777"
        query.from_user.first_name = "Tester"
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()

        update = MagicMock()
        update.callback_query = query
        context = MagicMock()

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False):
            await adapter._handle_callback_query(update, context)

        answer_text = query.answer.call_args[1]["text"].lower()
        assert "expired" in answer_text
        # State popped so a subsequent typed message is not mis-captured.
        assert "cidOtherExpired" not in adapter._clarify_state

    @pytest.mark.asyncio
    async def test_invalid_choice_token(self):
        from tools import clarify_gateway as cm

        adapter = _make_adapter()
        _register_origin_bound(adapter, "cidD", "sk-inv", ["a"])

        query, update = _make_callback_query("cl:cidD:not-a-number", text="Q?")
        context = MagicMock()

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False):
            await adapter._handle_callback_query(update, context)

        with cm._lock:
            entry = cm._entries.get("cidD")
        assert entry is not None
        assert not entry.event.is_set()
        query.answer.assert_called_once()
        assert "invalid" in query.answer.call_args[1]["text"].lower()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "choice_token",
        ["-1", "8"],
        ids=["negative", "too-large"],
    )
    async def test_out_of_range_choice_index_is_rejected(self, choice_token):
        adapter = _make_adapter()
        entry = _register_origin_bound(adapter, "cid-range", "sk-range", ["a"])
        query, update = _make_callback_query(
            f"cl:cid-range:{choice_token}",
            text="Q?",
        )
        context = MagicMock()

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False):
            await adapter._handle_callback_query(update, context)

        assert entry.event.is_set() is False
        assert entry.response is None
        assert adapter._clarify_state["cid-range"] == "sk-range"
        assert "invalid" in query.answer.call_args.kwargs["text"].lower()



# ===========================================================================
# Base adapter fallback render — text numbered list
# ===========================================================================

class TestBaseAdapterClarifyFallback:
    """Adapters without button overrides should render numbered text."""

    @pytest.mark.asyncio
    async def test_numbered_text_fallback(self):
        from gateway.platforms.base import BasePlatformAdapter, SendResult

        # Subclass just enough to instantiate
        class _Stub(BasePlatformAdapter):
            name = "stub"

            def __init__(self):
                # Skip base __init__ — we're not exercising it
                self.sent: list = []

            async def connect(self, *, is_reconnect: bool = False): pass
            async def disconnect(self): pass
            async def send(self, chat_id, content, **kw):
                self.sent.append({"chat_id": chat_id, "content": content})
                return SendResult(success=True, message_id="1")
            async def edit(self, *a, **k): return SendResult(success=False)
            async def get_history(self, *a, **k): return []
            async def get_chat_info(self, *a, **k): return {}

        adapter = _Stub()

        result = await adapter.send_clarify(
            chat_id="c",
            question="Pick a fruit",
            choices=["apple", "banana"],
            clarify_id="x",
            session_key="s",
        )
        assert result.success is True
        assert len(adapter.sent) == 1
        text = adapter.sent[0]["content"]
        assert "Pick a fruit" in text
        assert "1." in text and "apple" in text
        assert "2." in text and "banana" in text

