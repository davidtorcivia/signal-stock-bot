"""What the model is told, and what survives of what it writes."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.llm.client import LLMClient, LLMError
from src.llm.deep_think import DeepThinkClient
from src.llm.history import ConversationHistory
from src.llm.output_safety import strip_tool_call_leak
from src.llm.summarizer import Summarizer
from src.llm.tool_runtime import ensure_tool_result_envelope
from src.predictions import PredictionStore
from src.predictions_resolver import PredictionResolver
from src.settings_store import SettingsStore

from .ask_harness import Room, ScriptedLLM

DAVE = "+15550000001"


def bot_tools(*names):
    schemas = [
        {"type": "function", "function": {"name": n, "parameters": {}}}
        for n in names
    ]
    return SimpleNamespace(
        NAMESPACE="bot", list_tools=lambda policy=None: list(schemas),
        call=AsyncMock(return_value="AAPL 200"),
    )


def tool_result(room, call=-1) -> str:
    return room.llm.seen[call][0][-1]["content"]


# --- near-miss tool names ---------------------------------------------------


async def test_a_command_called_without_its_prefix_is_named(tmp_path):
    room = Room(
        tmp_path, [("", [("price", {"args": ["AAPL"]})]), "AAPL is $200"],
        bot_tools=bot_tools("bot__price"),
    )
    await room.asks(DAVE, "AAPL price?")
    assert "bot__price" in tool_result(room)
    assert "conversational" not in tool_result(room)


async def test_a_discovered_tool_called_directly_is_sent_to_invoke(tmp_path):
    search = SimpleNamespace(
        server_name="brave", qualified_name="brave__web", description="",
        input_schema={},
    )
    mcp = SimpleNamespace(
        all_tools=lambda: [search], server_names=lambda: ["brave"],
        server_summaries=lambda: {"brave": "web search"},
    )
    room = Room(
        tmp_path, [("", [("brave__web", {"q": "x"})]), ("", [("who__who", {})]), "ok"],
        mcp_manager=mcp,
    )
    room.policy.mcp_servers = ["brave"]
    await room.asks(DAVE, "search for x")
    assert "call this through mcp__invoke with name=" in tool_result(room, 1)
    assert "conversational" in tool_result(room, 2)


# --- an answer written beside a note-keeping call ---------------------------


REMEMBER = ("remember", {"subject": "Dave", "fact": "moved to Denver"})


@pytest.fixture
def note_room(tmp_path):
    def build(*replies):
        room = Room(tmp_path, replies)

        async def execute(call, messages, ctx, attachments, tools=None, ledger=None):
            name = call["function"]["name"]
            messages.append({
                "role": "tool", "tool_call_id": call["id"], "name": name,
                "content": ensure_tool_result_envelope(name, "done", ok=True),
            })
        room.ask._execute_tool_call = execute
        return room
    return build


async def test_answer_beside_a_note_survives_an_empty_next_round(note_room):
    room = note_room(("Denver suits you.", [REMEMBER]), "")
    assert (await room.asks(DAVE, "I moved to Denver")).text == "Denver suits you."


async def test_answer_beside_a_note_survives_a_failed_next_round(note_room):
    room = note_room(("Denver suits you.", [REMEMBER]), LLMError("503"))
    assert (await room.asks(DAVE, "I moved to Denver")).text == "Denver suits you."


JOURNAL = ("portfolio_journal_append", {"text": "x"})


@pytest.mark.parametrize("last", ["", LLMError("503")])
@pytest.mark.parametrize("fields", [{}, {"implicit_reason": "a question"}])
async def test_a_line_beside_a_journal_entry_goes_out_with_the_trade(
    note_room, last, fields,
):
    room = note_room(
        ("", [("portfolio_buy", {})]), ("And no, not INTC.", [JOURNAL]), last,
    )
    result = await room.asks(DAVE, "buy NVDA. INTC too?", **fields)
    if fields and not last:
        assert not result.success  # it chose to say nothing
    else:
        assert result.text == "And no, not INTC.\n\ndone"


async def test_a_scheduled_run_that_fails_after_a_note_counts_as_failed(note_room):
    room = note_room(("Noting this fill.", [JOURNAL]), LLMError("503"))
    assert not (await room.asks(DAVE, "x", automation_source="order")).success


async def test_a_later_answer_still_wins(note_room):
    room = note_room(("Denver suits you.", [REMEMBER]), "Welcome to Denver!")
    assert (await room.asks(DAVE, "I moved to Denver")).text == "Welcome to Denver!"


@pytest.mark.parametrize("replies", [
    [("Let me check.", [("bot__price", {})]), ""],
    [("Noted.", [REMEMBER]), ("Let me check.", [("bot__price", {})]), ""],
])
async def test_text_before_a_lookup_is_not_an_answer(note_room, replies):
    result = await note_room(*replies).asks(DAVE, "price?")
    assert not result.success
    assert "Let me check" not in result.text


@pytest.mark.parametrize("fields", [
    {"implicit_reason": "a question"}, {"automation_source": "cron"},
])
async def test_an_unprompted_run_may_still_go_quiet(note_room, fields):
    room = note_room(("Thinking aloud.", [REMEMBER]), "")
    assert not (await room.asks(DAVE, "hm", **fields)).success


# --- tool results -----------------------------------------------------------


def test_a_cut_tool_result_says_how_much_is_missing(tmp_path):
    out = json.loads(ensure_tool_result_envelope(
        "bot__news", "line\n" * 10_000, artifact_dir=tmp_path,
    ))
    assert out["truncated"] is True
    shown = len(out["data"])
    assert 9_000 < shown < 12_000
    assert out["warning"].startswith(f"first {shown} of 50000 characters")


def test_a_whole_tool_result_carries_no_warning():
    out = json.loads(ensure_tool_result_envelope("bot__news", "x" * 9_000))
    assert (out["truncated"], out["warning"]) == (False, None)


# --- leaked markup ----------------------------------------------------------


@pytest.mark.parametrize("leak", [
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>bot__price",
    '<｜DSML｜function_calls>\n<｜DSML｜invoke name="bot__price">',
    '<function_calls>\n<invoke name="bot__price">',
])
def test_deepseek_and_xml_markup_is_cut(leak):
    assert strip_tool_call_leak(f"Checking.\n\n{leak}") == "Checking."


@pytest.mark.parametrize("text", [
    "use std::function<int(int)>", "#include <functional>", "a <b> c", "x < y｜z",
])
def test_ordinary_angle_brackets_are_left_alone(text):
    assert strip_tool_call_leak(text) == text


# --- cut-off replies are logged ----------------------------------------------


@pytest.mark.parametrize("finish,logged", [("length", True), ("stop", False)])
async def test_a_reply_cut_off_mid_sentence_is_logged(
    tmp_path, monkeypatch, caplog, finish, logged,
):
    store = SettingsStore(str(tmp_path / "s.db"))
    for key, value in {
        "llm_enabled": True, "llm_base_url": "https://llm.example/v1",
        "llm_api_key": "k", "llm_model": "m",
    }.items():
        store.set(key, value)
    monkeypatch.setattr("src.llm.client.resilient_chat_post", AsyncMock(return_value={
        "choices": [{
            "message": {"role": "assistant", "content": "NVDA fell because the"},
            "finish_reason": finish,
        }],
    }))
    with caplog.at_level(logging.WARNING):
        await LLMClient(store).chat_messages([{"role": "user", "content": "why?"}])
    assert ("cut off by max_tokens" in caplog.text) is logged


# --- dates --------------------------------------------------------------------


async def test_deep_think_is_told_the_date(tmp_path, monkeypatch):
    store = SettingsStore(str(tmp_path / "s.db"))
    for key, value in {
        "deep_think_enabled": True, "deep_think_base_url": "https://x.example/v1",
        "deep_think_api_key": "k", "deep_think_model": "m",
    }.items():
        store.set(key, value)
    client = DeepThinkClient(store)
    loop = AsyncMock(return_value=("notes", [], 0, 0))
    monkeypatch.setattr(client, "_run_tool_loop", loop)
    await client.think("what reports this week?")
    system, user = loop.call_args.kwargs["messages"]
    assert "[Current time:" in user["content"]
    assert "[Current time:" not in system["content"]


async def test_the_judge_is_told_when_a_prediction_was_made(tmp_path):
    store = PredictionStore(db_path=str(tmp_path / "p.db"))
    await store.create(
        user_hash="h", user_label="Dave", group_id="g1", context_key="group:g1",
        claim="gains 10% from here", deadline_utc=1_700_000_000,
    )
    pred = (await store.list_open("group:g1"))[0]
    pred.created_at = 1_690_000_000  # 2023-07-22 04:26 UTC
    llm = ScriptedLLM(
        SettingsStore(str(tmp_path / "s.db")), ['{"verdict": "right", "note": "x"}'],
    )
    llm.status = lambda: {"ready": True}
    await PredictionResolver(
        store=store, provider_manager=None, llm_client=llm,
    )._resolve_with_llm(pred)
    assert "on 2023-07-22 04:26 UTC" in llm.prompt()


# --- names and recall -----------------------------------------------------------


async def test_the_summarizer_sees_names(tmp_path):
    room = Room(tmp_path, ["hi Dave"])
    await room.names.set_name("Dave", phone=DAVE)
    await room.asks(DAVE, "I moved to Denver")
    await room.asks("+15550004137", "me too")
    turns = await room.history.turns_to_summarize("group:g1", 0, keep_recent=0)
    summarizer = Summarizer(room.llm, room.history, room.store)
    lines = [summarizer._format_turn(t) for t in turns]
    assert "; Dave; " in lines[0] and "; bot to Dave; " in lines[1]
    assert "; ...4137; " in lines[2]


async def exchange(history, question, answer):
    turn = await history.append("group:x", "user", question)
    await history.append("group:x", "assistant", answer, parent_turn_ref=f"h{turn}")


async def test_recall_matches_cashtags_and_brings_the_answer(tmp_path):
    history = ConversationHistory(str(tmp_path / "h.db"))
    await exchange(history, "what about DAL?", "Airlines hate expensive fuel.")
    await exchange(history, "and lunch?", "Tacos.")
    found = await history.retrieve_relevant("group:x", "still like $DAL?")
    assert [t["content"] for t in found] == [
        "what about DAL?", "Airlines hate expensive fuel.",
    ]


async def test_recall_brings_the_question_when_the_answer_matches(tmp_path):
    history = ConversationHistory(str(tmp_path / "h.db"))
    await exchange(history, "why did it drop?", "Delta cut guidance on fuel.")
    found = await history.retrieve_relevant("group:x", "fuel guidance", limit=4)
    assert [t["role"] for t in found] == ["user", "assistant"]


@pytest.mark.parametrize("ticker", ["$F", "$NOW", "$ON"])
async def test_recall_keeps_tickers_that_look_like_nothing(tmp_path, ticker):
    history = ConversationHistory(str(tmp_path / "h.db"))
    await exchange(history, f"thoughts on {ticker}?", "Overpriced.")
    found = await history.retrieve_relevant("group:x", f"still keen on {ticker}?")
    assert [t["content"] for t in found][1:] == ["Overpriced."]


async def test_a_long_answer_does_not_bury_its_question(tmp_path):
    history = ConversationHistory(str(tmp_path / "h.db"))
    essay = " ".join(f"reason{i}" for i in range(70))
    await exchange(history, "what's your target on DAL?", essay)
    for other in ("NVDA", "AAPL", "MSFT"):
        await exchange(history, f"{other} target?", "Higher.")
    found = await history.retrieve_relevant("group:x", "what was your target on DAL?")
    assert found[0]["content"] == "what's your target on DAL?"
    assert found[1]["content"] == essay


async def test_recall_never_returns_more_rows_than_asked(tmp_path):
    history = ConversationHistory(str(tmp_path / "h.db"))
    for i in range(6):
        await exchange(history, f"cobalt {i}", f"cobalt answer {i}")
    assert len(await history.retrieve_relevant("group:x", "cobalt", limit=4)) == 4
