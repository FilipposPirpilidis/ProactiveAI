import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.main import QuestionInsightWorker, ServiceContainer
from app.config import Settings
from app.models import Detection, TranscriptMessage
from app.question_observer import QuestionObserver


@pytest.mark.parametrize("prefix", [
    "Without authentication,",
    "Speaker 2: Well, not on weekends,",
    "For groups of 2.5 million or more,",
])
def test_match_preserves_leading_constraints(prefix):
    spoken = f"{prefix} what is allowed?"
    assert not QuestionObserver.matches_turn(spoken, "What is allowed?")
    assert QuestionObserver.matches_turn(spoken, spoken)


def test_match_allows_separate_sentence_and_filler_prefix():
    assert QuestionObserver.matches_turn(
        "We discussed authentication. Speaker 2: Um, so, what is allowed?",
        "What is allowed?",
    )


def test_match_requires_complete_question_clause():
    matches = QuestionObserver.matches_turn
    assert not matches("What is safe when offline?", "What is safe")
    assert not matches("What is safe, and what is not?", "What is safe?")
    assert not matches("What is safe or not?", "What is safe?")
    assert not matches("What is safe when offline mode starts?", "When offline mode starts?")
    assert not matches("What is safe at 2.5 volts?", "What is safe at 2")
    assert not matches("What is safe? When offline?", "What is safe when offline?")
    assert matches("Speaker 1: Well, what is safe? I wonder.", "What is safe")
    assert matches("And what is safe when offline", "What is safe when offline?")
    assert matches("Τι είναι ασφαλές; Δεν ξέρω.", "Τι είναι ασφαλές;")


async def replay(
    tmp_path, monkeypatch, spoken, extracted, *, extra=(), expire=False, enabled=True
):
    monkeypatch.setenv("QUESTION_EVENT_BINDING", str(enabled))
    s = Settings(
        _env_file=None,
        database_path=str(tmp_path / "probe.db"),
        knowledge_enabled=False,
        web_search_enabled=False,
    )
    services = ServiceContainer(s)
    await services.memory.initialize()
    ws = AsyncMock()
    worker = QuestionInsightWorker(
        ws, asyncio.Lock(), asyncio.Lock(), services, "probe", "test"
    )
    now = asyncio.get_running_loop().time()
    for i, words in enumerate((spoken, *extra)):
        worker._turns.append(
            (now, TranscriptMessage(text=words, event_id=f"e{i}", language="en"))
        )

    async def assess(*args, **kwargs):
        if expire:
            worker._turns.clear()
            worker._turns.append(
                (now, TranscriptMessage(text=spoken, event_id="replacement"))
            )
        return Detection(
            should_trigger=True,
            confidence=0.99,
            intent="question",
            answer_status="unanswered",
            reason="fixture",
            knowledge_scope="stable",
            question_text=extracted,
            insight="Answer for the selected question.",
        )

    services.question_observer.assess = assess
    try:
        await worker._evaluate()
        await worker._evaluate()
        return [call.args[0]["event_id"] for call in ws.send_json.await_args_list]
    finally:
        await worker.close()
        await services.memory.close()
        await services.trigger_ollama.close()
        await services.insight_ollama.close()
        await services.web_search.close()


async def test_embedded_question_keeps_source_after_answer(tmp_path, monkeypatch):
    assert await replay(
        tmp_path,
        monkeypatch,
        "Let us discuss the example. What is strong typing?",
        "What is strong typing?",
        extra=("I am not sure.",),
    ) == ["e0"]


async def test_followup_with_speech_fillers(tmp_path, monkeypatch):
    assert await replay(
        tmp_path,
        monkeypatch,
        "What is strong typing?",
        "How is it different from weak typing?",
        extra=("And how is it different from, you know, weak weak typing?",),
    ) == ["e1"]


async def test_replacement_cannot_resurrect_stale_answer(tmp_path, monkeypatch):
    assert (
        await replay(
            tmp_path,
            monkeypatch,
            "What is strong typing?",
            "What is strong typing?",
            expire=True,
        )
        == []
    )


async def test_wrong_question_rejected(tmp_path, monkeypatch):
    assert (
        await replay(
            tmp_path, monkeypatch, "What is strong typing?", "What is weak typing?"
        )
        == []
    )


async def test_legacy_unchanged(tmp_path, monkeypatch):
    assert (
        await replay(
            tmp_path,
            monkeypatch,
            "First topic. What is strong typing?",
            "What is strong typing?",
            enabled=False,
        )
        == []
    )


async def test_queued_questions_wait_until_their_own_deadlines(monkeypatch):
    now = 0.0
    evaluated = []
    services = SimpleNamespace(
        question_event_binding=True,
        question_observer=QuestionObserver,
        settings=SimpleNamespace(question_observer_context_items=8, question_answer_grace_seconds=10),
    )
    worker = QuestionInsightWorker(
        AsyncMock(), asyncio.Lock(), asyncio.Lock(), services, "probe", "test"
    )

    def submit(name):
        worker.submit(TranscriptMessage(text=f"What is {name}?", event_id=name))

    async def sleep(delay):
        nonlocal now
        end = now + delay
        if now == 0:
            now = 8.0
            submit("momentum")
        now = end

    async def evaluate(target):
        nonlocal now
        evaluated.append((target.event_id, now))
        if target.event_id == "inertia":
            now += 2
            submit("force")
            now += 1

    clock = SimpleNamespace(time=lambda: now)
    monkeypatch.setattr("app.main.asyncio", SimpleNamespace(
        get_running_loop=lambda: clock, sleep=sleep, create_task=asyncio.create_task,
        CancelledError=asyncio.CancelledError,
    ))
    worker._evaluate = evaluate
    submit("inertia")
    await worker._task
    assert evaluated == [("inertia", 10), ("momentum", 18), ("force", 22)]


async def test_back_to_back_questions(tmp_path, monkeypatch):
    monkeypatch.setenv("QUESTION_EVENT_BINDING", "true")
    services = ServiceContainer(
        Settings(
            _env_file=None,
            database_path=str(tmp_path / "pair.db"),
            knowledge_enabled=False,
            web_search_enabled=False,
            question_answer_grace_seconds=0.01,
        )
    )
    await services.memory.initialize()
    ws = AsyncMock()
    worker = QuestionInsightWorker(
        ws, asyncio.Lock(), asyncio.Lock(), services, "probe", "test"
    )

    async def assess(turns, **kwargs):
        question = turns[kwargs["target_turn"]].split(": ", 1)[1]
        return Detection(
            should_trigger=True,
            confidence=0.99,
            intent="question",
            answer_status="unanswered",
            reason="fixture",
            knowledge_scope="stable",
            question_text=question,
            insight="Response to " + question,
        )

    services.question_observer.assess = assess
    try:
        for i, q in enumerate(
            ("What is inertia?", "How is it different from momentum?")
        ):
            worker.submit(TranscriptMessage(text=q, event_id=str(i), language="en"))
        await asyncio.wait_for(worker._task, 2)
        assert [x.args[0]["event_id"] for x in ws.send_json.await_args_list] == [
            "0",
            "1",
        ]
    finally:
        await worker.close()
        await services.memory.close()
        await services.trigger_ollama.close()
        await services.insight_ollama.close()
        await services.web_search.close()
