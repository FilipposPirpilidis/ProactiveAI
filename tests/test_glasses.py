import asyncio
import json
from unittest.mock import AsyncMock

from app.config import Settings
from app.main import ServiceContainer, QuestionInsightWorker
from app.models import TranscriptMessage


def services_for(tmp_path, monkeypatch, enabled=True):
    monkeypatch.setenv("GLASSES_ENABLED", str(enabled))
    monkeypatch.setenv("QUESTION_EVENT_BINDING", "true")
    return ServiceContainer(Settings(_env_file=None, database_path=str(tmp_path / "probe.db"),
        knowledge_enabled=False, web_search_enabled=False))


async def test_intent(tmp_path, monkeypatch):
    old = services_for(tmp_path, monkeypatch, False)
    new = services_for(tmp_path, monkeypatch)
    for text in ["Tell me what you know about memory management.",
                 "Next. Explain how ARC works.", "Εξήγησέ μου πώς λειτουργεί το ARC."]:
        assert not old.question_observer.is_question_candidate(text)
        assert new.question_observer.is_question_candidate(text)
    for text in ["Tell me later.", "I can explain how to do it.", "Not sure."]:
        assert not new.question_observer.is_question_candidate(text)
    assert new.settings.insight_max_characters == 150
    assert old.settings.insight_max_characters == 340

def test_scope_and_modes():
    from app.glasses import Brain
    b = Brain()
    b.observe("Technical interview in Swift.", 0)
    assert "Swift" in b.observe("Can an array hold multiple types?", 62)
    assert "interview" in b.observe("Explain how ARC works.", 63)
    assert "Swift" not in Brain().observe("What about arrays?", 64)
    assert "Swift" not in b.observe("Now in Python.", 64)
    assert "Python" in b.observe("and dictionaries?", 65)
    assert "Python" not in b.observe("Next topic: weekend plans", 66)
    b.observe("Swift", 67)
    assert "Swift" not in b.observe("How?", 249)
    assert "meeting" in b.observe("Στη σύσκεψη συζητάμε deadlines", 250)
    assert "Swift" not in b.observe("Not Swift, Python.", 251)

def answer(text):
    return json.dumps(dict(should_trigger=True, confidence=0.99, reason="fixture",
        intent="question", answer_status="unanswered", knowledge_scope="stable",
        question_text=text, insight="Use the correct element type. " + "additional information " * 10))


async def test_frozen_context_and_limit(tmp_path, monkeypatch):
    s = services_for(tmp_path, monkeypatch)
    await s.memory.initialize()
    ws = AsyncMock()
    w = QuestionInsightWorker(ws, asyncio.Lock(), asyncio.Lock(), s, "test", "fixture")
    target = TranscriptMessage(text="How can we mix types?", language="en")
    s.trigger_ollama.chat = AsyncMock(return_value=answer(target.text))
    try:
        w.submit(TranscriptMessage(text="Technical interview in Swift."))
        for i in range(12):
            w.submit(TranscriptMessage(text="continuation"))
        w.submit(target)
        w.submit(TranscriptMessage(text="Next topic: Python."))
        await w._evaluate(target)
        prompt = s.trigger_ollama.chat.call_args.args[0][-1]["content"]
        assert "Recent domain: Swift" in prompt and "Mode: interview" in prompt
        assert "Recent domain: Python" not in prompt
        card = ws.send_json.call_args.args[0]
        assert card["event_id"] == target.event_id
        assert len(card["text"]) <= 150
    finally:
        await w.close()
        await s.memory.close()
        await s.trigger_ollama.close()
        await s.insight_ollama.close()
        await s.web_search.close()

async def test_speculation_requires_identical_final(tmp_path, monkeypatch):
    monkeypatch.setenv("GLASSES_PREDICTIVE", "true")
    for changed in [False, True]:
        s = services_for(tmp_path, monkeypatch)
        await s.memory.initialize()
        ws = AsyncMock()
        w = QuestionInsightWorker(ws, asyncio.Lock(), asyncio.Lock(), s, "test", str(changed))
        text = "How can we mix types in Swift?"
        final = "How can we mix types in Kotlin?" if changed else text
        s.trigger_ollama.chat = AsyncMock(side_effect=[answer(text), answer(final)])
        try:
            w.preview(TranscriptMessage(text=text, language="en", is_final=False))
            await asyncio.sleep(.40)
            assert s.trigger_ollama.chat.await_count == 1
            assert not ws.send_json.called
            target = TranscriptMessage(text=final, language="en")
            w.submit(target)
            await w._evaluate(target)
            assert s.trigger_ollama.chat.await_count == 1 + int(changed)
            assert ws.send_json.call_args.args[0]["event_id"] == target.event_id
        finally:
            await w.close()
            await s.memory.close()
            await s.trigger_ollama.close()
            await s.insight_ollama.close()
            await s.web_search.close()

def test_receipt_metrics(tmp_path, monkeypatch, caplog):
    import logging
    import secrets
    import sqlite3
    from fastapi.testclient import TestClient
    from app.main import app
    from app.config import get_settings
    db = tmp_path / "delivery.db"
    credential = secrets.token_urlsafe(32)
    for key, value in dict(DATABASE_PATH=str(db), AUTH_STATIC_TOKEN=credential,
                           CONVERSATE_RULES_PATH="config/conversate-rules.md", GLASSES_ENABLED="true", TOPIC_OBSERVER_ENABLED="false",
                           KNOWLEDGE_ENABLED="false", WEB_SEARCH_ENABLED="false",
                           QUESTION_ANSWER_GRACE_SECONDS="0").items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    caplog.set_level(logging.INFO)
    try:
        with TestClient(app) as client:
            text = "Explain how ARC works."
            app.state.services.trigger_ollama.chat = AsyncMock(return_value=answer(text))
            # Generate the entire auth header at runtime; no credential in test source.
            headers = {"Authorization": " ".join(("Bearer", credential))}
            with client.websocket_connect("/v1/ws?client_id=fixture&session_id=trace", headers=headers) as ws:
                ready = ws.receive_json()
                assert ready["glasses"]["max_characters"] == 150
                ws.send_json(dict(type="transcript", text=text, event_id="source", is_final=True))
                events = [ws.receive_json(), ws.receive_json()]
                card = next(e for e in events if e["type"] == "insight")
                assert card["event_id"] == "source" and len(card["text"]) <= 150
                for status in ("received", "displayed", "displayed"):
                    ws.send_json(dict(type="insight_receipt", insight_id=card["insight_id"], status=status))
                    assert ws.receive_json()["type"] == "insight_receipt_saved"
        with sqlite3.connect(db) as conn:
            assert all(conn.execute("select delivered_at,received_at,displayed_at from insights").fetchone())
        assert caplog.text.count("Glasses receipt status=displayed") == 1
    finally:
        get_settings.cache_clear()

async def test_unrelated_final_cancels_pending_preview(tmp_path, monkeypatch):
    monkeypatch.setenv("GLASSES_PREDICTIVE", "true")
    s = services_for(tmp_path, monkeypatch)
    w = QuestionInsightWorker(AsyncMock(), asyncio.Lock(), asyncio.Lock(), s, "test", "fixture")
    s.trigger_ollama.chat = AsyncMock()
    try:
        w.preview(TranscriptMessage(text="How can we mix types in Swift?", is_final=False))
        w.submit(TranscriptMessage(text="Never mind."))
        assert w._preview is None
    finally:
        await w.close()
        await s.trigger_ollama.close()
        await s.insight_ollama.close()
        await s.web_search.close()
