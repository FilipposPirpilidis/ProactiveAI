import json
from unittest.mock import AsyncMock

from app.editor import CardEditor
from app.ollama import OllamaError


async def test_editor_retry_preserves_threshold_and_privacy(caplog):
    import logging
    caplog.set_level(logging.INFO)
    client, memory = AsyncMock(), AsyncMock()
    memory.delivered_cards.return_value = ()
    editor = CardEditor(client, memory)
    editor.decision_mode = True
    score = dict(relevance=5, novelty=4, usefulness=3, natural=True,
                 duplicate=False, noise=False, kind="tradeoff")
    client.chat.side_effect = ['{"private-text":1}', json.dumps(score)]
    assert await editor.review("session", "private-text", "sample", "tradeoff") is None
    assert client.chat.await_count == 2
    assert "validation" in caplog.text and "private-text" not in caplog.text
    for failure, label in [(TimeoutError(), "timeout"), (OllamaError("private-text"), "provider")]:
        client.chat.side_effect = failure
        assert await editor.review("session", "sample", "text", "tradeoff") is None
        assert label in caplog.text and "private-text" not in caplog.text
    assert client.chat.await_count == 4
    client.chat.side_effect = ["not-json", json.dumps({**score, "usefulness": 4})]
    assert await editor.review("session", "context", "card", "tradeoff") == ()


async def test_question_anchor_keeps_current_evidence_and_excludes_glossary(monkeypatch):
    from app.main import ServiceContainer
    from app.config import Settings
    monkeypatch.setenv("CARD_EDITOR_ENABLED", "true")
    monkeypatch.delenv("DECISION_CARDS_ENABLED", raising=False)
    settings = Settings(_env_file=None)
    original = ServiceContainer(settings, context_cards=True).editor
    assert original is not None and not original.decision_mode
    monkeypatch.setenv("DECISION_CARDS_ENABLED", "true")
    svc = ServiceContainer(settings, context_cards=True)
    assert svc.editor is not None and svc.editor.decision_mode
    speech = "Αξίζει να το πουλήσω ή να το κρατήσω;\nΜου εξοικονομεί χρόνο καθημερινά."
    topic = svc.topic_observer
    topic.ollama.chat = AsyncMock(return_value=json.dumps({"candidates": [dict(
        should_trigger=True, intent="definition", insight="Selling means exchanging for money.",
        confidence=0.95, reason="test", subject="sales", angle="definition", source_text="χρόνο")]}))
    assert not await topic.detect_many(speech, language="el", shown_insights=("previous",))
    call = topic.ollama.chat.await_args
    assert call is not None
    system, user = call.args[0]
    assert "assumption" in system["content"]
    data = json.loads(user["content"])
    assert data["decision_anchor"].startswith("Αξίζει")
    assert data["current"] == speech.splitlines()[-1]
    assert data["already_shown"] == ["previous"]
    assert "glossary" not in data["current"]


async def test_immediate_generation_protects_questions_and_avoids_attribution(monkeypatch):
    from app.main import ServiceContainer
    from app.config import Settings
    from app.models import Detection
    from app.decisions import decision_anchor
    monkeypatch.setenv("CARD_EDITOR_ENABLED", "true")
    monkeypatch.setenv("DECISION_CARDS_ENABLED", "true")
    svc = ServiceContainer(Settings(_env_file=None), context_cards=True)
    assert not decision_anchor("Worth a look" + "\nother" * 12)
    assert not decision_anchor("The team labels samples.")
    speech = "Should we automate sorting?"
    assert decision_anchor(speech) == speech
    chat = AsyncMock(return_value="Compare the error rates.")
    svc.insight_ollama.chat = chat
    for intent, expected in [("tradeoff", True), ("question", False), ("fact_check", False)]:
        d = Detection(should_trigger=True, confidence=0.95, intent=intent, reason="test")
        await svc.insights.generate("sample", speech, d, [])
        call = chat.await_args
        assert call is not None
        assert ("untested assumption" in call.args[0][0]["content"]) == expected


async def test_no_glossary_for_decision_unless_explicitly_requested(monkeypatch):
    from app.main import ServiceContainer
    from app.config import Settings
    monkeypatch.setenv("CARD_EDITOR_ENABLED", "true")
    monkeypatch.setenv("DECISION_CARDS_ENABLED", "true")
    svc = ServiceContainer(Settings(_env_file=None), context_cards=True)
    svc.trigger_ollama.chat = AsyncMock(return_value=json.dumps(dict(
        should_trigger=True, confidence=0.99, intent="definition", reason="test")))
    for turn, expected in [("Αξίζει να αγοράσω αυτό το API;", False), ("Τι σημαίνει API;", True)]:
        d = await svc.detector._classify_with_llm("s", "Αξίζει να πληρώσω;\n" + turn, turn)
        assert d.should_trigger == expected
