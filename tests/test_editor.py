from app.main import ServiceContainer
from app.config import Settings


def test_editor_is_opt_in(monkeypatch):
    monkeypatch.delenv("CARD_EDITOR_ENABLED", raising=False)
    assert getattr(ServiceContainer(Settings(_env_file=None), context_cards=True), "editor", None) is None
    monkeypatch.setenv("CARD_EDITOR_ENABLED", "true")
    assert ServiceContainer(Settings(_env_file=None), context_cards=True).editor is not None
    assert ServiceContainer(Settings(_env_file=None), context_cards=False).editor is None


def test_score_and_noise():
    from app.editor import Review, interruption, awkward
    good = dict(relevance=4, novelty=4, usefulness=5, natural=True,
                duplicate=False, noise=False, kind="tradeoff")
    assert Review.model_validate(good).accepted()
    for key, value in [("novelty", 1), ("noise", True), ("kind", "glossary"),
                       ("duplicate", True), ("natural", False), ("relevance", 2)]:
        assert not Review.model_validate({**good, key: value}).accepted()
    assert interruption("Your team probably spends hours on reviews. Ready for a change?")
    assert not interruption("Can your team explain this API?")
    assert not interruption("Μιλάμε για reviews στο API. What failed?")
    assert awkward("αναπνοígeno")
    assert awkward("Η εντολή εκτελείται behalf του χρήστη.")
    assert not awkward("Χρησιμοποίησε το API για το update.")


async def test_review_only_uses_delivered_cards_from_same_session(tmp_path):
    from app.editor import CardEditor
    from app.memory import MemoryEngine
    from app.models import Insight
    import json
    from unittest.mock import AsyncMock

    memory = MemoryEngine(str(tmp_path / "history.db"))
    await memory.initialize()
    try:
        async def send(session, text, delivered):
            card = Insight(session_id=session, text=text, intent="tradeoff", confidence=0.9)
            await memory.store_insight(card)
            if delivered:
                await memory.mark_insight_delivered(card.id)
        await send("other", "private", True)
        await send("s", "discarded", False)
        await send("s", "shown", True)
        client = AsyncMock()
        client.chat.return_value = json.dumps(dict(relevance=5, novelty=4, usefulness=4,
            natural=True, noise=False, duplicate=False, kind="test"))
        editor = CardEditor(client, memory)
        ticket = await editor.review("s", "prior context", "new check", "tradeoff")
        assert ticket == ("shown",)
        assert await editor.current("s", ticket)
        await send("s", "concurrent", True)
        assert not await editor.current("s", ticket)
        client.chat.return_value = "malformed"
        assert await editor.review("s", "prior context", "check", "tradeoff") is None
        assert await editor.review("s", "prior context", "answer", "question") == ("shown", "concurrent")
        assert client.chat.await_count == 2
    finally:
        await memory.close()


async def test_live_routing(monkeypatch, tmp_path):
    import asyncio
    from unittest.mock import AsyncMock, Mock
    from app.main import _handle_transcript, _process_final_transcript
    from app.buffer import PartialTranscriptAssembler, TranscriptBuffer
    from app.models import TranscriptMessage, Detection
    monkeypatch.setenv("CARD_EDITOR_ENABLED", "true")
    svc = ServiceContainer(Settings(_env_file=None, database_path=str(tmp_path / "sample.db"),
                           knowledge_enabled=False, question_observer_enabled=False), context_cards=True)
    await svc.memory.initialize()
    try:
        ws, lock = AsyncMock(), asyncio.Lock()
        worker = Mock()
        event = TranscriptMessage(text="Your team likely needs a faster solution. Ready to try?")
        await _handle_transcript(ws, lock, worker, worker, worker, worker, svc,
                                 TranscriptBuffer(), PartialTranscriptAssembler(), "c", "s", event)
        worker.submit.assert_not_called()
        assert ws.send_json.await_args.args[0]["reason"] == "background_pitch"
        event = TranscriptMessage(text="We are comparing two delivery options.")
        svc.detector.detect_conversation = AsyncMock(return_value=Detection(
            should_trigger=True, intent="tradeoff", confidence=0.95, knowledge_scope="stable",
            insight="Delivery means moving something to its destination.", reason="test"))
        svc.insight_ollama.chat = AsyncMock(return_value="{}")
        await _process_final_transcript(ws, lock, asyncio.Lock(), svc, "c", "s", event, event.text)
        assert ws.send_json.await_args.args[0]["reason"] == "editor_skip"
        assert not await svc.memory.recent_insight_texts("s")
    finally:
        await svc.memory.close()
        await svc.insight_ollama.close()
        await svc.trigger_ollama.close()


async def test_editor_allows_distinct_angles_on_same_title(monkeypatch):
    from unittest.mock import AsyncMock
    monkeypatch.setenv("CARD_EDITOR_ENABLED", "true")
    svc = ServiceContainer(Settings(_env_file=None), context_cards=True)
    svc.detector.record_insight("s", "Storage — Price changes with volume.")
    assert not svc.detector.is_repeated_insight("s", "Storage — Test recovery after power loss.")
    svc.trigger_ollama.chat = AsyncMock(return_value='{"candidates":[]}')
    await svc.topic_observer.detect_many("What happens if the device loses power?")
    call = svc.trigger_ollama.chat.await_args
    assert call is not None
    messages = call.args[0]
    assert "counterexample" in messages[0]["content"]
    assert "decision test" in messages[0]["content"]
    assert "Explanation is a primary" not in messages[1]["content"]
