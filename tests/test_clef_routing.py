import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from app.editor import CardEditor
from app.ollama import OllamaError


def setup_editor():
    memory = AsyncMock()
    memory.delivered_cards.return_value = ("prior",)
    client = AsyncMock()
    client.chat.return_value = json.dumps(dict(relevance=5, novelty=4, usefulness=4,
        natural=True, noise=False, duplicate=False, kind="test"))
    return CardEditor(client, memory, decision_mode=True, clef_enabled=True), client


@pytest.mark.parametrize("decision", [True, False])
async def test_valid_decision_final(decision):
    editor, client = setup_editor()
    client.clef.return_value = (decision, {})
    result = await editor.review("s", "x" * 3000, "card", "tradeoff")
    assert result == (("prior",) if decision else None)
    client.clef.assert_awaited_once_with("x" * 2400, ["prior"], "card")
    client.chat.assert_not_awaited()


async def test_failure_cooldown_recovery_and_both_offline():
    editor, client = setup_editor()
    client.clef.return_value = (None, "invalid")
    for _ in range(3):
        assert await editor.review("s", "input", "card", "tradeoff") == ("prior",)
    assert client.clef.await_count == 2
    assert client.chat.await_count == 3
    client.chat.side_effect = OllamaError("offline")
    assert await editor.review("s", "input", "card", "tradeoff") is None
    editor.resume_at = 0
    client.clef.return_value = (True, {})
    assert await editor.review("s", "input", "card", "tradeoff") == ("prior",)
    assert editor.failures == 0


async def test_no_cloud_for_obvious_grammar_or_direct_answers():
    editor, client = setup_editor()
    assert await editor.review("s", "input", "behalf του χρήστη", "tradeoff") is None
    assert await editor.review("s", "input", "answer", "question") == ("prior",)
    client.clef.assert_not_awaited()
    client.chat.assert_not_awaited()


async def test_deadline_and_fallback():
    editor, client = setup_editor()
    async def stalled(*args):
        await asyncio.sleep(10)
    client.clef.side_effect = stalled
    async with asyncio.timeout(3):
        assert await editor.review("s", "input", "card", "tradeoff") == ("prior",)
    client.chat.assert_awaited_once()


def test_opt_in(monkeypatch):
    from app.main import ServiceContainer
    from app.config import Settings
    monkeypatch.setenv("CARD_EDITOR_ENABLED", "true")
    for enabled in (False, True):
        monkeypatch.setenv("CLEF_ENABLED", str(enabled))
        editor = ServiceContainer(Settings(_env_file=None), context_cards=True).editor
        assert editor is not None and editor.clef_enabled is enabled
