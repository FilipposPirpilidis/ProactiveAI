from app.config import Settings
from app.context_cards import CardSettings
from app.main import ServiceContainer


def services(enabled=True):
    return ServiceContainer(Settings(_env_file=None), context_cards=enabled)


def test_remember_reworded_heading_but_allow_other_topics_and_sessions():
    detector = services().detector
    detector.record_insight("s", "Barrier — A unique network protects your business.")
    assert detector.is_repeated_insight("s", "Εμπόδιο (Barrier) — Η αξία είναι στο δίκτυο.")
    assert not detector.is_repeated_insight("other", "Barrier — What protects a product?")
    assert not detector.is_repeated_insight("s", "Pricing — Measure renewal rates.")
    assert not CardSettings(_env_file=None).context_cards_enabled


def test_selective_gate_preserves_questions_and_technical_terms():
    from app.models import Detection, Insight

    gate = services().freshness
    def accepts(text, intent, source):
        detection = Detection(should_trigger=True, confidence=0.9, reason="test",
                              intent=intent, knowledge_scope="stable", source_text=source)
        card = Insight(session_id="s", text=text, intent=intent, confidence=0.9)
        return gate.validate(card, detection, elapsed_seconds=0, max_age_seconds=10,
                             source_is_current=True, repeated=False).accepted

    assert not accepts("Διαruptive αλλαγή", "tradeoff", "αλλαγή")
    assert not accepts("A widget is a component.", "definition", "widgets")
    assert accepts("A widget is a component.", "definition", "What is a widget?")
    assert accepts("Τι αλλάζει με το API;", "tradeoff", "API")
    assert accepts("Χρησιμοποίησε το API.", "question", "Πώς;")


async def test_context_prompt_links_earlier_question_and_respects_silence():
    svc = services()
    assert svc.topic_observer.max_candidates == 1
    assert services(False).topic_observer.max_candidates == 3
    captured = []
    async def capture(messages, **kwargs):
        captured.extend(messages)
        return '{"candidates":[]}'
    svc.topic_observer.ollama.chat = capture
    conversation = "What makes this defensible?\nA competitor can replicate the interface."
    assert not await svc.topic_observer.detect_many(conversation, shown_insights=("Prior point",))
    assert captured[0]["role"] == "system"
    assert "Prefer silence" in captured[0]["content"]
    assert "What makes this defensible?" in captured[-1]["content"]
    assert "Prior point" in captured[-1]["content"]
    assert "Earlier decision or question" in captured[-1]["content"]


def test_opt_in(monkeypatch):
    monkeypatch.setenv("CONTEXT_CARDS_ENABLED", "true")
    assert ServiceContainer(Settings(_env_file=None)).topic_observer.max_candidates == 1
