from app.main import ServiceContainer
from app.config import Settings
from app.models import Detection, Insight


def services(monkeypatch, enabled=True):
    for key in ("CONTEXT_CARDS_ENABLED", "CARD_EDITOR_ENABLED", "CLEF_ENABLED", "DECISION_CARDS_ENABLED"):
        monkeypatch.setenv(key, "true")
    monkeypatch.setenv("EXPLANATORY_CUES_ENABLED", str(enabled))
    return ServiceContainer(Settings(conversate_rules_path="config/conversate-rules.md"))


def test_freshness(monkeypatch):
    d = Detection(should_trigger=True, confidence=.95, reason="central", intent="definition",
                  knowledge_scope="stable", source_text="Η αίτηση χρειάζεται ΑΜΚΑ.")
    i = Insight(session_id="test", text="ΑΜΚΑ — Αριθμός Μητρώου Κοινωνικής Ασφάλισης.",
                intent=d.intent, confidence=d.confidence)
    def run(gate, **kw):
        opts = dict(elapsed_seconds=1, max_age_seconds=5, source_is_current=True, repeated=False)
        return gate.validate(i, d, **(opts | kw)).reason
    assert run(services(monkeypatch, False).freshness) == "unsolicited_definition"
    gate = services(monkeypatch).freshness
    assert run(gate) == "fresh"
    assert run(gate, repeated=True) == "repeated_insight"
    assert run(gate, source_is_current=False) == "stale_source"
    d.knowledge_scope = "uncertain"
    assert run(gate) == "unsafe_knowledge_scope"

async def test_editor_policies(monkeypatch):
    import httpx, json
    s = services(monkeypatch)
    editor = s.editor
    async def empty(session):
        return ()
    monkeypatch.setattr(editor.memory, "delivered_cards", empty)
    seen = []
    def respond(request):
        questions = json.loads(request.content)["questions"]
        seen.append(questions["useful"]["instructions"])
        return httpx.Response(200, json={"model":"clef-2", "answers":{
            key: {"type":"noul", "noul":.95} for key in questions}})
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as wire:
        monkeypatch.setattr(editor.client, "_client", wire)
        await editor.review("s", "Ακούστηκε ο όρος ΑΜΚΑ.", "ΑΜΚΑ — Αριθμός Μητρώου Κοινωνικής Ασφάλισης.", "definition")
        await editor.review("s", "Should we ship?", "Check the rollback cost.", "tradeoff")
    assert "explanation" in seen[0] and "decision test" in seen[1]


def test_fallback():
    from app.editor import Review
    r = Review(relevance=5, novelty=4, usefulness=4, natural=True, duplicate=False,
               noise=False, kind="glossary")
    assert not r.accepted()
    assert r.accepted(explain=True)
    r.duplicate = True
    assert not r.accepted(explain=True)


async def test_generation(monkeypatch):
    s = services(monkeypatch)
    prompts = []
    async def capture(messages, **kwargs):
        prompts.append(messages[0]["content"])
        return '{"candidates":[]}'
    monkeypatch.setattr(s.trigger_ollama, "chat", capture)
    speech = "Πρέπει να δοθεί απάντηση για το ζήτημα.\nΣτο ρεπορτάζ αναφέρθηκε η συνεργασία των γιατρών με τον ΕΟΠΥΥ για τις ηλεκτρονικές συνταγές."
    await s.topic_observer.detect_many(speech, language="el")
    await s.detector.detect_conversation("s", speech, speech.splitlines()[-1], language="el")
    assert len(prompts) == 2 and all("listener" in p and "short heading" in p for p in prompts)
    await s.topic_observer.detect_many("Στο ρεπορτάζ πρέπει να αναφερθεί και ο ΕΟΠΥΥ.", language="el")
    assert "short heading" in prompts[-1]
    await s.topic_observer.detect_many("Should we buy or rent this equipment?", language="en")
    assert "short heading" not in prompts[-1]


def test_spurious_correction(monkeypatch):
    gate = services(monkeypatch).freshness
    d = Detection(should_trigger=True, confidence=.95, reason="correction of ASR corruption",
                  intent="fact_check", knowledge_scope="stable", source_text="Ο ΕΟΠΥΥ")
    i = Insight(session_id="test", text="Correction — transcription spelling.",
                intent=d.intent, confidence=d.confidence)
    assert not gate.validate(i,d,elapsed_seconds=1,max_age_seconds=5,source_is_current=True,repeated=False).accepted


def test_live_event(monkeypatch, tmp_path):
    from app.main import app
    from test_memory_integration import lab_client, socket
    for key in ("CONTEXT_CARDS_ENABLED", "CARD_EDITOR_ENABLED", "CLEF_ENABLED", "EXPLANATORY_CUES_ENABLED"):
        monkeypatch.setenv(key, "true")
    for key in ("TOPIC_OBSERVER_ENABLED", "QUESTION_OBSERVER_ENABLED", "KNOWLEDGE_ENABLED"):
        monkeypatch.setenv(key, "false")
    async def detect(*args, **kwargs):
        return Detection(should_trigger=True, confidence=.95, reason="central", intent="definition",
                         knowledge_scope="stable", source_text="ΑΜΚΑ", subject="ΑΜΚΑ",
                         insight="ΑΜΚΑ — Αριθμός Μητρώου Κοινωνικής Ασφάλισης.")
    async def approve(*args, **kwargs):
        return True, {}
    with lab_client(tmp_path, monkeypatch, False) as (c, token, _):
        monkeypatch.setattr(app.state.services.detector, "detect_conversation", detect)
        monkeypatch.setattr(app.state.services.insight_ollama, "clef", approve)
        with socket(c, token) as ws:
            assert ws.receive_json()["explanatory_cues"]
            ws.send_json(dict(type="transcript", event_id="turn1", text="Αναφέρθηκε ο ΑΜΚΑ.", is_final=True))
            assert ws.receive_json()["triggered"]
            card = ws.receive_json()
            assert card.get("event_id") == "turn1" and card["created_at"]
