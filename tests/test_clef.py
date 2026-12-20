import httpx
import pytest
from app.clef import evaluate, QUESTIONS


@pytest.mark.parametrize("mode,expected", [("good", True), ("duplicate", False),
    ("missing", None), ("busy", None), ("invalid", None), ("slow", None)])
async def test_clef(mode, expected):
    def respond(request):
        assert request.url.path == "/v1/systemone"
        if mode == "slow":
            raise httpx.ReadTimeout("test")
        answers = {k: {"type": "noul", "noul": 0.96} for k in QUESTIONS}
        if mode == "duplicate":
            answers["novel"]["noul"] = 0.1
        if mode == "invalid":
            answers["natural"]["noul"] = True
        if mode == "missing":
            answers.pop("useful")
        return httpx.Response(429 if mode == "busy" else 200,
                              json={"model": "clef-2", "answers": answers})
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond),
                                 base_url=httpx.URL(scheme="http", host="test")) as client:
        verdict, _ = await evaluate(client, "speech", [], "card")
        assert verdict is expected
