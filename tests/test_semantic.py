from app.knowledge import MarkdownKnowledgeBase


async def test_cross_language_source(tmp_path):
    async def vectors(texts):
        return [
            [1.0, 0.0] if "price" in t or "τιμή" in t else [0.0, 1.0] for t in texts
        ]

    (tmp_path / "a.md").write_text("# Transcript\n\nThe price was discussed.")
    (tmp_path / "b.md").write_text("Read the menu.")
    k = MarkdownKnowledgeBase(str(tmp_path))
    assert not await k.search("τιμή")
    from app.semantic import SemanticKnowledge

    m = SemanticKnowledge(str(tmp_path), embed=vectors)
    results = await m.search("τιμή")
    assert [r.source for r in results] == ["a.md"]
    assert "price" in results[0].content and results[0].heading == "Transcript"


async def test_unavailable_never_leaks_old_result(tmp_path):
    from app.semantic import SemanticKnowledge

    async def down(texts):
        raise ValueError("model changed")

    (tmp_path / "old.md").write_text("Meeting about budget")
    m = SemanticKnowledge(str(tmp_path), embed=down)
    assert await m.search("budget") == ()
    assert m.last_error == "ValueError"


async def test_refresh_and_abstention(tmp_path):
    from app.semantic import SemanticKnowledge

    async def vectors(texts):
        return [[1.0, 0.0] if "price" in t else [0.0, 1.0] for t in texts]

    path = tmp_path / "note.md"
    path.write_text("price today")
    m = SemanticKnowledge(str(tmp_path), embed=vectors)
    assert not await m.search("weather")
    assert (await m.search("price"))[0].content == "price today"
    path.write_text("weather tomorrow")
    await m.refresh(force=True)
    assert not await m.search("price")
    assert not any("price" in key for key in m._vectors)


async def test_tied_unrelated_sources_silent(tmp_path):
    from app.semantic import SemanticKnowledge

    async def vectors(texts):
        return [[1.0, 0.0] if "query:" not in t else [0.5, 0.866] for t in texts]

    (tmp_path / "a.md").write_text("first topic")
    (tmp_path / "b.md").write_text("second topic")
    m = SemanticKnowledge(str(tmp_path), embed=vectors, minimum=0.45, margin=0.02)
    assert await m.search("which topic?") == ()


async def test_optional_bilingual_terms(tmp_path):
    from app.semantic import SemanticKnowledge

    async def vectors(texts):
        return [[1.0, 0.0] if "concert" in t else [0.0, 1.0] for t in texts]

    (tmp_path / "a.md").write_text("We booked concert tickets.")
    m = SemanticKnowledge(str(tmp_path), embed=vectors, aliases={"συναυλια": "concert"})
    assert (await m.search("Πότε είναι η συναυλία;"))[0].source == "a.md"
    assert not await m.search("άσχετο")
