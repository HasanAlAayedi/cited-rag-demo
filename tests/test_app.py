import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app import config, documents, llm, main, rag
from app.embeddings import embed
from app.store import SAMPLE, Store


@pytest.fixture
def store():
    s = Store(embed)
    main.load_samples(s)
    return s


@pytest.fixture
def client(store, monkeypatch):
    main.app.state.store = store
    main.app.state.asked.clear()
    main.app.state.today = [None, 0]
    with TestClient(main.app) as c:
        c.get("/")
        yield c


def fake(*replies):
    replies, calls = list(replies), []

    async def stream(messages, max_tokens=None):
        calls.append(messages)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        for word in reply.split(" "):
            yield word + " "

    stream.calls = calls
    return stream


def run(store, question, stream, **kw):
    async def go():
        return [e async for e in rag.ask(store, question, "v" * 32, stream=stream, **kw)]
    return asyncio.run(go())


def test_reads_every_file_type(store):
    assert {d["name"] for d in store.documents("x")} == {
        "furniture-warranty.pdf", "returns-policy.md", "shipping-guide.md", "staff-handbook.docx"}


def test_pdf_passages_keep_their_page(store):
    top = store.search("How much does a repair visit cost after 2 years?", "x")[0]
    assert (top["name"], top["page"]) == ("furniture-warranty.pdf", 3)


def test_word_tables_are_searchable(store):
    assert "11 a.m. to 5 p.m." in store.search("Are you open on New Year's Day?", "x")[0]["text"]


def test_long_text_is_split_without_losing_words():
    text = " ".join(f"word{i}" for i in range(2000))
    parts = documents.split(text)
    assert max(map(len, parts)) <= documents.CHUNK_CHARS and " ".join(parts).split() == text.split()


def test_off_topic_question_never_reaches_the_model(store):
    stream = fake()
    events = run(store, "What is the best crypto to invest in?", stream)
    assert events[-1]["found"] is False and stream.calls == []


def test_answer_carries_checked_citations(store):
    events = run(store, "How long is the return window?", fake("You have 45 days [1]. More here [9]."))
    done = events[-1]
    assert done["cited"] == [1] and "[9]" not in done["answer"] and done["unverified"] == []


def test_invented_numbers_are_flagged(store):
    assert run(store, "How long is the return window?", fake("You have 60 days [1]."))[-1]["unverified"] == ["60"]


def test_grouped_citations_are_understood():
    assert rag.check("Yes [1, 2].", [{"name": "a", "heading": "", "text": "t"}] * 2)["cited"] == [1, 2]


def test_other_citation_styles_are_understood():
    done = rag.check("Yes【1】. Also this【2†L1-L4】 and【1, 2】.", [{"name": "a", "heading": "", "text": "t"}] * 2)
    assert done["answer"] == "Yes[1]. Also this[2] and[1][2]." and done["cited"] == [1, 2] and not done["unverified"]


def test_follow_up_is_rewritten_before_searching(store):
    stream = fake("How long do I have to return clearance items?", "14 days, for store credit [1].")
    history = [{"role": "user", "content": "How long do I have to return something?"},
               {"role": "assistant", "content": "45 days [1]."}]
    events = run(store, "and clearance?", stream, history=history)
    assert events[0]["searched"].startswith("How long") and events[0]["passages"][0]["heading"] == "Return window"


def test_model_failure_keeps_the_passages(store):
    events = run(store, "How long is the return window?", fake(llm.LLMError("busy")))
    assert [e["type"] for e in events] == ["sources", "error"] and events[0]["passages"]


def test_visitors_cannot_see_or_delete_each_others_files(store):
    doc = store.add("secret.txt", b"The vault code is 8841 and the vault is in the basement.", "a" * 32)
    assert all(p["name"] != "secret.txt" for p in store.search("What is the vault code?", "b" * 32, [doc["id"]]))
    assert doc["id"] not in [d["id"] for d in store.documents("b" * 32)]
    assert not store.delete(doc["id"], "b" * 32)
    assert store.search("What is the vault code?", "a" * 32)[0]["name"] == "secret.txt"
    assert store.delete(doc["id"], "a" * 32)


def test_samples_cannot_be_deleted(store):
    assert not store.delete(store.documents("x")[0]["id"], SAMPLE)


def test_old_uploads_are_removed(store, monkeypatch):
    store.add("old.txt", b"Some old note about penguins.", "a" * 32)
    monkeypatch.setattr(config, "UPLOAD_TTL_MINUTES", -1)
    store.purge_expired()
    assert len(store.documents("a" * 32)) == 4


def test_api_upload_ask_and_delete(client, monkeypatch):
    r = client.post("/api/documents", files={"file": ("../../notes.txt", b"The office wifi network is called Lantern.")})
    assert r.status_code == 201 and r.json()["name"] == "notes.txt"
    monkeypatch.setattr(rag.ask, "__defaults__", ((), None, fake("It is called Lantern [1].")))
    r = client.post("/api/ask", json={"question": "What is the wifi called?", "doc_ids": [r.json()["id"]]})
    events = [json.loads(line[6:]) for line in r.text.split("\n\n") if line]
    assert events[-1]["answer"] == "It is called Lantern [1]."
    doc = next(d for d in client.get("/api/documents").json()["documents"] if not d["sample"])
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204


@pytest.mark.parametrize("name,data,status", [
    ("a.exe", b"x", 422), ("a.pdf", b"not a pdf", 422), ("a.docx", b"nope", 422), ("a.txt", b"  ", 422),
    ("a.txt", b"word " * 40000, 422), ("a.txt", b"x" * (5 * 1024 * 1024), 413)])
def test_bad_uploads_are_refused(client, name, data, status):
    assert client.post("/api/documents", files={"file": (name, data)}).status_code == status


def test_question_limit(client, monkeypatch):
    monkeypatch.setattr(config, "QUESTIONS_PER_MINUTE", 0)
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 429


def test_visitor_cannot_pose_as_the_sample_owner():
    main.app.state.store = Store(embed)
    with TestClient(main.app, cookies={"visitor": "sample"}) as c:
        assert c.get("/api/documents").status_code == 400


def test_new_question_is_not_mixed_with_the_old_topic(store):
    stream = fake("I couldn't find that in these documents.")
    history = [{"role": "user", "content": "How do I make a claim?"}, {"role": "assistant", "content": "Email a photo [1]."}]
    events = run(store, "Do you price match other stores?", stream, history=history)
    assert events[0]["searched"] == "Do you price match other stores?" and len(stream.calls) == 1


def test_bad_rewrite_falls_back_to_both_questions(store):
    stream = fake("We reply within 3 business days.", "Within 3 business days [1].")
    history = [{"role": "user", "content": "How do I make a warranty claim?"}, {"role": "assistant", "content": "Email a photo [1]."}]
    events = run(store, "How fast do they reply?", stream, history=history)
    assert events[0]["searched"] == "How do I make a warranty claim? How fast do they reply?"


def test_pdf_headings_are_kept_apart_from_the_text(store):
    top = store.search("Are floor models covered?", "x")[0]
    assert top["heading"] == "Floor models" and top["page"] == 2
