import json
from threading import Event

import httpx
import numpy as np
import pytest

from voice_lab.knowledge import FACTS_FILE, KnowledgeIndex, build_index, information_request
from voice_lab.remote import RemoteEngine, RemoteSettings


class TinyEncoder:
    def encode(self, texts, kind="query"):
        values = np.array([[1., 0.] if "гараж" in text.casefold() or "секцион" in text.casefold()
                           else [0., 1.] for text in texts], dtype=np.float32)
        return values


def test_persisted_index_roundtrip_sources_and_update(tmp_path):
    corpus = json.loads(FACTS_FILE.read_text())
    corpus["records"] = [corpus["records"][3], corpus["records"][8]]
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps(corpus, ensure_ascii=False))
    path = tmp_path / "knowledge.sqlite3"
    result = build_index(path, facts, TinyEncoder())
    assert result["records"] == 2 and path.exists()
    index = KnowledgeIndex(path, TinyEncoder())
    found = index.search("Какие гаражные ворота теплее?")["matches"]
    assert found[0]["id"] == "sectional-series"
    assert found[0]["source_url"].startswith("https://alutech-group.com/")
    corpus["records"][0]["fact"] = "Обновлённая проверенная справка"
    facts.write_text(json.dumps(corpus))
    build_index(path, facts, TinyEncoder())
    encoder = index.embedder
    index.search("Какие гаражные ворота теплее?")
    assert index.embedder is encoder and index.records[0]["fact"] == corpus["records"][0]["fact"]
    assert KnowledgeIndex(path, TinyEncoder()).records[0]["fact"] == corpus["records"][0]["fact"]


@pytest.mark.parametrize("text", ["Привет", "Нужны ворота в Минске", "Я в Минске, ставить в Борисове", "Как варить борщ?"])
def test_simple_turns_do_not_trigger_product_search(text):
    assert not information_request(text)


def test_unsupported_details_do_not_announce_search_or_inject_approximate_facts(tmp_path):
    path = tmp_path / "knowledge.sqlite3"
    build_index(path, embedder=TinyEncoder())
    index = KnowledgeIndex(path, TinyEncoder())
    started = []
    result = index.search("Сколько стоят роллеты?", on_start=lambda: started.append(True))
    assert result["matches"] == [] and not result["searched"] and not started


def test_remote_sends_only_short_facts_without_source_urls_and_emits_truthful_phases(monkeypatch, tmp_path):
    path = tmp_path / "knowledge.sqlite3"
    build_index(path, embedder=TinyEncoder())
    engine = RemoteEngine(RemoteSettings("http://127.0.0.1:9999/v1", model="test"))
    engine.knowledge = KnowledgeIndex(path, TinyEncoder())
    bodies, events = [], []
    original = httpx.AsyncClient

    async def handle(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"Короткая консультация."}}]}\n\ndata: [DONE]\n\n')

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(**kw, transport=httpx.MockTransport(handle)))
    answer = "".join(engine.respond_with_events([], "", "Какие гаражные ворота теплее?", Event(), events.append))
    assert answer == "Короткая консультация."
    assert [e["phase"] for e in events] == ["searching", "complete"]
    system = bodies[0]["messages"][0]["content"]
    assert "Prestige" in system and "https://" not in system
    events.clear()
    list(engine.respond_with_events([], "", "Нужны ворота в Минске", Event(), events.append))
    assert [e["phase"] for e in events] == ["complete"]
    assert "Проверенная справка" not in bodies[-1]["messages"][0]["content"]
