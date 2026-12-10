"""Small persisted vector index; all encoding and similarity search are local."""
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time

import numpy as np

from .config import ROOT

MODEL_REPO = "Xenova/multilingual-e5-small"
MODEL_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
MODEL_DIR = ROOT / ".models/embedding-e5-small"
FACTS_FILE = ROOT / "data/alutech_facts.json"
INDEX_FILE = ROOT / ".cache/knowledge/alutech.sqlite3"


class LocalEmbedder:
    def __init__(self, directory=MODEL_DIR):
        from tokenizers import Tokenizer
        import onnxruntime as ort
        ort.disable_telemetry_events()
        directory = Path(directory)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=192)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory / "onnx/model_quantized.onnx"), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        self.inputs = {x.name for x in self.session.get_inputs()}

    def encode(self, texts, kind="query"):
        batch = self.tokenizer.encode_batch([f"{kind}: {text[:6000]}" for text in texts])
        feed = {"input_ids": np.array([x.ids for x in batch], dtype=np.int64),
                "attention_mask": np.array([x.attention_mask for x in batch], dtype=np.int64)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
        hidden = self.session.run(None, feed)[0]
        mask = feed["attention_mask"][..., None]
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
        return (pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def build_index(path=INDEX_FILE, facts_file=FACTS_FILE, embedder=None):
    raw = Path(facts_file).read_bytes()
    facts = json.loads(raw)
    records = facts["records"]
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Knowledge records must have unique IDs")
    for record in records:
        if not record["source_url"].startswith(("https://alutech.by/", "https://alutech-group.com/")):
            raise ValueError("Knowledge record needs an official source")
    embedder = embedder or LocalEmbedder()
    # Encode the concise search description; long caveats dilute the product topic.
    texts = [r["title"] + ". " + r.get("search", r["fact"]) for r in records]
    vectors = np.concatenate([embedder.encode(texts[i:i+4], "passage") for i in range(0, len(texts), 4)])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".building")
    temporary.unlink(missing_ok=True)
    with sqlite3.connect(temporary) as db:
        db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE facts(id TEXT PRIMARY KEY, record TEXT NOT NULL, vector BLOB NOT NULL)")
        metadata = {"schema": 1, "model": MODEL_REPO, "revision": MODEL_REVISION,
                    "facts_sha256": hashlib.sha256(raw).hexdigest(), "dimensions": int(vectors.shape[1]),
                    "verified_at": facts["verified_at"]}
        db.executemany("INSERT INTO metadata VALUES (?, ?)", [(k, json.dumps(v)) for k, v in metadata.items()])
        db.executemany("INSERT INTO facts VALUES (?, ?, ?)", [(r["id"], json.dumps(r, ensure_ascii=False), v.tobytes()) for r, v in zip(records, vectors)])
    temporary.replace(path)
    return metadata | {"records": len(records)}


def information_request(text):
    """Skip greetings, address collection and bare orders; retain natural constraints."""
    value = text.casefold()
    domain = re.search(r"ворот|роллет|рольстав|рулон|распаш|откат|гараж|створк|привод|мотор|автоматик|про[её]м|замер|потол|труб|въезд|забор|оград|окн|коммуникац|отаплив|теплее|теплоизоляц|жарко|престиж|prestige|security|секьюрити|levigato|левигато|trend|тренд|алютех|alutech|калит|заполн|сэндвич|пергол|навес|солнцезащит|zip|зип|шлагбаум|панорам|доклевеллер|докшелтер|перегруз|погрузчик|proplus|protrend|проплюс|автомой|roteo|ротео|ambo|амбо", value)
    inquiry = re.search(r"\b(как\w*|како\w*|чем|почему|что|зачем|можно|подойд\w*|посовет\w*|расскаж\w*|выбрат\w*|разниц\w*|отлич\w*|помог\w*|сколько|цена|стоим\w*|срок\w*|гарант\w*)\b|[?]|труб|потол|коммуникац|отаплив|теплее|теплый|тёплый|холод|жарко|нет места|мало места|тесн|престиж|prestige|security|секьюрити|levigato|левигато|trend|тренд", value)
    return bool(domain and inquiry)


class KnowledgeIndex:
    def __init__(self, path=INDEX_FILE, embedder=None):
        self.path = Path(path)
        self._refresh()
        self.embedder = embedder or LocalEmbedder()
        self.embedder.encode(["гаражные ворота"])

    def _refresh(self):
        stamp = (self.path.stat().st_mtime_ns, self.path.stat().st_size)
        if stamp == getattr(self, "stamp", None):
            return
        with sqlite3.connect(f"file:{self.path}?mode=ro", uri=True) as db:
            metadata = {k: json.loads(v) for k, v in db.execute("SELECT key,value FROM metadata")}
            rows = list(db.execute("SELECT record,vector FROM facts ORDER BY id"))
        if metadata["revision"] != MODEL_REVISION:
            raise ValueError("Rebuild index for the configured embedding model")
        records = [json.loads(record) for record, _ in rows]
        vectors = np.stack([np.frombuffer(vector, dtype=np.float32) for _, vector in rows])
        if vectors.shape[1] != metadata["dimensions"] or not np.isfinite(vectors).all():
            raise ValueError("Invalid persisted knowledge vectors")
        self.metadata, self.records, self.vectors, self.stamp = metadata, records, vectors, stamp

    def search(self, text, limit=1, threshold=0.82, gate=True, on_start=None):
        started = time.perf_counter()
        if gate and not information_request(text):
            return {"matches": [], "search_ms": 0, "searched": False}
        if re.search(r"цен|стоим|поч[её]м|сколько.*(сто[ия]т|рубл)|налич|акци|скидк|срок|гаранти|за\s+\d+", text.casefold()):
            return {"matches": [], "search_ms": 0, "searched": False, "reason": "not_covered"}
        if on_start:
            on_start()
        self._refresh()
        vector = self.embedder.encode([text])[0]
        scores = self.vectors @ vector
        # Small topic anchors disambiguate closely related product embeddings.
        # Ranking remains dense similarity; a keyword alone cannot pass threshold.
        anchors = {
            "garage-opening": r"чем.*рулон|отлич.*рулон|куда.*полотно",
            "ceiling-obstacles": r"труб|коммуникац|балк|занят.*потол",
            "sectional-series": r"тепл|отаплив|престиж|prestige|тренд|trend",
            "window-sun": r"жар|солн|перегрев",
            "drive-types": r"мотор|автоматиз|уже.*ворот|стар.*ворот",
            "levigato": r"левигато|levigato|привод.*секцион",
            "sliding-space": r"откат|раздвиж",
            "swing-space": r"распаш|распах",
            "swing-direction": r"наружу|внутрь|направлен",
            "window-measure": r"замер|мерк|измер|помер",
            "window-hidden-box": r"скрыт.*короб|ремонт|построен|ниша",
            "window-series": r"security|секьюрити|рольстав.*защит|роллет.*защит",
        }
        ranked = scores.copy()
        value = text.casefold()
        preferred = None
        if re.search(r"\b(roteo|ротео|ambo|амбо|rdc|levigato|левигато)\b", value):
            preferred = {"automation"}
        elif re.search(r"доклевеллер|докшелтер|перегруз|погрузчик|рамп", value):
            preferred = {"loading"}
        elif re.search(r"пергол|навес|террас|zip|зип|тросов|тканев.*солн", value):
            preferred = {"sun"}
        elif re.search(r"шлагбаум|парковк|паркинг", value):
            preferred = {"barrier"}
        elif re.search(r"панорам|стеклян.*ворот|автосалон", value):
            preferred = {"panoramic"}
        elif re.search(r"автомой|промышлен|производств|proplus|protrend|проплюс", value):
            preferred = {"industrial"}
        elif re.search(r"окн|рольстав", value):
            preferred = {"window"}
        elif re.search(r"гараж|секцион", value):
            preferred = {"garage", "automation"} if re.search(r"мотор|привод|автомат", value) else {"garage"}
        elif re.search(r"откат|распаш|въезд|калит|забор", value):
            preferred = {"entrance", "automation"} if re.search(r"мотор|привод|автомат|телефон", value) else {"entrance"}
        for i, record in enumerate(self.records):
            if re.search(anchors.get(record["id"], r"(?!)"), text.casefold()):
                ranked[i] += 0.05
            terms = record.get("keywords", [])
            ranked[i] += min(0.06, 0.025 * sum(term in value for term in terms))
            if preferred and record.get("family") and record["family"] not in preferred:
                ranked[i] -= 0.09
            if re.search(r"гараж|ворот", text.casefold()) and record["id"].startswith("window-"):
                ranked[i] -= 0.06
            if re.search(r"окн|рольстав", text.casefold()) and record["id"] in ("sectional-series", "roller-series", "garage-opening", "ceiling-obstacles"):
                ranked[i] -= 0.06
        order = np.argsort(-ranked)[:limit]
        matches = [self.records[int(i)] | {"score": round(float(scores[i]), 4)} for i in order
                   if scores[i] >= threshold and ranked[i] >= ranked[order[0]] - 0.035]
        return {"matches": matches, "search_ms": round((time.perf_counter() - started) * 1000, 2), "searched": True,
                "top_score": round(float(scores[order[0]]), 4)}
