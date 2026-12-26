"""ChromaDB storage plus hybrid search (meaning + exact words).

Every passage has an owner: "sample" or one visitor's id. Every read filters on it,
so one visitor can never search or list another visitor's uploads.
"""
import math
import re
import time
import uuid
from collections import Counter

import chromadb
from chromadb.config import Settings

from . import config
from .documents import make_passages

SAMPLE = "sample"
STOP = set(
    "a an and are as at be by can do does for from has have how i if in is it its me my of on or our "
    "that the their they this to was we what when where which who will with you your much many long".split()
)


def words(text):
    # Light stemming, so "returns" matches "return".
    found = re.findall(r"[a-z0-9]+", text.lower())
    return [re.sub(r"(ing|ed|es|s)$", "", w) if len(w) > 4 else w for w in found if w not in STOP]


class Store:
    def __init__(self, embed, path=None):
        self.embed = embed
        settings = Settings(anonymized_telemetry=False)
        client = chromadb.PersistentClient(str(path), settings) if path else chromadb.EphemeralClient(settings)
        name = "passages" if path else f"passages-{uuid.uuid4().hex}"
        self.passages = client.get_or_create_collection(
            name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
        )

    def add(self, filename: str, data: bytes, owner: str) -> dict:
        passages = make_passages(filename, data)
        doc_id = uuid.uuid4().hex[:12]
        vectors = self.embed([f"{p.heading}\n{p.text}" for p in passages])
        self.passages.add(
            ids=[f"{doc_id}-{i}" for i in range(len(passages))],
            documents=[p.text for p in passages],
            embeddings=vectors,
            metadatas=[
                {"doc_id": doc_id, "name": filename, "owner": owner, "page": p.page or 0,
                 "heading": p.heading, "added": time.time()}
                for p in passages
            ],
        )
        return {"id": doc_id, "name": filename, "passages": len(passages), "sample": owner == SAMPLE}

    def documents(self, visitor: str) -> list[dict]:
        docs = {}
        for meta in self.passages.get(where=self._visible(visitor), include=["metadatas"])["metadatas"]:
            doc = docs.setdefault(
                meta["doc_id"],
                {"id": meta["doc_id"], "name": meta["name"], "passages": 0, "sample": meta["owner"] == SAMPLE},
            )
            doc["passages"] += 1
        return sorted(docs.values(), key=lambda d: (d["sample"], d["name"]))

    def delete(self, doc_id: str, visitor: str) -> bool:
        where = {"$and": [{"doc_id": doc_id}, {"owner": visitor}]}
        if visitor == SAMPLE or not self.passages.get(where=where, limit=1)["ids"]:
            return False
        self.passages.delete(where=where)
        return True

    def purge_expired(self):
        cutoff = time.time() - config.UPLOAD_TTL_MINUTES * 60
        self.passages.delete(where={"$and": [{"owner": {"$ne": SAMPLE}}, {"added": {"$lt": cutoff}}]})

    @staticmethod
    def _visible(visitor, doc_ids=None):
        owner = {"owner": {"$in": [SAMPLE, visitor]}}
        return owner if doc_ids is None else {"$and": [owner, {"doc_id": {"$in": doc_ids}}]}

    def search(self, question: str, visitor: str, doc_ids: list[str] | None = None, k: int | None = None):
        """Return the best passages, or [] when nothing in the documents is close enough."""
        if doc_ids is not None and not doc_ids:
            return []
        where = self._visible(visitor, doc_ids)
        rows = self.passages.get(where=where, include=["documents", "metadatas"])
        if not rows["ids"]:
            return []
        count = min(12, len(rows["ids"]))
        near = self.passages.query(
            query_embeddings=self.embed([question]), n_results=count, where=where, include=["distances"]
        )
        similarity = {i: 1 - d for i, d in zip(near["ids"][0], near["distances"][0])}
        by_meaning = list(similarity)
        keyword = self._bm25(question, rows)
        by_words = sorted(keyword, key=keyword.get, reverse=True)[:12]
        if not similarity or max(similarity.values()) < config.MIN_SIMILARITY:
            return []
        # Reciprocal rank fusion: a passage ranked high by either method rises.
        score = Counter()
        for ranking in (by_meaning, by_words):
            for rank, passage_id in enumerate(ranking):
                score[passage_id] += 1 / (60 + rank)
        lookup = {i: (t, m) for i, t, m in zip(rows["ids"], rows["documents"], rows["metadatas"])}
        best = [i for i, _ in score.most_common(k or config.TOP_K)]
        return [
            {"id": i, "text": lookup[i][0], "name": lookup[i][1]["name"], "page": lookup[i][1]["page"] or None,
             "heading": lookup[i][1]["heading"], "similarity": round(similarity.get(i, 0.0), 3)}
            for i in best
        ]

    @staticmethod
    def _bm25(question, rows, k1=1.5, b=0.75):
        texts = [Counter(words(f'{m["heading"]} {t}')) for t, m in zip(rows["documents"], rows["metadatas"])]
        average = sum(sum(t.values()) for t in texts) / len(texts) or 1
        scores = {}
        for term in set(words(question)):
            holding = sum(1 for t in texts if term in t)
            if not holding:
                continue
            idf = math.log(1 + (len(texts) - holding + 0.5) / (holding + 0.5))
            for passage_id, t in zip(rows["ids"], texts):
                if t[term]:
                    length = 1 - b + b * sum(t.values()) / average
                    scores[passage_id] = scores.get(passage_id, 0) + idf * t[term] * (k1 + 1) / (t[term] + k1 * length)
        return scores
