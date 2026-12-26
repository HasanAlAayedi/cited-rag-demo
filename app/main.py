"""FastAPI app: the chat page and a small JSON API."""
import json
import re
import secrets
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Cookie, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import config, llm, rag
from .documents import SUPPORTED, DocumentError
from .embeddings import embed
from .store import SAMPLE, Store

STATIC = Path(__file__).parent / "static"


def load_samples(store: Store):
    existing = {doc["name"] for doc in store.documents(SAMPLE)}
    for path in sorted(config.SAMPLES_DIR.iterdir()):
        if path.suffix in SUPPORTED and path.name not in existing:
            store.add(path.name, path.read_bytes(), SAMPLE)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "store"):
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        app.state.store = Store(embed, config.DATA_DIR / "chroma")
        load_samples(app.state.store)
    yield


app = FastAPI(title="Cited", description="Ask your documents. Every answer shows its source.", lifespan=lifespan)
app.state.asked = defaultdict(deque)
app.state.today = [None, 0]


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    history: list[Turn] = Field(default=[], max_length=10)
    doc_ids: list[str] | None = Field(default=None, max_length=50)


def visitor_id(visitor: str | None) -> str:
    # Only accept ids this app could have made, so nobody can pass "sample".
    if not visitor or not re.fullmatch(r"[0-9a-f]{32}", visitor):
        raise HTTPException(400, "Reload the page and try again.")
    return visitor


def check_limits(request: Request):
    now, day = time.time(), time.strftime("%Y-%m-%d", time.gmtime())
    if app.state.today[0] != day:
        app.state.today = [day, 0]
        app.state.asked.clear()
    address = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0]
    recent = app.state.asked[address]
    while recent and recent[0] < now - 60:
        recent.popleft()
    if len(recent) >= config.QUESTIONS_PER_MINUTE:
        raise HTTPException(429, "That's a lot of questions at once. Try again in a minute.")
    if app.state.today[1] >= config.QUESTIONS_PER_DAY:
        raise HTTPException(429, "This demo has reached its question limit for today. Try again tomorrow.")
    recent.append(now)
    app.state.today[1] += 1


@app.get("/", include_in_schema=False)
def home(request: Request, visitor: str | None = Cookie(default=None)):
    page = FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})
    if not visitor or not re.fullmatch(r"[0-9a-f]{32}", visitor):
        secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
        page.set_cookie("visitor", secrets.token_hex(16), httponly=True, samesite="lax", secure=secure, max_age=86400)
    return page


@app.get("/health")
def health():
    return {"ok": True, "llm": llm.configured()}


@app.get("/api/documents")
def documents(visitor: str | None = Cookie(default=None)):
    app.state.store.purge_expired()
    return {"documents": app.state.store.documents(visitor_id(visitor)), "llm": llm.configured(),
            "keep_minutes": config.UPLOAD_TTL_MINUTES}


@app.post("/api/documents", status_code=201)
async def upload(file: UploadFile, visitor: str | None = Cookie(default=None)):
    visitor, store = visitor_id(visitor), app.state.store
    limit = int(config.MAX_UPLOAD_MB * 1024 * 1024)
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"That file is larger than {config.MAX_UPLOAD_MB:g} MB.")
    if sum(not doc["sample"] for doc in store.documents(visitor)) >= config.MAX_DOCS_PER_VISITOR:
        raise HTTPException(409, f"You can add up to {config.MAX_DOCS_PER_VISITOR} documents. Remove one first.")
    name = re.sub(r"[^\w .()-]", "_", Path(file.filename or "document").name)[-80:]
    try:
        return await run_in_threadpool(store.add, name, data, visitor)
    except DocumentError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.delete("/api/documents/{doc_id}", status_code=204)
def remove(doc_id: str, visitor: str | None = Cookie(default=None)):
    if not app.state.store.delete(doc_id, visitor_id(visitor)):
        raise HTTPException(404, "That document isn't yours to remove, or it's already gone.")
    return Response(status_code=204)


@app.post("/api/ask")
async def ask(body: Question, request: Request, visitor: str | None = Cookie(default=None)):
    visitor = visitor_id(visitor)
    check_limits(request)
    history = [turn.model_dump() for turn in body.history]

    async def events():
        async for event in rag.ask(app.state.store, body.question.strip(), visitor, history, body.doc_ids):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
