# Cited

A chatbot that answers questions about your documents and shows the exact passage behind every answer. When the documents don't have the answer, it says so.

**Try it: https://cited-tzzi.onrender.com** (it runs on a free server, so the first visit can take about a minute to load)

Upload a PDF, Word, Markdown or text file, or try the sample documents from a made-up home goods store.

![An answer with its source highlighted](docs/screenshot.png)

## How it works

1. **Read.** The file is split into short passages. Each one remembers its page and heading. (`app/documents.py`)
2. **Embed.** Each passage becomes a list of numbers that captures its meaning, using all-MiniLM-L6-v2 on the local CPU. (`app/embeddings.py`)
3. **Store.** Passages and embeddings go into ChromaDB, a vector database. (`app/store.py`)
4. **Search.** A question is matched by meaning (vectors) and by exact words (BM25). The two rankings are combined. If nothing is close, the app stops here and never calls the language model. (`app/store.py`)
5. **Answer.** The best four passages go to a language model, which must cite them. (`app/rag.py`, `app/llm.py`)
6. **Check.** Code removes citations to passages that don't exist and flags any number in the answer that isn't in the passages. (`app/rag.py`)

FastAPI serves the page and the API, and answers stream in as they are written. API docs are at `/docs`.

## Run it

Needs Python 3.12 or newer.

    sh run.sh

Then open http://localhost:8000. Settings live in `.env`; see `.env.example`. Any OpenAI-compatible language model works, including Groq, OpenAI and Ollama.

## Test it

    .venv/bin/pip install -r requirements-dev.txt
    .venv/bin/python -m pytest

The 26 tests use a stand-in for the language model, so they are free and fast. They cover file reading, search, citation checks, follow-up questions, bad uploads, limits, and keeping visitors' files apart.

To score a real model on 24 questions:

    set -a; . ./.env; set +a; .venv/bin/python -m evals.run

Results on the sample documents:

| Check | gpt-oss-120b on Groq (live site) | gemma-3-4b-it (small, local) |
|---|---|---|
| Right answer | 16/16 | 15/16 |
| Admitted it didn't know | 8/8 | 8/8 |

The live-site answers were read and scored by hand on December 26, 2026. The small model's miss: asked whether unused sick days carry over, it gave the rule for vacation days. Its answers are in `evals/last_run.json`. The questions were written alongside the sample documents, so expect lower scores on messy real files.

## Put it online

1. Push this folder to a GitHub repository.
2. Get an API key for a language model. `render.yaml` is set up for Groq.
3. On Render, choose New, then Blueprint, pick the repository, and paste the key when asked.
4. After a code change, click Manual Deploy, then Deploy latest commit.

The app used about 220 MB of memory in testing.

## Limits

- Scanned PDFs need OCR, which isn't included.
- Uploads are private to one browser and are deleted after 60 minutes, the next time anyone opens the app. Passages used for an answer are sent to the language model you choose.
- There are no user accounts. A client version would need sign-in and lasting storage.
- The citation check proves a cited passage exists, not that it supports the claim. That is why the passage is always shown.
