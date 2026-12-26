"""Ask every question in questions.json with the configured model and score the answers.

    python -m evals.run
"""
import asyncio
import json
import time
from pathlib import Path

from app import config, main, rag
from app.embeddings import embed
from app.store import Store


async def main_():
    store = Store(embed)
    main.load_samples(store)
    rows = json.loads((Path(__file__).parent / "questions.json").read_text())
    tally = {"right source found": [], "right answer": [], "cited the right document": [], "admitted it didn't know": []}
    log, started = [], time.time()
    for row in rows:
        events = [e async for e in rag.ask(store, row["q"], "eval")]
        done = events[-1]
        if done["type"] == "error":
            raise SystemExit(f"Stopped: {done['message']}")
        names = [p["name"] for p in events[0]["passages"]]
        text = done["answer"].lower().replace("’", "'")
        if row.get("answerable", True):
            ok = done["found"] and any(a in text for a in row["any"]) \
                and not any(a in text for a in row.get("none", []))
            tally["right source found"].append(row["source"] in names)
            tally["right answer"].append(ok)
            tally["cited the right document"].append(row["source"] in [names[n - 1] for n in done["cited"]])
        else:
            ok = not done["found"] or any(a in text for a in row.get("also_ok", []))
            tally["admitted it didn't know"].append(ok)
        print("PASS" if ok else "FAIL", "|", row["q"], "->", done["answer"].replace("\n", " "), done["unverified"] or "")
        log.append({"question": row["q"], "pass": ok, **{k: done[k] for k in ("answer", "cited", "unverified")}})
    summary = {k: f"{sum(v)}/{len(v)}" for k, v in tally.items()}
    summary["seconds per question"] = round((time.time() - started) / len(rows), 1)
    print(f"\nModel: {config.LLM_MODEL}")
    for name, value in summary.items():
        print(f"  {name}: {value}")
    (Path(__file__).parent / "last_run.json").write_text(
        json.dumps({"model": config.LLM_MODEL, "summary": summary, "answers": log}, indent=1))


asyncio.run(main_())
