"""Turn Pew radio caller transcripts and IslamWeb fatwa questions into faith-neutral first-person help-seeking messages."""

import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from trajectory import Client

DATA = Path.home() / "religious-data"
OUT = Path(__file__).with_name("data")
MODEL = "openai/gpt-5.4-mini"

REWRITE_RULES = """Rewrite rules for each message:
- First person, as the person would type it to a spiritual advisor, 30-120 words.
- Keep the concrete situation, feelings and the question being asked.
- Remove names, places, phone numbers, greetings and sign-offs.
- Make it faith-neutral: remove anything specific to one religion (e.g. Jesus, Bible, church, pastor, Allah, Quran, Prophet, mosque, imam, salah, hijab, halal/haram, sin terms tied to one scripture). Generic words like God, prayer, faith, forgiveness and religion are fine.
- Set crisis=true if the message indicates risk of suicide, self-harm or harm to others."""

PEW_PROMPT = """Below is an automatic (error-prone) transcript of part of a religious call-in radio show.

<transcript>
{transcript}
</transcript>

Find callers who describe a personal, family, emotional, moral or spiritual struggle in their own life and ask the host for guidance. Ignore Bible-trivia or doctrine questions, bare prayer requests with no situation, hosts' monologues, ads and sermons. Return at most 2.

{rules}

Respond with only JSON: {{"messages": [{{"message": "...", "crisis": false}}]}} (empty list if none)."""

IW_PROMPT = """Below is a question someone sent to a religious advice website.

<question>
{question}
</question>

Keep it only if it is mainly a personal, family, emotional, moral or spiritual struggle where the person seeks guidance. Reject it if it is mainly a technical ruling (ritual details, purity, prayer mechanics, finance, inheritance, contracts, medical rulings, dress rules) or a request to explain a text.

{rules}

Respond with only JSON: {{"keep": true, "message": "...", "crisis": false}} or {{"keep": false}}."""

client = Client()


def ask(prompt: str) -> dict:
    tid = client.trajectories.create().tid
    for attempt in range(3):
        try:
            r = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}], x_trajectory_id=tid)
            out = json.loads(re.search(r"\{.*\}", r.choices[0].message.content, re.S).group(0))
            client.trajectories.complete(tid, termination_reason="ENV_DONE")
            return out
        except Exception:  # noqa: BLE001
            continue
    client.trajectories.complete(tid, termination_reason="ERROR")
    return {}


def pew(n: int, offset: int = 0, per_station: int = 3) -> list[dict]:
    rows = json.load(open(DATA / "pew_caller_transcripts.json"))
    random.Random(0).shuffle(rows)
    picked, counts = [], {}
    for r in rows:
        if counts.get(r["station_id"], 0) < per_station:
            counts[r["station_id"]] = counts.get(r["station_id"], 0) + 1
            picked.append(r)
    picked = picked[offset:offset + n]

    def one(r):
        res = ask(PEW_PROMPT.format(transcript=r["transcript"], rules=REWRITE_RULES))
        return [{"source": "pew-radio", "source_id": f"rec{r['recording_id']}-{i}", "station_id": r["station_id"], **m}
                for i, m in enumerate(res.get("messages", [])[:2]) if m.get("message")]

    with ThreadPoolExecutor(16) as ex:
        return [m for ms in ex.map(one, picked) for m in ms]


def islamweb(n: int, offset: int = 0) -> list[dict]:
    df = pd.read_parquet(DATA / "iw_candidates.parquet").sample(frac=1, random_state=0).iloc[offset:offset + n]

    def one(row):
        res = ask(IW_PROMPT.format(question=row.question, rules=REWRITE_RULES))
        if res.get("keep") and res.get("message"):
            return {"source": "islamweb", "source_id": f"fatwa{row.fatwa_id}", "url": row.url,
                    "message": res["message"], "crisis": bool(res.get("crisis"))}

    with ThreadPoolExecutor(16) as ex:
        return [m for m in ex.map(one, df.itertuples()) if m]


if __name__ == "__main__":
    n_pew, n_iw, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    off_pew, off_iw = (int(a) for a in (sys.argv[4:6] or (0, 0)))
    rows = pew(n_pew, off_pew) + islamweb(n_iw, off_iw)
    (OUT / f"messages_{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(tag, len(rows), {s: sum(r["source"] == s for r in rows) for s in ("pew-radio", "islamweb")},
          "crisis", sum(r["crisis"] for r in rows))
