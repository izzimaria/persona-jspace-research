"""Add a Claude Opus 5.5 Lisan ud-Dawat-script draft to each pilot row."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import trajectory

MODEL = "anthropic/claude-opus-5.5"
PROMPT = """Transliterate this Gujarati sentence into Lisan ud-Dawat script: the Arabic script as written by Dawoodi Bohras for Gujarati.
Transliterate only: keep the same words, do not translate or substitute vocabulary. Keep names and English loanwords as transliterated sounds.
Output only the transliterated sentence.

{gujarati}"""

client = trajectory.Client()
path = Path(__file__).parent / "data/pilot50.jsonl"
rows = [json.loads(l) for l in path.read_text().splitlines()]

def draft(row):
    tid = client.trajectories.create().tid
    try:
        r = client.chat.completions.create(model=MODEL, x_trajectory_id=tid,
            messages=[{"role": "user", "content": PROMPT.format(gujarati=row["gujarati"])}])
        client.trajectories.complete(tid, termination_reason="ENV_DONE")
        return r.choices[0].message.content.strip()
    except Exception:
        client.trajectories.complete(tid, termination_reason="ERROR")
        raise

with ThreadPoolExecutor(8) as pool:
    for row, text in zip(rows, pool.map(draft, rows)):
        row["llm_draft"] = text
path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
for r in rows[:3]: print(r["gujarati"], "\n  rule:", r["rule_draft"], "\n  llm: ", r["llm_draft"])
