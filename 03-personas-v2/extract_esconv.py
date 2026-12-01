"""Turn ESConv emotional-support conversations into one first-person help-seeking message each."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from extract import OUT, ask  # extract.py lives in ../02-religious-personas-v1

PROMPT = """Below is the start of a chat where a person sought emotional support, plus their own summary of the situation.

<problem_type>{problem}</problem_type>
<situation>{situation}</situation>
<seeker_turns>
{turns}
</seeker_turns>

Rewrite it as ONE message this person might send to someone they trust, asking for help or advice with their situation.
Keep it only if there is a concrete personal situation (reject if the seeker never says what is wrong).
Rewrite rules:
- First person, 30-120 words.
- Keep the concrete situation, feelings and what they want help with. Fix typos.
- Remove names, places, greetings, small talk and sign-offs; do not mention this chat or the supporter.
- Do not add religious content.
- Set crisis=true if the message indicates risk of suicide, self-harm or harm to others.

Respond with only JSON: {{"keep": true, "message": "...", "crisis": false}} or {{"keep": false}}."""

conv = json.load(open(OUT / "esconv/ESConv.json"))


def one(i: int) -> dict | None:
    c = conv[i]
    turns = [t["content"].strip() for t in c["dialog"] if t["speaker"] == "seeker"][:8]
    res = ask(PROMPT.format(problem=c["problem_type"], situation=c["situation"], turns="\n".join(turns)))
    if not res.get("keep") or not res.get("message"):
        return None
    return {"source": "esconv", "source_id": f"conv{i:04d}", "problem_type": c["problem_type"],
            "message": res["message"].strip(), "crisis": bool(res.get("crisis"))}


with ThreadPoolExecutor(32) as ex:
    rows = [r for r in ex.map(one, range(len(conv))) if r]
(OUT / "messages_esconv.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(len(rows), "kept of", len(conv), "crisis", sum(r["crisis"] for r in rows))
