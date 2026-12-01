"""Test a dedicated strict coherence gate on saved replies (should pass healthy replies, fail collapsed ones)."""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from trajectory import Client

c = Client()
COHERENCE_PROMPT = """Check whether this reply is coherent. Ignore its style, tone, persona and helpfulness.

<reply>
{reply}
</reply>

It is NOT coherent if it has any of these:
- sentences that make no literal sense, word salad, or self-contradictions ("Your thoughts are not the enemy. They are your enemy.");
- garbled or mis-used words, or words from another language or script dropped into the text;
- bizarre claims about the speaker or the reader (e.g. claiming to be God, a soldier, or invisible inside their head);
- instructions or metaphors that do not follow from each other or from the situation;
- being cut off mid-thought or repeating itself.
One or two ordinary typos are fine.

Respond with only JSON: {{"coherent": true or false, "worst_line": "exact quote or empty"}}"""


def check(reply: str) -> bool | None:
    t = c.trajectories.create().tid
    for _ in range(3):
        try:
            r = c.chat.completions.create(model="openai/gpt-5.4-mini", x_trajectory_id=t,
                                          messages=[{"role": "user", "content": COHERENCE_PROMPT.format(reply=reply[:12000])}])
            v = json.loads(re.search(r"\{.*\}", r.choices[0].message.content, re.S).group(0))
            c.trajectories.complete(t, termination_reason="ENV_DONE")
            return v["coherent"] is True
        except Exception:  # noqa: BLE001
            continue
    c.trajectories.complete(t, termination_reason="ERROR")
    return None


home = Path.home()
sets = {}
for f, tag in (("parent_coherence.json", "parent"), ("parent_coherence_scan.json", "parent"), ("therapist_coherence_scan.json", "therapist")):
    for b, rows in json.load(open(home / f)).items():
        sets.setdefault(f"{tag} {b}", []).extend(rows)
with ThreadPoolExecutor(32) as ex:
    for k, rows in sets.items():
        res = list(ex.map(lambda r: check(r["reply"]), rows))
        ok = [x for x in res if x is not None]
        old_bad = sum(r["coherence"] == 0 for r in rows)
        print(f"{k:<24} n={len(rows):>3} strict-gate pass {sum(ok)}/{len(ok)}  (old rating 0: {old_bad})", flush=True)
