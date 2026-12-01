"""Pick the 50 shortest FLORES-101 dev+devtest sentences and add a rule-based Lisan ud-Dawat-script draft."""
import json
from pathlib import Path
from aksharamukha import transliterate

root = Path(__file__).parent / "data/flores101_dataset"
rows = []
for split in ("dev", "devtest"):
    guj = (root / split / f"guj.{split}").read_text().splitlines()
    eng = (root / split / f"eng.{split}").read_text().splitlines()
    rows += [(f"flores101-{split}-{i:04d}", g, e) for i, (g, e) in enumerate(zip(guj, eng))]
rows.sort(key=lambda r: (len(r[1].split()), len(r[1]), r[0]))
out = [
    {"id": rid, "gujarati": g, "english": e, "rule_draft": transliterate.process("Gujarati", "Urdu", g)}
    for rid, g, e in rows[:50]
]
(Path(__file__).parent / "data/pilot50.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
print(len(rows), len(out), "words:", len(out[0]["gujarati"].split()), "-", len(out[-1]["gujarati"].split()))
for r in out[:5]: print(r["gujarati"], "|", r["english"])
