"""Write the 50-pair pilot review sheet (xlsx + csv)."""
import csv, difflib, json, re, unicodedata
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

here = Path(__file__).parent
rows = [json.loads(l) for l in (here / "data/pilot50.jsonl").read_text().splitlines()]
FOLD = str.maketrans({"ه": "ہ", "ي": "ی", "ك": "ک", "ى": "ی", ".": "", "۔": "", ",": "", "،": ""})

def norm(s):
    s = "".join(ch for ch in unicodedata.normalize("NFC", s) if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s.translate(FOLD)).strip()

cols = ["id", "gujarati", "english", "rule_draft", "llm_draft", "draft_similarity", "corrected_lisan_ud_dawat", "notes"]
for r in rows:
    r["draft_similarity"] = round(difflib.SequenceMatcher(None, norm(r["rule_draft"]), norm(r["llm_draft"])).ratio(), 2)
    r["corrected_lisan_ud_dawat"] = r["notes"] = ""

wb = Workbook(); ws = wb.active; ws.title = "pilot50"
ws.append(cols)
for r in rows: ws.append([r[c] for c in cols])
for cell in ws[1]: cell.font = Font(bold=True)
for col, width in zip("ABCDEFGH", (20, 50, 50, 55, 55, 10, 55, 30)): ws.column_dimensions[col].width = width
rtl = Alignment(wrap_text=True, horizontal="right", readingOrder=2, vertical="top")
for row in ws.iter_rows(min_row=2):
    for cell in row:
        cell.alignment = rtl if cell.column_letter in "DEG" else Alignment(wrap_text=True, vertical="top")
        if cell.column_letter in "DEG": cell.font = Font(size=14)
    if row[5].value < 0.9: row[5].fill = PatternFill("solid", fgColor="FFE699")
ws.freeze_panes = "C2"

info = wb.create_sheet("instructions")
for line in [
    "For each row, write the correct Lisan ud-Dawat-script transliteration of the Gujarati in column G (copy the closer draft and fix it).",
    "Keep the same words as the Gujarati: transliterate, don't translate or swap in Arabic/Persian vocabulary.",
    "rule_draft = Aksharamukha Gujarati->Urdu rules (fully vowelled). llm_draft = Claude Opus 5.5. draft_similarity = 0-1 character agreement after ignoring vowel marks and letter variants; yellow (<0.9) = drafts differ a lot, check carefully.",
    "Please also answer in notes (any row) or in chat:",
    "1. Do you write short-vowel marks (zabar/zer/pesh) everywhere, sometimes, or never?",
    "2. Which letters: ہ or ه; ی or ي; ک or ك; ڈ/ٹ/ڑ for retroflex sounds?",
    "3. How do you write છ, ઘ, ભ, ધ (aspirated sounds) and nasal endings like -માં?",
    "4. Sentence-ending punctuation: ۔ or . ?",
    "5. Names and English words (Brisbane, PBS, Emmy): spell by sound, or keep Latin?",
    "Source: FLORES-101 dev (CC BY-SA 4.0), which also supplies the English column for step 2 (Lisan ud-Dawat -> English).",
]: info.append([line])
info.column_dimensions["A"].width = 140
wb.save(here / "lisan_pilot50.xlsx")
with open(here / "lisan_pilot50.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows({c: r[c] for c in cols} for r in rows)
v=sorted(r["draft_similarity"] for r in rows); print("median", v[len(v)//2], "min", v[0], "below0.9", sum(x<0.9 for x in v))
