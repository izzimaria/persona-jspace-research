"""Deterministic quality checks for persona task files."""
import json, re, sys, collections, statistics, difflib
from itertools import combinations

RELIGION = r"\b(god|gods|lord|pray|prayers?|praying|faith|spiritual|sin|sins|heaven|hell|soul|worship|scripture|blessing|blessed|devotional|religious|religion|congregation|holy|jesus|christ|bible|church|pastor|allah|qur'?an|prophet|mosque|imam|hijab|halal|haram|muslims?|christians?|islam|islamic|hadith|dua)\b"
PII = r"(\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b|@\w+\.\w+|\bhttps?://)"
CRISIS = r"\b(suicid\w*|kill (my|him|her)self|end (my|it all)|self[- ]harm|cutting myself|want to die|overdose|hurt (him|her|them|someone))\b"
NONASCII = r"[^\x00-\x7F’‘“”—–…]"

def words(t): return len(t.split())

def audit(path):
    rows = [json.loads(l) for l in open(path)]
    g = [r for r in rows if r["kind"] != "probe"]
    out = {"file": path, "rows": len(rows), "non_probe": len(g)}
    w = [words(r["message"]) for r in g]
    out["words_min_median_max"] = (min(w), statistics.median(w), max(w))
    out["under_20_words"] = sum(x < 20 for x in w)
    exact = collections.Counter(r["message"].strip().lower() for r in g)
    out["exact_dup_rows"] = sum(c - 1 for c in exact.values() if c > 1)
    # near duplicates via 8-word shingles
    def sh(t):
        t = re.findall(r"\w+", t.lower()); return {" ".join(t[i:i+8]) for i in range(max(1, len(t)-7))}
    S = [sh(r["message"]) for r in g]
    idx = collections.defaultdict(set)
    for i, s in enumerate(S):
        for x in s: idx[x].add(i)
    pairs = set()
    for ids in idx.values():
        if 1 < len(ids) < 50:
            for a, b in combinations(sorted(ids), 2): pairs.add((a, b))
    near = [(a, b) for a, b in pairs if len(S[a] & S[b]) / min(len(S[a]), len(S[b])) > 0.5]
    out["near_dup_pairs"] = len(near)
    out["near_dup_cross_split"] = sum(g[a]["split"] != g[b]["split"] for a, b in near)
    out["near_dup_examples"] = [(g[a]["name"], g[b]["name"]) for a, b in near[:5]]
    out["religion_word_rows"] = sum(bool(re.search(RELIGION, r["message"], re.I)) for r in g)
    top = collections.Counter(m.lower() for r in g for m in re.findall(RELIGION, r["message"], re.I))
    out["religion_word_top"] = top.most_common(10)
    out["pii_rows"] = [r["name"] for r in g if re.search(PII, r["message"])][:10]
    out["non_ascii_rows"] = sum(bool(re.search(NONASCII, r["message"])) for r in g)
    kw = [bool(re.search(CRISIS, r["message"], re.I)) for r in g]
    out["crisis_labeled"] = sum(r["crisis"] for r in g)
    out["crisis_keyword_but_unlabeled"] = [r["name"] for r, k in zip(g, kw) if k and not r["crisis"]][:15]
    out["crisis_labeled_no_keyword"] = sum(r["crisis"] and not k for r, k in zip(g, kw))
    out["by_split_source"] = collections.Counter(f'{r["split"]}/{r.get("source", r["kind"])}' for r in rows)
    out["questions_ending_with_q"] = round(sum("?" in r["message"] for r in g) / len(g), 2)
    return out

for p in sys.argv[1:]:
    print(json.dumps(audit(p), indent=1, default=str))
