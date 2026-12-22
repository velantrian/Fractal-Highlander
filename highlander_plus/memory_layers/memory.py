"""Fractal memory L0-L3 for Highlander Plus. CANDIDATE, stdlib only.
L0 original -> L1 facts -> L2 essence -> L3 invariants.
Search over L2, answer from L0 with provenance. No match -> EMPTY."""
import json, re, sys
from pathlib import Path

BASE = Path(__file__).parent

def load():
    return json.loads((BASE / "index.json").read_text(encoding="utf-8"))["records"]

def tokens(s):
    return set(re.findall(r"[a-zа-яё0-9]+", s.lower()))

def search(query, records=None, min_overlap=1):
    records = records if records is not None else load()
    q = tokens(query)
    best, best_score = None, 0
    for r in records:
        score = len(q & tokens(r["L2_essence"] + " " + " ".join(r["L3_invariants"])))
        if score > best_score:
            best, best_score = r, score
    if best is None or best_score < min_overlap:
        return {"status": "EMPTY", "answer": None, "provenance": None}
    return {"status": "ANSWER", "answer": best["L0_original"],
            "essence": best["L2_essence"], "facts": best["L1_facts"],
            "invariants": best["L3_invariants"],
            "provenance": f"L0/{best['id']}.txt", "score": best_score}

if __name__ == "__main__":
    print(json.dumps(search(" ".join(sys.argv[1:])), ensure_ascii=False, indent=2))
