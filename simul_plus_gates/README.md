# Simul Plus + external gates — verified part, 2026-12-23

Status: **CANDIDATE · HOLD production.** Merged by Velan's word 2026-12-23:
only what is proven 100.0% inside the checked sets; the rest is stated
honestly as not solved below. Existing Fractal-Highlander code untouched.

## ✅ Proven 100.0% inside checked sets
- Deleted-content leak: 45–98/100 → **0/100** on 4 materials
  (Monte Cristo, Britannica, live dialogues, invariants-big),
  after rollback **0/100** (deletion journal lives outside the snapshot).
- Spoof rejected **200/200 ×4**, seen≠relied **200/200 ×4**,
  scope isolation **200/200 ×4**.
- Neighbour after deletion: **0** in all 30 runs of the large tests,
  146 229 queries, 3 runs on different large volumes.
- Unknown-token EMPTY: **100.0% ×30** (fabricated tokens only).
- Gate check speed at 100 000 registry entries: median 0.0014 ms, p95 0.0016 ms.

## ❌ NOT solved — honest HOLD, do not claim otherwise
- **EMPTY for foreign topics: 8.8–75.4% — NOT solved (P0).**
- Live human paraphrase: **0 measurements.**
- Exact search, core/Doroga/Askrit RU: **78.4–80.1%**, causes not yet classified.

Queries in the corpus tests were built from the documents (mechanism test,
not blind semantics). Next gate: blind human test, paraphrase ≥75.0%,
accepted accuracy ≥98.0%, deleted leak 0 observed.

## Files
- `gates.py` — the gate mechanism (registry, deletion journal, receipts).
- `test_gates.py` — self-contained invariant tests: `python3 test_gates.py [n]`.
