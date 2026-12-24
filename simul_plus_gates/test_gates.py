"""Self-contained gate tests. Run: python3 test_gates.py [n]
n = volume per check (default 500). Exit 0 only if every invariant holds."""
import sys, time, statistics
from gates import Gates

def run(n):
    g = Gates()
    texts = {i: f"document {i} alpha beta gamma delta {i*i}" for i in range(n)}
    for i, t in texts.items():
        g.register("scope", i, t)
    snap = g.snapshot()
    deleted = [i for i in range(n) if i % 5 == 0]
    for i in deleted:
        g.delete("scope", i)
    ts = []
    leak = sum(1 for i in deleted if g.admit("scope", i, texts[i])[0])
    g.rollback(snap)  # rollback attack: journal is external
    leak_after_rollback = sum(1 for i in deleted if g.admit("scope", i, texts[i])[0])
    live = [i for i in range(n) if i not in set(deleted)]
    admit_live = 0
    for i in live:
        t0 = time.perf_counter()
        ok = g.admit("scope", i, texts[i])[0]
        ts.append((time.perf_counter() - t0) * 1000)
        admit_live += ok
    spoof_reject = sum(1 for i in live if not g.admit("scope", i, texts[i] + " TAMPER")[0])
    seen_blocked = sum(1 for i in live if not g.admit("scope", i, texts[i], relied=True)[0])
    for i in live:
        g.issue_receipt("scope", i, texts[i])
    relied_ok = sum(1 for i in live if g.admit("scope", i, texts[i], relied=True)[0])
    iso_blocked = sum(1 for i in live if not g.admit("OTHER-SCOPE", i, texts[i])[0])
    unknown_blocked = sum(1 for i in range(n) if not g.admit("scope", 10**9 + i, "zxqwv")[0])
    s = sorted(ts)
    print(f"n={n} deleted={len(deleted)} leak={leak} leak_after_rollback={leak_after_rollback} "
          f"admit_live={admit_live}/{len(live)} spoof_reject={spoof_reject}/{len(live)} "
          f"seen_blocked={seen_blocked}/{len(live)} relied_ok={relied_ok}/{len(live)} "
          f"isolation_blocked={iso_blocked}/{len(live)} unknown_blocked={unknown_blocked}/{n} "
          f"admit_median_ms={statistics.median(s):.4f} admit_p95_ms={s[min(len(s)-1,int(0.95*len(s)))]:.4f}")
    assert leak == 0 and leak_after_rollback == 0
    assert admit_live == len(live) == spoof_reject == seen_blocked == relied_ok == iso_blocked
    assert unknown_blocked == n
    print("PASS")

if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 500)
