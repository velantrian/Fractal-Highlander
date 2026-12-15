raise SystemExit("Legacy mutating script disabled pending owner-reviewed safe migration: raw whole-group deletion bypasses erasure tombstones/ledger; erased test data could resurrect")
# The former body connected with a fallback default password and
# raw-deleted fixed test groups. It was removed, not merely unreachable:
# deleting the line above must not reactivate it. Test-data removal goes
# through the erasure path so tombstones stay authoritative.
