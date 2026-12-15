raise SystemExit("Legacy mutating script disabled pending owner-reviewed safe migration: raw-driver whole-graph write with import-time driver and default password; no confirm/scope")
# The former body rewrote a normalised name on every Entity in every
# scope. It was removed, not merely unreachable: deleting the line above
# must not reactivate it. A safe replacement is scoped, dry-run first,
# and leaves erased/quarantined nodes untouched.
