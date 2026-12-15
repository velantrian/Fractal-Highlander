raise SystemExit("Legacy mutating script disabled pending owner-reviewed safe migration")
# The former body raw-deleted every Entity/Episodic node with a null or
# empty uuid/name/content, in all scopes, bypassing erasure tombstones
# and the ledger. It was removed, not merely unreachable: deleting the
# line above must not reactivate it. A safe replacement needs a scoped
# dry-run report and deletion through the erasure path.
