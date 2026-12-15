raise SystemExit("Legacy mutating script disabled pending owner-reviewed safe migration")
# The former body attributed every orphan episode to one hardcoded user
# across all scopes. It was removed, not merely unreachable: deleting the
# line above must not reactivate it. A safe replacement needs the owner id
# from instance config, an explicit scope, a dry-run count, and erasure
# visibility checks before any authorship edge is written.
