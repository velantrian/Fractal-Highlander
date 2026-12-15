raise SystemExit("Legacy manifest ingest disabled: noncanonical ownership and cross-namespace links")
# The former body prefixed every chunk with a hardcoded developer/system
# attribution, ingested under a synthetic owner, and bridged personal and
# project scopes by matching a hardcoded person name. It was removed, not
# merely unreachable: deleting the line above must not reactivate it.
# Manifest ingest belongs in the normal knowledge pipeline with explicit
# owner, scope, and provenance.
