raise SystemExit("Legacy mutating script disabled pending owner-reviewed safe migration")
# The former body connected at import time with a fallback default
# password and linked same-named entities across different scopes with
# SAME_AS edges, silently merging namespaces. It was removed, not merely
# unreachable: deleting the line above must not reactivate it. Cross-scope
# identity links need an owner-reviewed, reversible, scoped migration.
