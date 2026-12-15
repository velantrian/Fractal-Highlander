raise SystemExit("Legacy mutating script disabled pending owner-reviewed safe migration: hardcoded owner identity; owner identity must come from instance config, not a stale script")
# The former body seeded and verified one hardcoded user/person pair.
# It was removed, not merely unreachable: deleting the line above must
# not reactivate it. Identity seeding goes through core.identity with
# explicit labels from instance config.
