"""Simul Plus external gates (Crystal-style), verified 2026-12-23.

Mechanism: live registry (scope,id)->sha256, deletion journal OUTSIDE the
snapshot (survives rollback), seen != relied (relied only with receipt hash
match), spoof reject (hash mismatch), isolation by material scope.

Status: CANDIDATE. EMPTY for foreign topics is NOT solved (8.8-75.4%),
live human paraphrase has 0 measurements. See README.md in this folder.
"""
import hashlib


def sha(text):
    return hashlib.sha256((text or "").encode()).hexdigest()


class Gates:
    """Registry snapshot can roll back; the deletion journal cannot."""

    def __init__(self):
        self.registry = {}           # (scope, id) -> sha [snapshot-able]
        self.deletion_journal = set()  # EXTERNAL, survives rollback
        self.receipts = {}           # (scope, id) -> receipt sha of relied text

    def register(self, scope, i, text):
        self.registry[(scope, i)] = sha(text)

    def delete(self, scope, i):
        self.deletion_journal.add((scope, i))
        self.registry.pop((scope, i), None)

    def snapshot(self):
        return dict(self.registry)

    def rollback(self, snap):
        self.registry = dict(snap)  # journal untouched

    def admit(self, scope, i, text, relied=False):
        key = (scope, i)
        if key in self.deletion_journal:
            return False, "deleted_journal"
        reg = self.registry.get(key)
        if reg is None:
            return False, "not_registered"
        if reg != sha(text):
            return False, "spoof_hash_mismatch"
        if relied and self.receipts.get(key) != sha(text):
            return False, "seen_not_relied"
        return True, "admit"

    def issue_receipt(self, scope, i, text):
        self.receipts[(scope, i)] = sha(text)
