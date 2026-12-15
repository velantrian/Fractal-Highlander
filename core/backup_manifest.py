"""Verify a stopped-instance Neo4j backup set without treating it as a restore.

This is an integrity inventory only, not an online consistent snapshot mechanism.
The operator must stop writers and take a database-consistent backup separately.

The inventory covers every regular file and every directory under the backup
root. Only the manifest at the root itself is excluded: a file that merely
shares the manifest's name in a subdirectory is backup data and is hashed like
any other. Symlinks and special files (FIFO, socket, device) abort the
inventory instead of being silently skipped, because a skipped entry would
verify as intact after tampering or deletion. Each file's recorded byte count
is the number of bytes actually hashed, and a file that changes size or mtime
while being read aborts the inventory rather than producing a self-inconsistent
manifest. Paths that would collide on a case-insensitive or Unicode-normalising
filesystem are rejected, since such a backup cannot be restored there intact.

Manifests written before directories were recorded have no ``directories``
key; verification of those still checks every file hash and simply cannot
check the directory set. New manifests always record it. Likewise, file
entries written before permission modes were recorded have no ``mode``;
verification of those checks hashes only, while new entries also attest
the permission bits, so a backup file quietly made world-writable (or
stripped of its execute bit) no longer verifies as intact. Modification
times, ownership and extended attributes are not attested.

Traversal is descriptor-based: directories are opened relative to their
parent descriptor with ``O_NOFOLLOW`` and read through that descriptor, so
swapping a directory for a symlink mid-scan cannot redirect the inventory
outside the backup root.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import unicodedata
from pathlib import Path

MANIFEST_NAME = "fractal-backup-manifest.json"
MAX_FILE_BYTES = 50 * 1024 * 1024 * 1024
MAX_FILES = 200_000
MAX_DIRECTORIES = 200_000
MAX_MANIFEST_BYTES = 64 * 1024 * 1024
_FORMAT = "fractal-backup-inventory-v1"
_TOP_LEVEL_KEYS = {"format", "database_consistency", "restore", "directories", "files"}


def _root(directory) -> Path:
    if not isinstance(directory, (str, os.PathLike)):
        raise TypeError("backup directory must be a path")
    raw = os.fspath(directory)
    if not isinstance(raw, str):
        raise TypeError("backup directory must be a path")
    # Rebuild as a plain str so a hostile subclass cannot smuggle hooks,
    # and refuse empty/blank: Path("") resolves to the current directory,
    # which would silently inventory (or write a manifest into) whatever
    # directory the process happens to sit in.
    raw = raw.encode("utf-8", "surrogateescape").decode("utf-8", "surrogateescape")
    if not raw.strip():
        raise ValueError("backup directory must not be empty")
    root = Path(raw).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("backup directory not found")
    return root


def _is_relative_inventory_path(name) -> bool:
    """A path this inventory could have recorded: relative, POSIX, no dot parts."""
    if not isinstance(name, str) or not name:
        return False
    try:
        name.encode("utf-8")  # surrogates from non-UTF-8 names are not recordable
    except UnicodeEncodeError:
        return False
    if name.startswith("/") or name.endswith("/"):
        return False
    return all(part not in ("", ".", "..") for part in name.split("/"))


def _digest(path: Path, expected_bytes: int, dir_fd=None, name=None) -> tuple[str, int]:
    """Hash exactly the file's current bytes; abort if it grows past the limit.

    Opened no-follow from one descriptor: a file swapped for a symlink (or
    a FIFO, which ``O_NONBLOCK`` keeps from hanging the open) after the
    scan's stat is refused here instead of hashing whatever it points at.
    When the scan supplies its parent descriptor, the open is relative to
    it, so a swapped path component cannot redirect the hash outside the
    directory that was actually checked either.
    """
    h = hashlib.sha256()
    total = 0
    try:
        fd = os.open(name if dir_fd is not None else path,
                     os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0), dir_fd=dir_fd)
    except OSError:
        raise ValueError(
            f"backup file changed while being inventoried: {path!r}") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"backup file changed while being inventoried: {path!r}")
        with os.fdopen(fd, "rb") as stream:
            fd = -1  # owned by the stream now
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                total += len(block)
                if total > MAX_FILE_BYTES:
                    raise ValueError(f"backup file exceeds limit: {path!r}")
                h.update(block)
    finally:
        if fd >= 0:
            os.close(fd)
    if total != expected_bytes:
        raise ValueError(f"backup file changed while being inventoried: {path!r}")
    return h.hexdigest(), total


def _scan(root: Path) -> tuple[list, list]:
    """Return (files, directories) for everything under root except the root manifest."""
    files: list = []
    directories: list = []
    # The root manifest's own name is claimed too, so a differently-cased
    # data file cannot collide with it on a case-insensitive filesystem.
    seen_folded: dict[str, str] = {MANIFEST_NAME.casefold(): MANIFEST_NAME}

    def claim(rel: str) -> None:
        # A non-UTF-8 filename arrives as surrogates; the UTF-8 JSON
        # manifest cannot record it, so inventorying it would produce a
        # manifest that crashes on write and can never verify. Refuse
        # here, by name, instead of a raw UnicodeEncodeError later.
        try:
            rel.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(
                f"backup path is not valid UTF-8 and cannot be recorded: {rel!r}") from None
        folded = unicodedata.normalize("NFC", rel).casefold()
        other = seen_folded.setdefault(folded, rel)
        if other != rel:
            raise ValueError(
                f"backup paths collide on case-insensitive filesystems: {other!r} and {rel!r}")

    # Descriptor-based traversal: each directory is opened relative to its
    # parent's descriptor with O_NOFOLLOW and listed through that
    # descriptor. A directory swapped for a symlink after being seen (or
    # renamed away) therefore cannot redirect the scan outside the root —
    # the descriptor pins the directory that was actually checked, and a
    # swap before the open fails the no-follow open or the inode check.
    try:
        root_fd = os.open(root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                          | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        raise ValueError("backup directory changed while being inventoried") from None
    stack: list = [("", root_fd)]
    try:
        while stack:
            rel_dir, dir_fd = stack.pop()
            try:
                for name in sorted(os.listdir(dir_fd)):
                    rel = f"{rel_dir}/{name}" if rel_dir else name
                    path = root / rel
                    before = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
                    if stat.S_ISLNK(before.st_mode):
                        raise ValueError(f"backup must not contain symlinks: {path!r}")
                    if stat.S_ISDIR(before.st_mode):
                        claim(rel)
                        directories.append(rel)
                        if len(directories) > MAX_DIRECTORIES:
                            raise ValueError(
                                "backup contains too many directories to inventory")
                        try:
                            sub_fd = os.open(
                                name, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                                | getattr(os, "O_NOFOLLOW", 0), dir_fd=dir_fd)
                        except OSError:
                            raise ValueError(
                                "backup directory changed while being "
                                f"inventoried: {path!r}") from None
                        opened = os.fstat(sub_fd)
                        if (opened.st_ino, opened.st_dev) != (before.st_ino, before.st_dev):
                            os.close(sub_fd)
                            raise ValueError(
                                "backup directory changed while being "
                                f"inventoried: {path!r}")
                        stack.append((rel, sub_fd))
                        continue
                    if not stat.S_ISREG(before.st_mode):
                        raise ValueError(f"backup must not contain special files: {path!r}")
                    if rel == MANIFEST_NAME:
                        continue  # only the root manifest itself, never a same-named data file
                    claim(rel)
                    if before.st_size > MAX_FILE_BYTES:
                        raise ValueError(f"backup file exceeds limit: {path!r}")
                    digest, hashed = _digest(path, before.st_size,
                                             dir_fd=dir_fd, name=name)
                    after = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
                    if (after.st_size, after.st_mtime_ns, after.st_ino, after.st_dev) != (
                            before.st_size, before.st_mtime_ns,
                            before.st_ino, before.st_dev):
                        raise ValueError(
                            f"backup file changed while being inventoried: {path!r}")
                    files.append({"path": rel, "bytes": hashed, "sha256": digest,
                                  "mode": stat.S_IMODE(before.st_mode)})
                    if len(files) > MAX_FILES:
                        raise ValueError("backup contains too many files to inventory")
            finally:
                os.close(dir_fd)
    except BaseException:
        for _, pending_fd in stack:
            os.close(pending_fd)
        raise
    files.sort(key=lambda f: f["path"])
    directories.sort()
    return files, directories


def inventory(directory) -> dict:
    root = _root(directory)
    files, directories = _scan(root)
    if not files:
        raise ValueError("backup directory contains no backup files")
    return {"format": _FORMAT,
            "database_consistency": "NOT_VERIFIED",
            "restore": "NOT_VERIFIED",
            "directories": directories,
            "files": files}


def write_manifest(directory) -> Path:
    root = _root(directory)
    manifest = inventory(root)
    path = root / MANIFEST_NAME
    payload = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if len(payload) > MAX_MANIFEST_BYTES:
        # Never write a manifest verify_manifest would refuse to read.
        raise ValueError("backup manifest would exceed size limit")
    # Write beside the target, fsync, then hard-link into place: link() fails
    # if the manifest already exists, so creation is atomic and never
    # overwrites, and a crash cannot leave a torn manifest behind.
    tmp = root / f".{MANIFEST_NAME}.tmp-{os.getpid()}-{os.urandom(6).hex()}"
    try:
        with open(tmp, "xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise FileExistsError(path) from None
    finally:
        tmp.unlink(missing_ok=True)
    dir_fd = os.open(root, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return path


def _no_duplicate_keys(pairs):
    # json.loads keeps the last duplicate key; another reader may keep the
    # first. A manifest two parsers read differently must not verify here.
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("backup manifest contains duplicate keys")
        obj[key] = value
    return obj


def verify_manifest(directory) -> dict:
    root = _root(directory)
    path = root / MANIFEST_NAME
    # Open once, no-follow, and read bounded from that descriptor: an
    # lstat-then-read pair lets a swap/growth between the two checks
    # bypass the regular-file and size limits.
    try:
        # O_NONBLOCK so a FIFO planted as the manifest cannot hang the
        # open before the regular-file check below rejects it.
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        raise ValueError("backup manifest not found") from None
    except OSError as exc:
        raise ValueError("backup manifest is not a regular file") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("backup manifest is not a regular file")
        if info.st_size > MAX_MANIFEST_BYTES:
            raise ValueError("backup manifest exceeds size limit")
        chunks = []
        remaining = MAX_MANIFEST_BYTES + 1
        while remaining > 0:
            block = os.read(fd, min(1024 * 1024, remaining))
            if not block:
                break
            chunks.append(block)
            remaining -= len(block)
        payload = b"".join(chunks)
    finally:
        os.close(fd)
    if len(payload) > MAX_MANIFEST_BYTES:
        raise ValueError("backup manifest exceeds size limit")
    try:
        saved = json.loads(payload.decode("utf-8"),
                           object_pairs_hook=_no_duplicate_keys)
    except ValueError as exc:
        # Duplicate keys keep their own message; a JSONDecodeError, an
        # over-long integer literal and a decode failure are all simply a
        # manifest that is not valid JSON for this inventory.
        if "duplicate keys" in str(exc):
            raise
        raise ValueError("backup manifest is not valid JSON") from exc
    except RecursionError:
        # Deeply nested arrays/objects exhaust the decoder's recursion;
        # that is a malformed manifest, not a crash of the verifier.
        raise ValueError("backup manifest is not valid JSON") from None
    if not isinstance(saved, dict) or saved.get("format") != _FORMAT:
        raise ValueError("unsupported backup manifest format")
    if set(saved) - _TOP_LEVEL_KEYS:
        raise ValueError("malformed backup manifest: unknown top-level keys")
    # A manifest claiming verified consistency/restore is forged or from a
    # different tool: this inventory never establishes either.
    if saved.get("database_consistency") != "NOT_VERIFIED" or saved.get("restore") != "NOT_VERIFIED":
        raise ValueError("backup manifest claims verification this inventory cannot provide")
    expected = saved.get("files")
    if not isinstance(expected, list) or not expected:
        raise ValueError("missing backup manifest entries")
    if len(expected) > MAX_FILES:
        raise ValueError("malformed backup manifest: too many file entries")
    expected_dirs = saved.get("directories")  # absent only in legacy manifests
    if expected_dirs is not None and (
            not isinstance(expected_dirs, list)
            or len(expected_dirs) > MAX_DIRECTORIES
            or any(not _is_relative_inventory_path(d) for d in expected_dirs)
            or len(set(expected_dirs)) != len(expected_dirs)):
        raise ValueError("malformed backup manifest directories")
    expected_by_path = {}
    for entry in expected:
        # Shape first: a malformed entry (bytes as a string, a forged
        # extra field) is a broken manifest, not a "modified" file —
        # the operator must not be told the backup changed when it did not.
        # "mode" is absent only in legacy manifests (hashes still checked);
        # any other shape is malformed.
        if not isinstance(entry, dict) or set(entry) not in (
                {"path", "bytes", "sha256"}, {"path", "bytes", "sha256", "mode"}):
            raise ValueError("malformed backup manifest file entry")
        name, size, digest = entry["path"], entry["bytes"], entry["sha256"]
        if (not _is_relative_inventory_path(name) or name == MANIFEST_NAME
                or name in expected_by_path):
            raise ValueError("invalid or duplicate path in backup manifest")
        if type(size) is not int or not 0 <= size <= MAX_FILE_BYTES:
            raise ValueError("malformed backup manifest file entry")
        if "mode" in entry and (type(entry["mode"]) is not int
                                 or not 0 <= entry["mode"] <= 0o7777):
            raise ValueError("malformed backup manifest file entry")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("malformed backup manifest file entry")
        expected_by_path[name] = entry
    # Not inventory(): if every backup file was removed, that is an
    # inventory mismatch against the manifest, not "no backup files".
    actual, actual_dirs = _scan(root)
    actual_by_path = {entry["path"]: entry for entry in actual}
    # Report exactly what changed, not just that something did: the
    # operator restoring a backup needs the names, not a shrug.
    missing = sorted(expected_by_path.keys() - actual_by_path.keys())
    extra = sorted(actual_by_path.keys() - expected_by_path.keys())
    def _differs(expected_entry: dict, actual_entry: dict) -> bool:
        if (expected_entry["bytes"] != actual_entry["bytes"]
                or expected_entry["sha256"] != actual_entry["sha256"]):
            return True
        # Legacy entries carry no mode: hashes were checked, mode cannot be.
        return "mode" in expected_entry and expected_entry["mode"] != actual_entry["mode"]

    modified = sorted(
        name for name in expected_by_path.keys() & actual_by_path.keys()
        if _differs(expected_by_path[name], actual_by_path[name])
    )
    if missing or extra or modified:
        raise ValueError(
            f"backup inventory mismatch: missing={missing}, extra={extra}, modified={modified}")
    # Set comparison: the same directories in a different order are the
    # same backup; list comparison reported a mismatch with empty
    # missing/extra lists, which names nothing and misleads.
    if expected_dirs is not None and set(actual_dirs) != set(expected_dirs):
        missing_dirs = sorted(set(expected_dirs) - set(actual_dirs))
        extra_dirs = sorted(set(actual_dirs) - set(expected_dirs))
        raise ValueError(
            "backup inventory mismatch (missing or extra directories): "
            f"missing_directories={missing_dirs}, extra_directories={extra_dirs}")
    return {"status": "HASHES_VERIFIED", "files": len(actual),
            "directories": len(actual_dirs),
            "database_consistency": "NOT_VERIFIED", "restore": "NOT_VERIFIED"}
