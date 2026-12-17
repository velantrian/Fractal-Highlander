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
check the directory set. New manifests always record it. Stripping those
keys from a new manifest (downgrade) cannot be distinguished from a legacy
manifest, so verification never reports it as full attestation: the result
carries ``attestation_level`` ("full" only when every check was performed,
else "partial"), a per-check ``mode_checks`` map and ``warnings`` naming
each check that was not performed, so a chmod or an extra empty directory
hidden by the downgrade is at least visible as an unchecked area.
Likewise, file
entries written before permission modes were recorded have no ``mode``;
verification of those checks hashes only, while new entries also attest
the permission bits, so a backup file quietly made world-writable (or
stripped of its execute bit) no longer verifies as intact. The same
applies to directories: new manifests record ``directory_modes`` and
``root_mode``, and ``manifest_mode`` attests the manifest file itself
(written owner-only), so a directory quietly made world-writable --
which would let anyone swap the files inside it -- no longer verifies
either. Manifests written before those keys existed simply cannot
attest them. Modification times, ownership and extended attributes
are not attested.

Traversal is descriptor-based: directories are opened relative to their
parent descriptor with ``O_NOFOLLOW`` and read through that descriptor, so
swapping a directory for a symlink mid-scan cannot redirect the inventory
outside the backup root. The root itself is pinned by descriptor for the
whole operation, including the manifest read and write, for the same
reason. Collision detection folds NFKC, case, backslash separators,
Windows trailing dots/spaces, invisible format characters, NTFS
alternate-data-stream colons, reserved device names, Windows-illegal
characters, control whitespace and cross-/same-script homoglyph
skeletons (Cyrillic/Greek/Armenian/Coptic/Cherokee/palochka letter
twins, l/I/1, O/0), so twin paths
that cannot coexist on restore are refused instead of attested.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import unicodedata
from pathlib import Path, PosixPath, WindowsPath

from core.text_utils import (IDENTIFIER_BACKSLASH_LOOKALIKES,
                             IDENTIFIER_COLON_LOOKALIKES,
                             IDENTITY_RARE_GLYPH_SKELETON,
                             IDENTIFIER_DOT_LOOKALIKES,
                             IDENTIFIER_PATH_BRACKET_LOOKALIKES,
                             IDENTIFIER_PIPE_LOOKALIKES,
                             IDENTIFIER_SEPARATOR_LOOKALIKES,
                             strict_json_float, strip_invisible_glyphs)

MANIFEST_NAME = "fractal-backup-manifest.json"
MAX_FILE_BYTES = 50 * 1024 * 1024 * 1024
MAX_FILES = 200_000
MAX_DIRECTORIES = 200_000
MAX_MANIFEST_BYTES = 64 * 1024 * 1024
# A recorded relative path came from a real filesystem (PATH_MAX), so
# a manifest path beyond this was never produced by this inventory;
# without the cap a 32 KB manifest with 16k components made prefix
# checking quadratic (probe 2026-12-16).
MAX_PATH_CHARS = 4096
MAX_PATH_DEPTH = 1024
_FORMAT = "fractal-backup-inventory-v1"
_TOP_LEVEL_KEYS = {"format", "database_consistency", "restore", "directories",
                   "directory_modes", "root_mode", "manifest_mode", "files"}
_MANIFEST_MODE = 0o600
_SPACE_LIKE = {0x1680: " ", 0x2028: " ", 0x2029: " "}
# Windows reserved device names: the name is the device with or without
# an extension, so "con.txt" and "con" cannot coexist on restore.
_DEVICE_NAMES = {"con", "prn", "aux", "nul", "conin$", "conout$"} | {
    f"{prefix}{digit}" for prefix in ("com", "lpt") for digit in range(10)}
# Characters Windows forbids in a component; a sanitising restore
# rewrites each to one placeholder, so they twin each other.
_WINDOWS_ILLEGAL = '<>"|?*'
# Central lookalike registries folded onto the honest glyph they
# render as: slash/bracket shapes onto the separator, colon twins
# onto the ADS colon, dot twins onto the dot. _fold_path once
# ignored them, so "d/e.txt" beside "d∕e.txt" (U+2215), "data.txt"
# beside "data·txt" (U+00B7), "a.txt" beside its modifier-colon
# stream and "a-b.txt" beside "a‐b.txt" (U+2010) coexisted and
# verified full (probe 2026-12-16). Registries are imported, never
# re-typed; the sets are disjoint.
#
# Separator twins fold onto the honest glyph each renders as, not
# all onto "-": folding prime/quote/comma/underscore twins onto the
# dash left "a'b.txt" beside "a′b.txt" (U+2032), 'a"b.txt' beside
# "a“b.txt", "a,b.txt" beside "a‚b.txt" and "a_b.txt" beside
# "aˍb.txt" apart and verified full (probe 2026-12-16), because
# honest "'", '"', "," and "_" never entered the dash bucket.
# Double/triple primes render as two/three apostrophes. A registry
# glyph with no honest-glyph row yet falls back to "-" (the old
# bucket) rather than passing unfolded. Pipe twins fold onto "|"
# (then the Windows-illegal fold below) and backslash twins onto
# the separator: "a|b.txt" beside "a¦b.txt" and "a/b.txt" beside
# "a∖b.txt" verified full before (same probe).
_SEPARATOR_FOLD = {
    **{ch: "-" for ch in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
                          "\u2043\ufe31\ufe32\ufe58\ufe63\uff0d"},
    **{ch: "_" for ch in "\u02cd\u2017\u203f\u2054\ufe4d\ufe4e\ufe4f"
                          "\uff3f"},
    **{ch: "'" for ch in "\u2018\u2019\u02bc\u02b9\u2032\uff07\u2035"
                          "\u201b"},
    **{ch: "''" for ch in "\u2033\u2036"},
    **{ch: "'''" for ch in "\u2034\u2037"},
    **{ch: '"' for ch in "\u201c\u201d\u201f"},
    **{ch: "," for ch in "\u201a\u201e"},
}
_LOOKALIKE_FOLD = {
    **{ord(ch): "/" for ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES},
    **{ord(ch): ":" for ch in IDENTIFIER_COLON_LOOKALIKES},
    **{ord(ch): _SEPARATOR_FOLD.get(ch, "-")
       for ch in IDENTIFIER_SEPARATOR_LOOKALIKES},
    **{ord(ch): "." for ch in IDENTIFIER_DOT_LOOKALIKES},
    **{ord(ch): "|" for ch in IDENTIFIER_PIPE_LOOKALIKES},
    **{ord(ch): "\\" for ch in IDENTIFIER_BACKSLASH_LOOKALIKES},
}
# Cross-script homoglyph skeleton, collision key only (stored path
# verbatim), same registries as core/observer.py: "data.txt" beside
# "d\u0430ta.txt" (Cyrillic \u0430), "ace.txt" beside "\u0430\u0441\u0435.txt"
# and "Ox.txt" beside "\u041e\u0445.txt" inventoried and verified full as
# two visually identical backup files an operator cannot tell apart
# on restore (probe 2026-12-16). Only letters with a Latin twin.
_SKELETON = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0455": "s",
    "\u0456": "i", "\u0458": "j", "\u04bb": "h",
    "\u03b1": "a", "\u03bf": "o", "\u03c1": "p", "\u03c4": "t",
    "\u03c5": "u", "\u03c7": "x", "\u03b9": "i", "\u03ba": "k",
    "\u03bd": "v", "\u03c9": "w", "\u03b5": "e", "\u03b7": "n",
})
# Uppercase twins whose lowercase form has no Latin twin (\u0412/B,
# \u041d/H, \u0422/T): folded before casefold, which would destroy them.
_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K",
    "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
    "\u0421": "C", "\u0422": "T", "\u0425": "X", "\u0405": "S",
    "\u0406": "I", "\u0408": "J",
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0397": "H",
    "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N",
    "\u039f": "O", "\u03a1": "P", "\u03a4": "T", "\u03a7": "X",
    "\u0396": "Z",
})
# Same-script skeleton, as in core/observer.py: "l1.txt"/"I1.txt" and
# "O0.txt"/"00.txt" verified full as visually identical files. Only
# l/I/1 and O/0 fold; S/5, Z/2, B/8 and rn/m, cl/d stay distinct.
# Applied after the device-name collapse below so "con"/"con.txt"
# still meet (both fold to "c0n"), and after _SKELETON so Cyrillic/
# Greek twins landing on i/o fold in the same chain.
_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _real_isinstance(value, types) -> bool:
    # Real type only, never isinstance(): isinstance consults __class__,
    # so a raising __class__ property leaked its raw exception (with
    # whatever text it carried) out of the path check, and a
    # __class__=str spoof crashed on the missing str methods instead
    # of failing closed (probe 2026-12-17). Honest subclasses still
    # pass; callers that then read the value take a plain copy first.
    return issubclass(type(value), types)


def _root(directory) -> Path:
    # Exact types only: a str subclass can lie in encode()/strip(), a
    # Path subclass can override __str__ (which Path.__fspath__ returns
    # as an honest-looking plain str), and a custom PathLike can answer
    # anything -- each redirects the inventory (or the manifest write)
    # to a directory the caller never named (checker probe 2026-12-16:
    # EvilPath(tmp) inventoried /tmp). PosixPath/WindowsPath are the
    # concrete types Path() actually constructs.
    if type(directory) not in (str, Path, PosixPath, WindowsPath):
        raise TypeError("backup directory must be a path")
    raw = os.fspath(directory)
    if type(raw) is not str:
        raise TypeError("backup directory must be a path")
    # Refuse empty/blank: Path("") resolves to the current directory,
    # which would silently inventory (or write a manifest into) whatever
    # directory the process happens to sit in.
    if not raw.strip():
        raise ValueError("backup directory must not be empty")
    root = Path(raw).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("backup directory not found")
    return root


def _open_root(root: Path) -> int:
    """Pin the resolved root directory by descriptor.

    Everything after this (scan, manifest read, manifest write) works
    relative to the descriptor, so swapping the root path for a symlink
    or another directory mid-operation cannot redirect the inventory or
    the write outside the directory that was actually resolved. The
    inode check ties the descriptor to the path stat'ed just before.
    """
    try:
        before = os.stat(root)
        fd = os.open(root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                     | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        raise ValueError("backup directory changed while being inventoried") from None
    opened = os.fstat(fd)
    if not stat.S_ISDIR(opened.st_mode) or (
            opened.st_ino, opened.st_dev) != (before.st_ino, before.st_dev):
        os.close(fd)
        raise ValueError("backup directory changed while being inventoried")
    return fd


def _fold_path(rel: str) -> str:
    """Collision key for paths that cannot coexist on restore.

    Beyond casefold/NFC: NFKC folds fullwidth and ligature twins,
    backslash is a separator on Windows so ``d\\e.txt`` twins ``d/e.txt``,
    Windows strips trailing dots/spaces per component, and invisible
    format/variation-selector characters make visually identical twins.
    A singleton hostile-looking name still inventories (it is intact on
    this filesystem); only a colliding twin pair is refused.
    """
    parts = []
    # Lookalike fold before NFKC and again after: some twins are
    # themselves NFKC-unstable (fullwidth hyphen, small forms) and
    # NFKC can also produce a registry glyph, so either pass alone
    # leaves a twin unfolded. Slash/bracket twins must become "/"
    # before splitting, or "d∕e.txt" never meets "d/e.txt".
    # NFKC before splitting likewise: a fullwidth backslash/solidus
    # (U+FF3C, U+FF0F, U+FE68) becomes a separator only under NFKC,
    # so splitting first let "d＼e.txt" twin "d/e.txt" apart (probe
    # 2026-12-16).
    if not _real_isinstance(rel, str):
        raise TypeError("backup path must be a string")
    # Plain copy: a str subclass overriding translate()/casefold()/
    # split() folded "DATA.txt" to an innocent twin key, so a colliding
    # pair would never meet (probe 2026-12-17).
    rel = str.__str__(rel)
    folded_rel = unicodedata.normalize(
        "NFKC", rel.translate(_LOOKALIKE_FOLD)
        .translate(_SKELETON_UPPER)).replace("\\", "/")
    for part in folded_rel.translate(_LOOKALIKE_FOLD).split("/"):
        folded = unicodedata.normalize(
            "NFKC", part.translate(_SKELETON_UPPER)).casefold()
        # Space-like glyphs NFKC leaves alone: Ogham space U+1680 (the
        # one Zs without a compatibility fold) and line/paragraph
        # separators U+2028/U+2029 render as the plain space every
        # other Zs folds to, so "a<U+1680>.txt" twins "a .txt" and a
        # trailing one twins the Windows-stripped trailing space.
        folded = folded.translate(_SPACE_LIKE)
        # Full invisible set, not just Cf/variation selectors: probed
        # 2026-12-15, "data<Co>.txt", noncharacters, braille blank,
        # Hangul/Khmer fillers, CGJ and object-replacement twins of
        # "data.txt" folded apart and verified as distinct files.
        folded = strip_invisible_glyphs(folded)
        # Control whitespace (tab/LF/CR/VT/FF, DEL, C1 incl. NEL)
        # renders and sanitises as the plain space, so "a\tb.txt"
        # twins "a b.txt" on restore.
        folded = "".join(
            " " if ord(char) < 0x20 or 0x7F <= ord(char) <= 0x9F else char
            for char in folded)
        # A colon starts an NTFS alternate data stream: "data.txt:evil"
        # is a stream of "data.txt", not a file beside it, and two
        # streams of one host twin each other.
        folded = folded.split(":", 1)[0]
        folded = "".join(
            "?" if char in _WINDOWS_ILLEGAL else char for char in folded)
        folded = folded.rstrip(". ")
        # Reserved device names ignore their extension (and spaces or
        # dots before it): "con .txt" is still the CON device.
        stem = folded.split(".", 1)[0].rstrip(". ")
        if stem in _DEVICE_NAMES:
            folded = stem
        folded = folded.translate(_SKELETON).translate(_SAME_SCRIPT)
        parts.append(folded)
    return "/".join(parts)


def _is_relative_inventory_path(name) -> bool:
    """A path this inventory could have recorded: relative, POSIX, no dot parts."""
    if not _real_isinstance(name, str):
        return False
    # Plain copy, as in _fold_path: subclass encode()/startswith()/
    # split() must not attest a path the real value does not have.
    name = str.__str__(name)
    if not name:
        return False
    try:
        name.encode("utf-8")  # surrogates from non-UTF-8 names are not recordable
    except UnicodeEncodeError:
        return False
    if name.startswith("/") or name.endswith("/"):
        return False
    if len(name) > MAX_PATH_CHARS or name.count("/") >= MAX_PATH_DEPTH:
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


def _is_mode(value) -> bool:
    return type(value) is int and 0 <= value <= 0o7777


def _scan(root: Path, root_fd=None) -> tuple[list, list, dict]:
    """Return (files, directories, directory_modes) under root, minus the manifest."""
    files: list = []
    directories: list = []
    directory_modes: dict = {}
    # The root manifest's own name is claimed too, so a differently-cased
    # data file cannot collide with it on a case-insensitive filesystem.
    seen_folded: dict[str, str] = {_fold_path(MANIFEST_NAME): MANIFEST_NAME}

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
        # Same recordable-path caps verify_manifest applies to a saved
        # manifest: without them a tree of long/deep relative paths was
        # inventoried and written, then verify refused its own manifest
        # as malformed -- a backup that looks written but can never
        # verify (probe 2026-12-16, 5555-char file path). Refuse here,
        # before any manifest exists. The path itself is not echoed: it
        # is exactly the over-long string being refused.
        if len(rel) > MAX_PATH_CHARS or rel.count("/") >= MAX_PATH_DEPTH:
            raise ValueError(
                "backup path is too long or too deep to record: "
                f"{len(rel)} chars, {rel.count('/') + 1} components")
        folded = _fold_path(rel)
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
    if root_fd is None:
        root_fd = _open_root(root)
    else:
        # The caller keeps its pinned descriptor; the scan closes only
        # the duplicate it traverses with.
        root_fd = os.dup(root_fd)
    # Iterator stack, one level per depth: siblings are opened one
    # at a time and finished before the next, so open descriptors
    # grow with depth, not width. The old stack held an FD per
    # sibling directory and a wide legitimate tree died at the
    # process FD limit with a misleading "directory changed"
    # (probe 2026-12-16: 5,000 directories, cap is 200,000).
    root_mode = stat.S_IMODE(os.fstat(root_fd).st_mode)
    try:
        stack: list = [("", root_fd, iter(sorted(os.listdir(root_fd))))]
    except OSError:
        os.close(root_fd)
        raise ValueError(
            "backup directory changed while being inventoried") from None
    try:
        while stack:
            rel_dir, dir_fd, names = stack[-1]
            try:
                name = next(names)
            except StopIteration:
                # Directory mode was recorded at claim time and never
                # rechecked: a chmod mid-scan (while a file inside was
                # hashing) wrote a manifest that immediately failed
                # its own verify as modified_directories (checker
                # probe 2026-12-16). Recheck the pinned descriptor
                # before leaving the directory; the root's mode is
                # attested separately and rechecked the same way.
                recorded_mode = (directory_modes.get(rel_dir) if rel_dir
                                 else root_mode)
                if stat.S_IMODE(os.fstat(dir_fd).st_mode) != recorded_mode:
                    raise ValueError(
                        "backup directory changed while being "
                        f"inventoried: {root / rel_dir if rel_dir else root!r}")
                os.close(dir_fd)
                stack.pop()
                continue
            rel = f"{rel_dir}/{name}" if rel_dir else name
            path = root / rel
            before = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            if stat.S_ISLNK(before.st_mode):
                raise ValueError(f"backup must not contain symlinks: {path!r}")
            if stat.S_ISDIR(before.st_mode):
                claim(rel)
                directories.append(rel)
                directory_modes[rel] = stat.S_IMODE(before.st_mode)
                if len(directories) > MAX_DIRECTORIES:
                    raise ValueError(
                        "backup contains too many directories to inventory")
                if len(stack) > MAX_PATH_DEPTH:
                    raise ValueError(
                        "backup directory tree is too deep to inventory")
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
                try:
                    sub_names = iter(sorted(os.listdir(sub_fd)))
                except OSError:
                    os.close(sub_fd)
                    raise ValueError(
                        "backup directory changed while being "
                        f"inventoried: {path!r}") from None
                stack.append((rel, sub_fd, sub_names))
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
            # st_mode included: the recorded mode comes from `before`,
            # so a chmod during hashing otherwise wrote a manifest
            # that immediately failed its own verify as modified
            # (checker probe 2026-12-16).
            if (after.st_size, after.st_mtime_ns, after.st_ino, after.st_dev,
                    stat.S_IMODE(after.st_mode)) != (
                    before.st_size, before.st_mtime_ns,
                    before.st_ino, before.st_dev,
                    stat.S_IMODE(before.st_mode)):
                raise ValueError(
                    f"backup file changed while being inventoried: {path!r}")
            files.append({"path": rel, "bytes": hashed, "sha256": digest,
                          "mode": stat.S_IMODE(before.st_mode)})
            if len(files) > MAX_FILES:
                raise ValueError("backup contains too many files to inventory")
    except BaseException:
        for _, pending_fd, _names in stack:
            os.close(pending_fd)
        raise
    files.sort(key=lambda f: f["path"])
    directories.sort()
    return files, directories, {name: directory_modes[name] for name in directories}


def _inventory_pinned(root: Path, root_fd: int) -> dict:
    files, directories, directory_modes = _scan(root, root_fd)
    if not files:
        raise ValueError("backup directory contains no backup files")
    return {"format": _FORMAT,
            "database_consistency": "NOT_VERIFIED",
            "restore": "NOT_VERIFIED",
            "directories": directories,
            "directory_modes": directory_modes,
            "root_mode": stat.S_IMODE(os.fstat(root_fd).st_mode),
            "files": files}


def inventory(directory) -> dict:
    root = _root(directory)
    root_fd = _open_root(root)
    try:
        return _inventory_pinned(root, root_fd)
    finally:
        os.close(root_fd)


def write_manifest(directory) -> Path:
    root = _root(directory)
    root_fd = _open_root(root)
    try:
        manifest = _inventory_pinned(root, root_fd)
        # The manifest attests its own permission bits: it is written
        # owner-only below, so a later chmod 666 is a mismatch, not a
        # quietly widened inventory anyone could rewrite.
        manifest["manifest_mode"] = _MANIFEST_MODE
        path = root / MANIFEST_NAME
        payload = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        if len(payload) > MAX_MANIFEST_BYTES:
            # Never write a manifest verify_manifest would refuse to read.
            raise ValueError("backup manifest would exceed size limit")
        # Write beside the target, fsync, then hard-link into place: link()
        # fails if the manifest already exists, so creation is atomic and
        # never overwrites, and a crash cannot leave a torn manifest
        # behind. All names are relative to the pinned root descriptor,
        # so swapping the root path mid-write cannot land the manifest
        # in a different directory.
        tmp_name = f".{MANIFEST_NAME}.tmp-{os.getpid()}-{os.urandom(6).hex()}"
        try:
            fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                         | getattr(os, "O_NOFOLLOW", 0), _MANIFEST_MODE, dir_fd=root_fd)
            # A restrictive umask could strip owner bits from the open
            # mode; pin exactly the mode the manifest attests.
            os.fchmod(fd, _MANIFEST_MODE)
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(tmp_name, MANIFEST_NAME,
                        src_dir_fd=root_fd, dst_dir_fd=root_fd)
            except FileExistsError:
                raise FileExistsError(path) from None
        finally:
            try:
                os.unlink(tmp_name, dir_fd=root_fd)
            except FileNotFoundError:
                pass
        os.fsync(root_fd)
        return path
    finally:
        os.close(root_fd)


def _no_duplicate_keys(pairs):
    # json.loads keeps the last duplicate key; another reader may keep the
    # first. A manifest two parsers read differently must not verify here.
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("backup manifest contains duplicate keys")
        obj[key] = value
    return obj


def _no_constants(name):
    # NaN/Infinity are not JSON; json.loads accepts them by default and
    # only the downstream type checks happened to refuse them. A manifest
    # no strict JSON reader can read must not verify here either
    # (probe 2026-12-17, parity with settlement/stage_log).
    raise ValueError("backup manifest is not valid JSON")


def verify_manifest(directory) -> dict:
    root = _root(directory)
    root_fd = _open_root(root)
    try:
        return _verify_pinned(root, root_fd)
    finally:
        os.close(root_fd)


def _verify_pinned(root: Path, root_fd: int) -> dict:
    # Open once, no-follow, relative to the pinned root, and read bounded
    # from that descriptor: an lstat-then-read pair lets a swap/growth
    # between the two checks bypass the regular-file and size limits, and
    # a path-based open lets a swapped root redirect verification to a
    # different backup entirely.
    try:
        # O_NONBLOCK so a FIFO planted as the manifest cannot hang the
        # open before the regular-file check below rejects it.
        fd = os.open(MANIFEST_NAME, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0), dir_fd=root_fd)
    except FileNotFoundError:
        raise ValueError("backup manifest not found") from None
    except OSError as exc:
        raise ValueError("backup manifest is not a regular file") from exc
    try:
        info = os.fstat(fd)
        manifest_mode = stat.S_IMODE(info.st_mode)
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
                           object_pairs_hook=_no_duplicate_keys,
                           parse_constant=_no_constants,
                           parse_float=strict_json_float)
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
    if not _real_isinstance(saved, dict) or saved.get("format") != _FORMAT:
        raise ValueError("unsupported backup manifest format")
    if set(saved) - _TOP_LEVEL_KEYS:
        raise ValueError("malformed backup manifest: unknown top-level keys")
    # A manifest claiming verified consistency/restore is forged or from a
    # different tool: this inventory never establishes either.
    if saved.get("database_consistency") != "NOT_VERIFIED" or saved.get("restore") != "NOT_VERIFIED":
        raise ValueError("backup manifest claims verification this inventory cannot provide")
    expected = saved.get("files")
    if not _real_isinstance(expected, list) or not expected:
        raise ValueError("missing backup manifest entries")
    if len(expected) > MAX_FILES:
        raise ValueError("malformed backup manifest: too many file entries")
    expected_dirs = saved.get("directories")  # absent only in legacy manifests
    if expected_dirs is not None and (
            not _real_isinstance(expected_dirs, list)
            or len(expected_dirs) > MAX_DIRECTORIES
            or any(not _is_relative_inventory_path(d) for d in expected_dirs)
            or len(set(expected_dirs)) != len(expected_dirs)):
        raise ValueError("malformed backup manifest directories")
    # Optional mode attestation (absent only in legacy manifests). A
    # present-but-broken key is malformed, not a modified backup; modes
    # without the directory set they describe could never have been
    # produced by this inventory.
    expected_dir_modes = saved.get("directory_modes")
    if expected_dirs is None and _real_isinstance(expected_dir_modes, dict):
        # Modes are a superset of the directory list: their keys are
        # the directory set, so a manifest carrying only them still
        # attests both the set and the permission bits.
        if any(not _is_relative_inventory_path(name)
               for name in expected_dir_modes):
            raise ValueError("malformed backup manifest directory_modes")
        expected_dirs = list(expected_dir_modes)
    if expected_dir_modes is not None and (
            not _real_isinstance(expected_dir_modes, dict)
            or set(expected_dir_modes) != set(expected_dirs or [])
            or any(not _is_mode(mode) for mode in expected_dir_modes.values())):
        raise ValueError("malformed backup manifest directory_modes")
    for key in ("root_mode", "manifest_mode"):
        if key in saved and not _is_mode(saved[key]):
            raise ValueError(f"malformed backup manifest {key}")
    if "manifest_mode" in saved and saved["manifest_mode"] != _MANIFEST_MODE:
        # write_manifest always writes the manifest owner-only and
        # records exactly that; any other recorded value was never
        # produced by this inventory. Matching it with a chmod
        # (manifest_mode=0o666 + chmod 666) once verified full with
        # no warnings (probe 2026-12-16).
        raise ValueError(
            "malformed backup manifest manifest_mode: "
            f"{saved['manifest_mode']:04o} is not the mode this "
            "inventory writes")
    # The scan refuses colliding twins, so a manifest listing them (or a
    # directory where a file is, or a path under a file) could never have
    # been produced by this inventory: malformed, not a backup that
    # changed. The operator must not chase a phantom modification.
    seen_folded = {_fold_path(MANIFEST_NAME): MANIFEST_NAME}
    if expected_dirs is not None:
        for name in expected_dirs:
            folded = _fold_path(name)
            if folded in seen_folded:
                raise ValueError("malformed backup manifest directories")
            seen_folded[folded] = name
    expected_by_path = {}
    for entry in expected:
        # Shape first: a malformed entry (bytes as a string, a forged
        # extra field) is a broken manifest, not a "modified" file —
        # the operator must not be told the backup changed when it did not.
        # "mode" is absent only in legacy manifests (hashes still checked);
        # any other shape is malformed.
        if not _real_isinstance(entry, dict) or set(entry) not in (
                {"path", "bytes", "sha256"}, {"path", "bytes", "sha256", "mode"}):
            raise ValueError("malformed backup manifest file entry")
        name, size, digest = entry["path"], entry["bytes"], entry["sha256"]
        if _real_isinstance(name, str):
            # Plain copy before any ==/hash use: a subclass __eq__/
            # __hash__ must not attest or collide under a false name.
            name = str.__str__(name)
        if (not _is_relative_inventory_path(name) or name == MANIFEST_NAME
                or name in expected_by_path
                or _fold_path(name) in seen_folded):
            raise ValueError("invalid or duplicate path in backup manifest")
        seen_folded[_fold_path(name)] = name
        if type(size) is not int or not 0 <= size <= MAX_FILE_BYTES:
            raise ValueError("malformed backup manifest file entry")
        if "mode" in entry and not _is_mode(entry["mode"]):
            raise ValueError("malformed backup manifest file entry")
        if (not _real_isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("malformed backup manifest file entry")
        expected_by_path[name] = entry
    for name in list(expected_by_path) + list(expected_dirs or []):
        # Incremental prefixes: joining every prefix from scratch is
        # quadratic in path depth (probe 2026-12-16).
        prefix = ""
        for part in name.split("/")[:-1]:
            prefix = f"{prefix}/{part}" if prefix else part
            if prefix in expected_by_path:
                raise ValueError(
                    "malformed backup manifest: path under a file entry")
    # Not inventory(): if every backup file was removed, that is an
    # inventory mismatch against the manifest, not "no backup files".
    actual, actual_dirs, actual_dir_modes = _scan(root, root_fd)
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
    if expected_dir_modes is not None:
        modified_dirs = sorted(
            name for name, mode in expected_dir_modes.items()
            if actual_dir_modes.get(name) != mode)
        if modified_dirs:
            raise ValueError(
                "backup inventory mismatch (directory permission modes changed): "
                f"modified_directories={modified_dirs}")
    if "root_mode" in saved:
        actual_root_mode = stat.S_IMODE(os.fstat(root_fd).st_mode)
        if actual_root_mode != saved["root_mode"]:
            raise ValueError(
                "backup inventory mismatch (root permission mode changed): "
                f"root_mode expected={saved['root_mode']:04o} "
                f"actual={actual_root_mode:04o}")
    if "manifest_mode" in saved and manifest_mode != saved["manifest_mode"]:
        raise ValueError(
            "backup inventory mismatch (manifest permission mode changed): "
            f"manifest_mode expected={saved['manifest_mode']:04o} "
            f"actual={manifest_mode:04o}")
    # Honest attestation level: a manifest stripped of its mode /
    # directory keys (downgrade) or a genuine legacy manifest verifies
    # hashes only. Say which checks were not performed instead of
    # letting HASHES_VERIFIED imply the full attestation ran -- under
    # a downgrade a chmod 666/777 or an extra empty directory is
    # invisible, and the operator must see that blind spot.
    file_modes = [("mode" in entry) for entry in expected]
    checks = {
        "directory_set": expected_dirs is not None,
        "directory_modes": expected_dir_modes is not None,
        "file_modes": all(file_modes),
        "root_mode": "root_mode" in saved,
        "manifest_mode": "manifest_mode" in saved,
    }
    warnings = [
        f"{name} check not performed: manifest does not record it "
        "(legacy or downgraded manifest)"
        for name, performed in checks.items() if not performed
    ]
    if any(file_modes) and not all(file_modes):
        warnings.append(
            "file_modes check partial: "
            f"{file_modes.count(False)} of {len(file_modes)} entries "
            "record no mode")
    return {"status": "HASHES_VERIFIED", "files": len(actual),
            "directories": len(actual_dirs),
            "attestation_level": (
                "full" if all(checks.values()) else "partial"),
            "mode_checks": {
                name: "performed" if performed else "not_performed"
                for name, performed in checks.items()},
            "warnings": warnings,
            "database_consistency": "NOT_VERIFIED", "restore": "NOT_VERIFIED"}
