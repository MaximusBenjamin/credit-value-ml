"""The pinned raw files: check them, download the missing ones, make them read-only.

``config/raw_files.toml`` lists every raw file of the study. A reader that takes a
file from the raw data folder calls :func:`check_pinned` first, so a file that is
not the pinned one is never read. To check all of them, or to download, run as::

    python -m cvml.data.manifest verify   # check only, change nothing
    python -m cvml.data.manifest fetch    # download what is missing, check, write-protect

The raw data folder is ``--dir``, else ``$CVML_ROOT/data/raw``, else
``data/raw`` in this repository. Files the manifest does not list are ignored.
"""

import argparse
import hashlib
import http.client
import os
import re
import stat
import sys
import tempfile
import tomllib
import urllib.request
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

_REPOSITORY = Path(__file__).resolve().parents[3]
DEFAULT_PATH = _REPOSITORY / "config" / "raw_files.toml"

_SHA256 = re.compile(r"[0-9a-f]{64}")
_PINNED = re.compile(r"/resolve/[0-9a-f]{40}/")
_CHUNK = 1 << 20
_WRITE_BITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
_TIMEOUT_SECONDS = 60
# The files that passed check_pinned in this process, each with its state then.
_passed: set[tuple[object, ...]] = set()


class ManifestError(ValueError):
    """The manifest is malformed, or a raw file is not the pinned one."""


@dataclass(frozen=True)
class RawFile:
    """One pinned raw file. ``path`` is relative to the raw data folder."""

    path: str
    url: str
    size: int
    sha256: str
    licence: str

    @property
    def name(self) -> str:
        """The file name, without folders."""
        return PurePosixPath(self.path).name


def load_manifest(path: Path = DEFAULT_PATH) -> dict[str, RawFile]:
    """The pinned raw files, by file name.

    ``path`` is the manifest, ``config/raw_files.toml`` by default. Returns one
    :class:`RawFile` per entry, with ``size`` in bytes. Raises
    :class:`ManifestError` for a malformed manifest or a name listed twice, and
    :class:`OSError` if it cannot be read.
    """
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    entries = raw.get("files")
    if set(raw) != {"files"} or not isinstance(entries, list) or not entries:
        raise ManifestError("the manifest must hold one non-empty list, [[files]]")
    files: dict[str, RawFile] = {}
    for number, entry in enumerate(entries, start=1):
        file = _entry(entry, f"files entry {number}")
        if file.name in files:
            raise ManifestError(f"{file.name}: listed twice")
        files[file.name] = file
    return files


def _entry(entry: object, where: str) -> RawFile:
    keys = [field.name for field in fields(RawFile)]
    if not isinstance(entry, dict) or set(entry) != set(keys):
        raise ManifestError(f"{where}: needs exactly the keys {', '.join(keys)}")
    for key in keys:
        kind = int if key == "size" else str
        if type(entry[key]) is not kind or not entry[key]:
            raise ManifestError(f"{where}: bad {key}")
    file = RawFile(**entry)
    relative = PurePosixPath(file.path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ManifestError(f"{where}: path must stay inside the raw data folder")
    if file.size < 0:
        raise ManifestError(f"{where}: bad size")
    if _SHA256.fullmatch(file.sha256) is None:
        raise ManifestError(f"{where}: sha256 must be 64 lower-case hex digits")
    url = urlsplit(file.url)
    if url.scheme != "https" or _PINNED.search(url.path) is None:
        raise ManifestError(f"{where}: url must be https and name a full commit id")
    if PurePosixPath(unquote(url.path)).name != file.name:
        raise ManifestError(f"{where}: url and path name different files")
    return file


def default_dir() -> Path:
    """The raw data folder: below ``$CVML_ROOT`` in a job, else in this repository."""
    return Path(os.environ.get("CVML_ROOT") or _REPOSITORY) / "data" / "raw"


def verify(files: Iterable[RawFile], directory: Path) -> None:
    """Raise unless every file is present, is the pinned one and is read-only.

    ``files`` are entries of :func:`load_manifest` and ``directory`` the raw data
    folder. Changes nothing and returns nothing. All files are looked at, and the
    :class:`ManifestError` names each one that failed.
    """
    problems = []
    for file in files:
        path = directory / file.path
        problem = _content_problem(file, path)
        if problem is None and path.stat().st_mode & _WRITE_BITS:
            problem = "is not read-only"
        if problem is not None:
            problems.append(f"{file.name}: {problem}")
    _raise_if(problems, directory)


def check_pinned(path: Path) -> str:
    """The SHA-256 of a raw file, after checking that it is the pinned one.

    ``path`` is the file; its name picks the entry of the manifest. Size and content
    are compared once per process, and again when the file has been replaced or its
    size or change time differs. Whether it is read-only is left to :func:`verify`.
    Raises :class:`ManifestError` if the name is not listed, or the file is missing
    or different.
    """
    file = load_manifest().get(path.name)
    if file is None:
        raise ManifestError(f"{path.name}: not in the manifest")
    try:
        now = path.stat()
    except FileNotFoundError:
        raise ManifestError(f"{file.name}: is missing from {path.parent}") from None
    state = (path, file, now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns, now.st_ctime_ns)
    if state not in _passed:
        problem = _content_problem(file, path)
        if problem is not None:
            raise ManifestError(f"{file.name}: {problem}")
        _passed.add(state)
    return file.sha256


def fetch(files: Iterable[RawFile], directory: Path) -> list[RawFile]:
    """Download the missing files, check all of them, then make them read-only.

    ``files`` are entries of :func:`load_manifest` and ``directory`` the raw data
    folder. Returns the files that were downloaded.

    A file that is there is never downloaded again or overwritten. If one of them is
    not the pinned file, nothing is downloaded and nothing changes. A download takes
    its final name only after its size and hash have been checked. Raises
    :class:`ManifestError` for a different file or a failed download.
    """
    files = list(files)
    missing, problems = [], []
    for file in files:
        path = directory / file.path
        if not path.exists():
            missing.append(file)
        elif (problem := _content_problem(file, path)) is not None:
            problems.append(f"{file.name}: {problem}")
    _raise_if(problems, directory)
    for file in missing:
        _download(file, directory / file.path)
    for file in files:
        _protect(directory / file.path)
    return missing


def _content_problem(file: RawFile, path: Path) -> str | None:
    """Why ``path`` is not the pinned file, or ``None`` if it is."""
    if not path.exists():
        return "is missing"
    if not path.is_file():
        return "is not a file"
    size = path.stat().st_size
    if size != file.size:
        return f"has {size} bytes, not {file.size}"
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != file.sha256:
        return f"has SHA-256 {digest}, not {file.sha256}"
    return None


def _download(file: RawFile, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{file.name}.", suffix=".part", dir=target.parent)
    partial = Path(name)
    try:
        request = urllib.request.Request(file.url, headers={"User-Agent": "cvml"})
        digest, size = hashlib.sha256(), 0
        with (
            os.fdopen(handle, "wb") as out,
            urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response,
        ):
            # A longer answer is cut off here rather than filling the disk.
            while size <= file.size and (chunk := response.read(_CHUNK)):
                out.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        if size != file.size or digest.hexdigest() != file.sha256:
            raise ManifestError(f"{file.name}: the download is not the pinned file; discarded")
        partial.chmod(0o644)
        partial.replace(target)
    except (OSError, http.client.HTTPException) as error:
        raise ManifestError(f"{file.name}: download failed: {error}") from error
    finally:
        partial.unlink(missing_ok=True)


def _protect(path: Path) -> None:
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & _WRITE_BITS:
        path.chmod(mode & ~_WRITE_BITS)


def _raise_if(problems: list[str], directory: Path) -> None:
    if problems:
        raise ManifestError(f"raw files in {directory} failed:\n  " + "\n  ".join(problems))


def _report(files: Mapping[str, RawFile], downloaded: list[RawFile]) -> None:
    for file in files.values():
        note = "  downloaded" if file in downloaded else ""
        print(f"ok  {file.sha256}  {file.size:>10}  {file.path}{note}")
    print(f"{len(files)} files match the manifest and are read-only")


def main(argv: list[str] | None = None) -> int:
    """Run ``verify`` or ``fetch`` from the command line.

    ``argv`` are the arguments, by default those of the process: ``verify`` or
    ``fetch``, and ``--dir`` for another raw data folder. Returns the exit code: 0
    when every file is good, 1 after printing what failed.
    """
    parser = argparse.ArgumentParser(prog="python -m cvml.data.manifest")
    parser.add_argument("command", choices=("verify", "fetch"))
    parser.add_argument("--dir", type=Path, default=None, help="the raw data folder")
    args = parser.parse_args(argv)
    directory = args.dir or default_dir()
    try:
        files = load_manifest()
        downloaded: list[RawFile] = []
        if args.command == "fetch":
            downloaded = fetch(files.values(), directory)
        else:
            verify(files.values(), directory)
    except ManifestError as error:
        print(f"manifest: {error}", file=sys.stderr)
        return 1
    _report(files, downloaded)
    return 0


if __name__ == "__main__":
    sys.exit(main())
