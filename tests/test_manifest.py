"""The manifest check and the download rules, on invented files. No network."""

import hashlib
import io
import os
import stat
import tempfile
import urllib.error
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.request import Request

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cvml.data import calendar, daily, equity, manifest, panel
from cvml.data.manifest import ManifestError, RawFile, check_pinned, fetch, load_manifest, verify
from cvml.evaluate import reconcile
from cvml.synthetic import SyntheticSettings, generate

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def entry(name: str, content: bytes) -> RawFile:
    return RawFile(
        path=f"invented/{name}",
        url=f"https://example.invalid/resolve/{COMMIT}/{name}",
        size=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        licence="CC-BY-4.0",
    )


def serve(monkeypatch: pytest.MonkeyPatch, contents: dict[str, bytes]) -> list[str]:
    """Stand in for the network. Returns the URLs asked for, as they come."""
    asked: list[str] = []

    def urlopen(request: Request, timeout: float) -> io.BytesIO:
        asked.append(request.full_url)
        name = request.full_url.rsplit("/", 1)[1]
        if name not in contents:
            raise urllib.error.URLError("no such file")
        return io.BytesIO(contents[name])

    monkeypatch.setattr(manifest.urllib.request, "urlopen", urlopen)
    return asked


def writable(path: Path) -> bool:
    return bool(path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def put(directory: Path, file: RawFile, content: bytes) -> Path:
    path = directory / file.path
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.chmod(0o644)
    path.write_bytes(content)
    path.chmod(0o444)
    return path


CONTENTS = {"a.bin": b"first file", "b.bin": b"second file, longer"}
FILES = [entry(name, content) for name, content in CONTENTS.items()]


@pytest.fixture
def copies(tmp_path: Path) -> Path:
    for file in FILES:
        put(tmp_path, file, CONTENTS[file.name])
    return tmp_path


def test_C01_matching_read_only_files_pass(copies: Path) -> None:
    verify(FILES, copies)


def test_C01_writable_file_is_refused(copies: Path) -> None:
    (copies / FILES[1].path).chmod(0o644)
    with pytest.raises(ManifestError, match=r"b\.bin: is not read-only"):
        verify(FILES, copies)


def test_C02_one_changed_byte_names_the_file(copies: Path) -> None:
    changed = bytearray(CONTENTS["a.bin"])
    changed[3] ^= 1
    put(copies, FILES[0], bytes(changed))
    with pytest.raises(ManifestError, match=r"a\.bin: has SHA-256") as failure:
        verify(FILES, copies)
    assert "b.bin" not in str(failure.value)


def test_C02_removed_file_names_the_file(copies: Path) -> None:
    (copies / FILES[1].path).unlink()
    with pytest.raises(ManifestError, match=r"b\.bin: is missing") as failure:
        verify(FILES, copies)
    assert "a.bin" not in str(failure.value)


def test_C02_every_bad_file_is_named(copies: Path) -> None:
    put(copies, FILES[0], b"short")
    (copies / FILES[1].path).unlink()
    with pytest.raises(ManifestError) as failure:
        verify(FILES, copies)
    assert "a.bin: has 5 bytes, not 10" in str(failure.value)
    assert "b.bin: is missing" in str(failure.value)


def test_fetch_downloads_only_what_is_missing_and_protects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    there = put(tmp_path, FILES[0], CONTENTS["a.bin"])
    there.chmod(0o644)
    asked = serve(monkeypatch, CONTENTS)
    assert fetch(FILES, tmp_path) == [FILES[1]]
    assert asked == [FILES[1].url]
    verify(FILES, tmp_path)
    assert fetch(FILES, tmp_path) == []
    assert asked == [FILES[1].url]


def test_fetch_leaves_a_wrong_file_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wrong = put(tmp_path, FILES[0], b"not the one")
    wrong.chmod(0o644)
    asked = serve(monkeypatch, CONTENTS)
    with pytest.raises(ManifestError, match=r"a\.bin"):
        fetch(FILES, tmp_path)
    assert asked == []
    assert wrong.read_bytes() == b"not the one"
    assert writable(wrong)


@pytest.mark.parametrize("answer", [b"first fil", b"first filE", b"first file and more", None])
def test_fetch_discards_a_bad_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: bytes | None
) -> None:
    serve(monkeypatch, {} if answer is None else {"a.bin": answer})
    with pytest.raises(ManifestError, match=r"a\.bin"):
        fetch(FILES[:1], tmp_path)
    assert list((tmp_path / "invented").iterdir()) == []


@settings(max_examples=200, deadline=None)
@given(
    contents=st.lists(st.binary(min_size=1, max_size=40), min_size=1, max_size=4),
    data=st.data(),
)
def test_C02_fetch_and_verify_rules_over_many_cases(contents: list[bytes], data: Any) -> None:
    """Whatever is on disk and whatever the server sends:

    an existing file is never rewritten; a file that appears is the pinned one;
    after fetch succeeds everything verifies; after it fails no part file is left.
    """
    served = {f"f{number}": content for number, content in enumerate(contents)}
    files = [entry(name, content) for name, content in served.items()]
    before: dict[str, bytes] = {}
    answers: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as monkeypatch:
        directory = Path(folder)
        for file in files:
            content = served[file.name]
            flipped = bytearray(content)
            flipped[data.draw(st.integers(0, len(content) - 1))] ^= data.draw(st.integers(1, 255))
            bad = st.sampled_from([bytes(flipped), content[:-1], content + b"x"])
            on_disk = data.draw(st.one_of(st.none(), st.just(content), bad))
            if on_disk is not None:
                put(directory, file, on_disk)
                before[file.name] = on_disk
            answer = data.draw(st.one_of(st.none(), st.just(content), bad))
            if answer is not None:
                answers[file.name] = answer
        serve(monkeypatch, answers)

        wrong_on_disk = [name for name in before if before[name] != served[name]]
        unavailable = [n for n in served if n not in before and answers.get(n) != served[n]]
        try:
            fetch(files, directory)
        except ManifestError:
            assert wrong_on_disk or unavailable
        else:
            assert not wrong_on_disk and not unavailable
            verify(files, directory)

        for file in files:
            path = directory / file.path
            if file.name in before:
                assert path.read_bytes() == before[file.name]
            elif path.exists():
                assert path.read_bytes() == served[file.name]
        assert not list(directory.rglob("*.part"))


def test_the_committed_manifest_pins_the_planned_files() -> None:
    files = load_manifest()
    assert sorted(files) == [
        "Predictors.parquet",
        "main_panel_2026.parquet",
        "mmn_price_based_signals_2026.parquet",
        "returns_alt_2026.parquet",
        "single_sort_extended_2026.parquet",
        "stage1_daily_panel_2026.parquet",
    ]
    assert files["main_panel_2026.parquet"].sha256 == (
        "64bf67fc6eeb5b89323576e024da436a7f80d07ce9cdb6ba9f9808576cfd035a"
    )
    assert files["stage1_daily_panel_2026.parquet"].sha256 == (
        "1972c1be8c717b1234412175ea90cbfb5e7c1d01375e0956585e5cc4568beb29"
    )
    assert files["Predictors.parquet"].size == 1_934_347_395
    hub = "https://huggingface.co/datasets/"
    bonds = hub + "OpenBondAssetPricing/CorporateBonds/resolve/"
    stocks = hub + "OpenSourceAP/CrossSection/resolve/"
    for file in files.values():
        stock = file.name == "Predictors.parquet"
        pin = (
            stocks + "ad1dfba5a6d80c4ce53ce6b8127f5a949dda1e40/"
            if stock
            else bonds + "a287eef0d09d12bd37d9d176fb9e39d6389b6e8a/"
        )
        assert file.url.startswith(pin)
        assert file.licence == "CC-BY-4.0"


GOOD = {
    "path": "invented/a.bin",
    "url": f"https://example.invalid/resolve/{COMMIT}/a.bin",
    "size": 1,
    "sha256": "0" * 64,
    "licence": "CC-BY-4.0",
}


def write_manifest(path: Path, *entries: dict[str, object]) -> Path:
    lines = []
    for item in entries:
        lines.append("[[files]]")
        lines += [f"{key} = {value!r}" for key, value in item.items()]
    path.write_text("\n".join(lines))
    return path


@pytest.mark.parametrize(
    "change",
    [
        {"url": "https://example.invalid/resolve/main/a.bin"},
        {"url": f"http://example.invalid/resolve/{COMMIT}/a.bin"},
        {"url": f"https://example.invalid/resolve/{COMMIT}/other.bin"},
        {"path": "../a.bin"},
        {"path": "/a.bin"},
        {"sha256": "0" * 63},
        {"size": "1"},
        {"licence": ""},
        {"extra": "key"},
    ],
)
def test_malformed_entry_is_refused(tmp_path: Path, change: dict[str, object]) -> None:
    load_manifest(write_manifest(tmp_path / "good.toml", GOOD))
    with pytest.raises(ManifestError):
        load_manifest(write_manifest(tmp_path / "bad.toml", {**GOOD, **change}))


def test_empty_or_repeated_manifest_is_refused(tmp_path: Path) -> None:
    for entries in ((), (GOOD, GOOD)):
        with pytest.raises(ManifestError):
            load_manifest(write_manifest(tmp_path / "m.toml", *entries))


def test_command_line_reports_the_failed_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert manifest.main(["verify", "--dir", str(tmp_path)]) == 1
    assert "main_panel_2026.parquet: is missing" in capsys.readouterr().err


# The check on read: no reader takes a raw file that is not the pinned one.

PANEL = "main_panel_2026.parquet"
STOCK = "Predictors.parquet"
DAILY = "stage1_daily_panel_2026.parquet"
FACTORS = "single_sort_extended_2026.parquet"


def _factors() -> pl.DataFrame:
    """Invented published factor returns: one month of one series."""
    return pl.DataFrame(
        {
            "date": [datetime(2010, 1, 31)],
            "factor": ["cs"],
            "return_type": ["exc"],
            "rating_type": ["all"],
            "leg": ["ls"],
            "weighting": ["vw"],
            "num_portfolios": [10],
            "return": [0.001],
        }
    )


@pytest.fixture
def raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """A raw folder of invented files, and a manifest that pins exactly these."""
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", tmp_path / "HOLDOUT_OPENED.json")
    world = generate(SyntheticSettings(n_issuers=12, n_months=6), seed=3)
    tables = {PANEL: world.panel, STOCK: world.stock, DAILY: world.daily, FACTORS: _factors()}
    pinned = load_manifest()
    paths = {}
    for name, table in tables.items():
        paths[name] = tmp_path / "data" / "raw" / pinned[name].path
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        table.write_parquet(paths[name])
        content = paths[name].read_bytes()
        pinned[name] = replace(
            pinned[name], size=len(content), sha256=hashlib.sha256(content).hexdigest()
        )
    monkeypatch.setenv("CVML_ROOT", str(tmp_path))
    for module in (manifest, calendar, daily, equity, reconcile):
        monkeypatch.setattr(module, "load_manifest", lambda: pinned)
    return paths


def _bonds(raw: dict[str, Path]) -> pl.DataFrame:
    # A path handed in is not compared, so this builds whatever the file holds.
    return panel.build_panel(raw[PANEL])


# Every function that takes a raw file from the raw folder, with the file it takes. Each is
# called with the bonds, a folder for derived tables and a path, None for the raw folder.
READERS: dict[str, tuple[str, Callable[[pl.DataFrame, Path, Path | None], object]]] = {
    "build_panel": (PANEL, lambda bonds, out, path: panel.build_panel(path)),
    "load_panel": (PANEL, lambda bonds, out, path: panel.load_panel(path, out, commit="c")),
    "published_signal_returns": (
        PANEL,
        lambda bonds, out, path: calendar.published_signal_returns("cs", path),
    ),
    "load_stock": (STOCK, lambda bonds, out, path: equity.load_stock(path)),
    "period_spreads": (DAILY, lambda bonds, out, path: daily.period_spreads(bonds, path)),
    "spread_coverage": (DAILY, lambda bonds, out, path: daily.spread_coverage(bonds, path)),
    "dealer_spread_by_year": (DAILY, lambda bonds, out, path: daily.dealer_spread_by_year(path)),
    "convexity_check": (
        DAILY,
        lambda bonds, out, path: daily.convexity_check(bonds, path, bonds=3),
    ),
    "load_published": (FACTORS, lambda bonds, out, path: reconcile.load_published(path)),
}


def _change_one_byte(path: Path) -> None:
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 1
    before = path.stat().st_mtime_ns
    path.write_bytes(bytes(content))
    # A file system's clock can be too coarse to tell two writes apart.
    os.utime(path, ns=(before + 1_000_000, before + 1_000_000))


@pytest.mark.parametrize("name", READERS)
def test_C02_a_reader_refuses_a_file_that_is_not_the_pinned_one(
    raw: dict[str, Path], tmp_path: Path, name: str
) -> None:
    file, read = READERS[name]
    bonds = _bonds(raw)
    read(bonds, tmp_path / "derived", None)
    _change_one_byte(raw[file])
    with pytest.raises(ManifestError, match=rf"{file}: has SHA-256"):
        read(bonds, tmp_path / "derived", None)
    raw[file].unlink()
    with pytest.raises(ManifestError, match=rf"{file}: is missing"):
        read(bonds, tmp_path / "derived", None)


@pytest.mark.parametrize("name", READERS)
def test_C02_a_wrong_file_is_read_only_from_a_path_handed_in(
    raw: dict[str, Path], tmp_path: Path, name: str
) -> None:
    file, read = READERS[name]
    bonds = _bonds(raw)
    # A table that reads well, in a file that is not the pinned one.
    pl.read_parquet(raw[file]).write_parquet(raw[file], compression="uncompressed")
    with pytest.raises(ManifestError, match=file):
        read(bonds, tmp_path / "derived", None)
    assert not (tmp_path / "derived").exists()
    read(bonds, tmp_path / "derived", raw[file])


@pytest.fixture
def comparisons(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the files whose content is compared, as it happens."""
    seen: list[str] = []
    compare = manifest._content_problem

    def counted(file: RawFile, path: Path) -> str | None:
        seen.append(file.name)
        return compare(file, path)

    monkeypatch.setattr(manifest, "_content_problem", counted)
    return seen


def test_C02_a_file_is_compared_once_and_again_when_it_changes(
    raw: dict[str, Path], comparisons: list[str]
) -> None:
    expected = hashlib.sha256(raw[STOCK].read_bytes()).hexdigest()
    assert check_pinned(raw[STOCK]) == expected
    assert check_pinned(raw[STOCK]) == expected
    equity.load_stock()
    assert comparisons == [STOCK]
    # Another change time with the same content: compared again, and passes.
    os.utime(raw[STOCK], ns=(1, 1))
    assert check_pinned(raw[STOCK]) == expected
    assert comparisons == [STOCK] * 2
    # Another size.
    raw[STOCK].write_bytes(raw[STOCK].read_bytes() + b"x")
    with pytest.raises(ManifestError, match=rf"{STOCK}: has \d+ bytes"):
        check_pinned(raw[STOCK])
    # A failure is not remembered as a pass.
    with pytest.raises(ManifestError):
        check_pinned(raw[STOCK])


def test_C02_load_panel_reads_the_file_for_its_hash_once(
    raw: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    digest = hashlib.file_digest

    def counted(handle: Any, name: str) -> Any:
        calls.append(Path(handle.name).name)
        return digest(handle, name)

    monkeypatch.setattr(panel.hashlib, "file_digest", counted)
    panel.load_panel(derived=tmp_path / "derived", commit="c")
    assert calls.count(PANEL) == 1


def test_C02_a_file_the_manifest_does_not_list_is_refused(tmp_path: Path) -> None:
    (tmp_path / "other.parquet").write_bytes(b"x")
    with pytest.raises(ManifestError, match="not in the manifest"):
        check_pinned(tmp_path / "other.parquet")
