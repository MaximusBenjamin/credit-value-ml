"""C01 and C02 on invented files, and the download rules. No network."""

import hashlib
import io
import stat
import tempfile
import urllib.error
from pathlib import Path
from typing import Any
from urllib.request import Request

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cvml.data import manifest
from cvml.data.manifest import ManifestError, RawFile, fetch, load_manifest, verify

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
