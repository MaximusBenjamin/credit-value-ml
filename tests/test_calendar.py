import ast
import hashlib
import inspect
import json
import logging
import re
import shutil
from dataclasses import replace
from datetime import datetime
from functools import cache
from pathlib import Path
from types import ModuleType

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.config import Month, load_config
from cvml.data import calendar, daily, equity, panel
from cvml.evaluate import reconcile
from cvml.synthetic import SyntheticSettings, generate

CONFIG = load_config()
DEVELOPMENT_END = CONFIG.periods.development.last.index
REPOSITORY = Path(__file__).resolve().parents[1]
PAIR = ["cusip", "month"]


@pytest.fixture(autouse=True)
def closed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test starts with the holdout closed, whatever the repository holds."""
    record = tmp_path / "HOLDOUT_OPENED.json"
    monkeypatch.setattr(calendar, "HOLDOUT_RECORD", record)
    return record


def _record(**changes: object) -> str:
    """A complete holdout record for the current settings, with ``changes``."""
    settings_file = REPOSITORY / "config" / "study.toml"
    record = {
        "commit": "0" * 40,
        "opened_at": "2030-01-01T00:00:00+00:00",
        "approved_by": "test",
        "settings_hash": hashlib.sha256(settings_file.read_bytes()).hexdigest(),
    }
    return json.dumps({**record, **changes})


def _month_end(month: int) -> datetime:
    """A day inside month index ``month``."""
    return datetime((month - 1) // 12, (month - 1) % 12 + 1, 28)


def _bonds(months: dict[str, list[int]], returns: dict[tuple[str, int], float] | None = None):
    """A tiny panel: ``months`` of 2010 (1 is January) for each bond."""
    keys = [(cusip, 2010 * 12 + m) for cusip, listed in months.items() for m in listed]
    values = returns or {}
    ret = [values.get((cusip, month - 2010 * 12), 0.001 * (month % 97)) for cusip, month in keys]
    return pl.DataFrame(
        {
            "cusip": [cusip for cusip, _ in keys],
            "date": [_month_end(month) for _, month in keys],
            "ret_vw": ret,
            "ret_vw_bgn": ret,
            "tret": [0.0] * len(keys),
            "rfret": [0.0] * len(keys),
            "ret_type": ["standard"] * len(keys),
        }
    )


@cache
def _around_holdout() -> pl.DataFrame:
    """An artificial panel of 2018 and 2019, unmasked."""
    world = SyntheticSettings(n_issuers=40, n_months=24, first_month=Month(2018, 1))
    return generate(world, seed=3).panel


def test_C07_gap_is_not_bridged() -> None:
    panel = _bonds({"a": [1, 2, 4], "b": [1, 2, 3, 4, 5]}, {("a", 4): 0.5})
    result = calendar.forward_returns(panel).filter(cusip="a")
    second = result.row(1, named=True)
    assert second["status"] == "gap"
    assert second["next_ret_vw"] is None
    assert 0.5 not in result.filter(month=2010 * 12 + 2)["next_ret_vw"].to_list()
    assert result["status"].to_list() == ["next_month", "gap", "gone"]


def test_C07_statuses() -> None:
    panel = _bonds({"gone": [1, 2], "gap": [1, 5], "whole": [1, 2, 3, 4, 5]})
    result = calendar.forward_returns(panel)
    status = {(c, m - 2010 * 12): s for c, _, m, s, *_ in result.iter_rows()}
    assert status[("gone", 1)] == "next_month"
    assert status[("gone", 2)] == "gone"
    assert status[("gap", 1)] == "gap"
    assert status[("gap", 5)] == "end_of_sample"
    assert status[("whole", 5)] == "end_of_sample"
    assert_frame_equal(
        calendar.next_month_status(panel), result.select("cusip", "date", "month", "status")
    )


@given(
    st.lists(st.sets(st.integers(1, 9), min_size=1), min_size=1, max_size=4),
    st.randoms(use_true_random=False),
)
@settings(max_examples=200, deadline=None)
def test_C07_C12_next_month_is_exactly_t_plus_1(bonds, random) -> None:
    months = {f"b{i}": sorted(listed) for i, listed in enumerate(bonds)}
    returns = {(c, m): random.uniform(-1, 1) for c, listed in months.items() for m in listed}
    panel = _bonds(months, returns)
    rows = list(range(panel.height))
    random.shuffle(rows)
    result = calendar.forward_returns(panel)
    assert_frame_equal(calendar.forward_returns(panel[rows]), result)
    assert result.height == panel.height
    last = max(max(listed) for listed in months.values())
    for cusip, _, month, status, value, *_ in result.iter_rows():
        m = month - 2010 * 12
        assert value == returns.get((cusip, m + 1))
        if m + 1 in months[cusip]:
            assert status == "next_month"
        elif m == last:
            assert status == "end_of_sample"
        else:
            assert status == ("gap" if max(months[cusip]) > m else "gone")


def test_C09_next_month_default_keeps_its_loss() -> None:
    world = SyntheticSettings(n_months=48, default_rate_hy=0.15, default_rate_ig=0.02)
    panel = generate(world, seed=5).panel
    events = calendar.default_events(panel)
    reached = events.filter(reason="reached")
    assert reached.height > 5
    before = reached.select("cusip", month=pl.col("month") - 1)
    joined = before.join(calendar.forward_returns(panel), on=PAIR, how="left")
    assert joined["status"].to_list() == ["next_month"] * reached.height
    assert joined["next_ret_type"].to_list() == ["default_evnt"] * reached.height
    actual = reached.join(
        panel.select(pl.col("cusip").cast(pl.String), "ret_vw", month=calendar.month_index("date")),
        on=PAIR,
        how="left",
        maintain_order="left",
    )
    assert joined["next_ret_vw"].to_list() == actual["ret_vw"].to_list()
    assert actual["ret_vw"].max() < -0.2


def test_C09_default_reasons() -> None:
    panel = _bonds({"a": [1, 2], "b": [1, 3], "c": [2], "d": [1, 2]})
    defaults = {("a", 2), ("b", 3), ("c", 2), ("d", 2)}
    in_default = {("d", 1)}
    month = calendar.month_index("date") - 2010 * 12
    panel = panel.with_columns(
        ret_type=pl.struct("cusip", m=month).map_elements(
            lambda row: (
                "default_evnt"
                if (row["cusip"], row["m"]) in defaults
                else "trad_in_def"
                if (row["cusip"], row["m"]) in in_default
                else "standard"
            ),
            return_dtype=pl.String,
        )
    )
    events = calendar.default_events(panel)
    assert dict(zip(events["cusip"], events["reason"], strict=True)) == {
        "a": "reached",
        "b": "no_row_month_before",
        "c": "first_row",
        "d": "previous_not_standard",
    }


def test_C11_unexplained_row_change_raises(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        calendar.account("step", 10, 8, {"a": 1, "b": 1})
    assert "rows in 10, out 8, dropped {'a': 1, 'b': 1}" in caplog.text
    for rows_out in (9, 11):
        with pytest.raises(calendar.RowAccountError, match="unexplained"):
            calendar.account("step", 10, rows_out)


def test_C11_forward_returns_keeps_every_row(caplog: pytest.LogCaptureFixture) -> None:
    panel = _around_holdout()
    with caplog.at_level(logging.INFO):
        assert calendar.forward_returns(panel).height == panel.height
    assert f"next month join: rows in {panel.height}, out {panel.height}" in caplog.text
    assert "by status" in caplog.text


def test_C03_repeated_bond_month_raises() -> None:
    panel = _bonds({"a": [1, 2]})
    with pytest.raises(ValueError, match="repeat a bond-month"):
        calendar.forward_returns(pl.concat([panel, panel.head(1)]))


def test_C12_shuffled_input_gives_identical_output() -> None:
    panel = _around_holdout()
    shuffled = panel.sample(fraction=1.0, shuffle=True, seed=1)
    for function in (
        calendar.forward_returns,
        calendar.next_month_status,
        calendar.default_events,
    ):
        assert_frame_equal(function(panel), function(shuffled))


def test_C20_returns_after_development_are_locked() -> None:
    panel = _around_holdout()
    result = calendar.forward_returns(panel)
    closed = result.filter(pl.col("month") >= DEVELOPMENT_END)
    open_ = result.filter(pl.col("month") < DEVELOPMENT_END)
    assert closed.height > 0 and open_.height > 0
    assert set(closed["status"]) == {"locked"}
    for name in (c for c in result.columns if c.startswith("next_")):
        assert closed[name].null_count() == closed.height, name
    assert "locked" not in set(open_["status"])
    # The last open row is November 2018: its return is December's.
    november = open_.filter(month=DEVELOPMENT_END - 1, status="next_month")
    assert november["next_ret_vw"].null_count() == 0 and november.height > 0


def test_C20_the_record_opens_the_holdout(closed_holdout: Path) -> None:
    panel = _around_holdout()
    closed_holdout.write_text(_record())
    assert calendar.holdout_opened()
    result = calendar.forward_returns(panel)
    assert "locked" not in set(result["status"])
    late = result.filter(pl.col("month") >= DEVELOPMENT_END, status="next_month")
    assert late.height > 0 and late["next_ret_vw"].null_count() == 0


def _without(key: str) -> str:
    record = json.loads(_record())
    del record[key]
    return json.dumps(record)


BAD_RECORDS = {
    "empty_file": "",
    "empty_object": "{}",
    "not_json": "commit: abc",
    "cut_short": _record()[:-5],
    "a_list": "[1, 2]",
    "a_string": json.dumps("opened"),
    "no_commit": _without("commit"),
    "no_opened_at": _without("opened_at"),
    "no_approved_by": _without("approved_by"),
    "no_settings_hash": _without("settings_hash"),
    "empty_approver": _record(approved_by=""),
    "number_as_commit": _record(commit=1),
    "other_settings": _record(settings_hash=hashlib.sha256(b"other").hexdigest()),
}


@pytest.mark.parametrize("text", BAD_RECORDS.values(), ids=BAD_RECORDS.keys())
def test_C20_a_false_record_raises_and_opens_nothing(closed_holdout: Path, text: str) -> None:
    closed_holdout.write_text(text)
    with pytest.raises(calendar.HoldoutRecordError):
        calendar.holdout_opened()
    with pytest.raises(calendar.HoldoutRecordError):
        calendar.forward_returns(_around_holdout())
    with pytest.raises(calendar.HoldoutRecordError):
        calendar.returns_locked(pl.col("month"), CONFIG)


def test_C20_a_record_that_cannot_be_read_raises(closed_holdout: Path) -> None:
    closed_holdout.mkdir()
    with pytest.raises(calendar.HoldoutRecordError, match="cannot be read"):
        calendar.holdout_opened()
    closed_holdout.rmdir()
    closed_holdout.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(calendar.HoldoutRecordError):
        calendar.holdout_opened()


def test_C20_no_record_means_closed() -> None:
    assert not calendar.holdout_opened()


def test_C20_a_record_stops_opening_when_the_settings_change(
    closed_holdout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed_holdout.write_text(_record())
    assert calendar.holdout_opened()
    changed = tmp_path / "study.toml"
    changed.write_bytes((REPOSITORY / "config" / "study.toml").read_bytes() + b"\n# changed\n")
    monkeypatch.setattr(calendar, "SETTINGS_PATH", changed)
    with pytest.raises(calendar.HoldoutRecordError, match="other settings"):
        calendar.holdout_opened()


# Who may touch what, as paths below the repository.
_CALENDAR = "src/cvml/data/calendar.py"
_PANEL = "src/cvml/data/panel.py"
_DAILY = "src/cvml/data/daily.py"
_RECONCILE = "src/cvml/evaluate/reconcile.py"
_MANIFEST = "src/cvml/data/manifest.py"  # also the download script
_EQUITY = "src/cvml/data/equity.py"
_CHECKPOINT = "src/cvml/checkpoint.py"
# Names that open a data file, and the modules that may use them.
OPENERS = (
    "read_parquet",
    "scan_parquet",
    "read_ipc",
    "scan_ipc",
    "read_table",
    "ParquetFile",
    "ParquetDataset",
    "scan_pyarrow_dataset",
    "open_dataset",
)
_OPENING = {_CHECKPOINT, _CALENDAR, _DAILY, _EQUITY, _PANEL, _RECONCILE}
# The modules that may find the raw data folder.
_FINDING = {_MANIFEST, _CALENDAR, _DAILY, _EQUITY, _RECONCILE}
GUARDED_NAMES = {
    "published_signal_returns": {_CALENDAR, _RECONCILE},
    "_join_next": {_CALENDAR},
    "_read_columns": {_CALENDAR, _PANEL},
    "raw_panel_path": {_CALENDAR, _PANEL},
    "raw_daily_path": {_DAILY},
    "stock_path": {_EQUITY},
    "default_dir": _FINDING,
    "load_manifest": _FINDING,
    **dict.fromkeys(OPENERS, _OPENING),
}
# Any other function of this form stays in the module that defines it.
_RAW_PATH = re.compile(r"raw_\w+_path")
# A private name imported by Python code inside another kind of script.
_PRIVATE_IMPORT = re.compile(r"\bfrom\s+cvml[\w.]*\s+import\s+[^\n]*?(?<![\w.])(_(?!_)\w+)")
# Parts of the raw files' names and folders.
GUARDED_FILES = {
    "main_panel": {_CALENDAR, _PANEL, _MANIFEST},
    "monthly_main": {_CALENDAR, _PANEL, _MANIFEST},
    "daily_panel": {_DAILY, _MANIFEST},
    # Other files with bond returns of every month: nothing reads them.
    "returns_alt": {_MANIFEST},
    "mmn_price_based": {_MANIFEST},
    # The publisher's factor returns.
    "single_sort": {_RECONCILE, _MANIFEST},
}
# The raw folder written out, as a part of a path, and the variable that leads to it.
_RAW_FOLDER = re.compile(r"(?:^|/)raw(?:/|$)|data/raw")
_ROOT_VARIABLE = "CVML_ROOT"
_NAMING_THE_ROOT = {_MANIFEST, _PANEL, "scripts/box"}


def _used(source: str, guarded: dict[str, set[str]]) -> tuple[set[str], list[str]]:
    """The names a Python file refers to, and its strings other than docstrings."""
    tree = ast.parse(source)
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
    }
    names: set[str] = set()
    strings: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            imported = {alias.name for alias in node.names}
            names.update(imported)
            if "*" in imported and (node.module or "").endswith("calendar"):
                names.update(GUARDED_NAMES)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (str, bytes))
            and id(node) not in docstrings
        ):
            text = node.value if isinstance(node.value, str) else node.value.decode("latin-1")
            strings.append(text)
    # A name fetched with getattr is a string, and SQL names its reader inside one.
    names.update(word for text in strings for word in re.findall(r"\w+", text) if word in guarded)
    return names, strings


def _is_private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def _borrowed(source: str, where: str, modules: set[str]) -> set[str]:
    """The private names of other ``cvml`` modules that a Python file imports or uses."""
    tree = ast.parse(source)
    module = where.removeprefix("src/").removesuffix(".py").replace("/", ".")
    found: set[tuple[str, str]] = set()  # (module it belongs to, name)
    aliases: dict[str, str] = {}  # local name -> the cvml module it stands for
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            package = module.split(".")[: -node.level] if node.level else []
            origin = ".".join([*package, *([node.module] if node.module else [])])
            if origin.split(".")[0] != "cvml":
                continue
            for alias in node.names:
                if _is_private(alias.name):
                    found.add((origin, alias.name))
                if f"{origin}.{alias.name}" in modules:
                    aliases[alias.asname or alias.name] = f"{origin}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "cvml":
                    aliases[alias.asname or "cvml"] = alias.name if alias.asname else "cvml"

    def stands_for(node: ast.expr) -> str | None:
        if isinstance(node, ast.Name):
            return aliases.get(node.id)
        if isinstance(node, ast.Attribute) and (owner := stands_for(node.value)):
            return f"{owner}.{node.attr}"
        return None

    for node in ast.walk(tree):
        match node:
            case ast.Attribute(value=owner, attr=name):
                pass
            case ast.Call(
                func=ast.Name(id="getattr"), args=[owner, ast.Constant(value=str(name)), *_]
            ):
                pass
            case _:
                continue
        target = stands_for(owner)
        if target in modules and _is_private(name):
            found.add((target, name))
    if where == _PANEL:
        found.discard(("cvml.data.calendar", "_read_columns"))
    return {name for origin, name in found if origin != module}


def _trespasses(repository: Path) -> list[str]:
    """Every use in ``src/`` and ``scripts/`` of what that file may not touch.

    It stops accidents, not intent. It does not see a name built from pieces, a module
    under a second name (``d = daily; d._read_days``), a file reader it does not list,
    or code outside those two folders.
    """
    modules: set[str] = set()
    defined: dict[str, set[str]] = {}
    for path in (repository / "src").rglob("*.py"):
        parts = path.relative_to(repository / "src").with_suffix("").parts
        modules.add(".".join(parts).removesuffix(".__init__"))
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef) and _RAW_PATH.fullmatch(node.name):
                defined.setdefault(node.name, set()).add(path.relative_to(repository).as_posix())
    guarded = {**defined, **GUARDED_NAMES}

    found: set[str] = set()
    for path in sorted((repository / "src").rglob("*")) + sorted(
        (repository / "scripts").rglob("*")
    ):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        where = path.relative_to(repository).as_posix()
        source = path.read_text(errors="replace")
        first = source.split("\n", 1)[0]
        if path.suffix == ".py" or (first.startswith("#!") and "python" in first):
            names, strings = _used(source, guarded)
            borrowed = _borrowed(source, where, modules)
        else:
            names = {name for name in guarded if name in source}
            strings = [source]
            borrowed = set(_PRIVATE_IMPORT.findall(source))
        found.update(f"{where}: {name}" for name in borrowed)
        found.update(
            f"{where}: {name}"
            for name, allowed in guarded.items()
            if name in names and where not in allowed
        )
        found.update(
            f"{where}: {part}"
            for part, allowed in GUARDED_FILES.items()
            if where not in allowed and any(part in text for text in strings)
        )
        if where != _MANIFEST and any(_RAW_FOLDER.search(text) for text in strings):
            found.add(f"{where}: raw folder")
        if where not in _NAMING_THE_ROOT and any(_ROOT_VARIABLE in text for text in strings):
            found.add(f"{where}: {_ROOT_VARIABLE}")
    return sorted(found)


def test_C20_only_the_named_modules_reach_the_raw_data() -> None:
    assert _trespasses(REPOSITORY) == []


@pytest.mark.parametrize(
    ("where", "code", "what"),
    [
        (
            "src/cvml/models/protocol.py",
            "from cvml.data.calendar import published_signal_returns",
            "published_signal_returns",
        ),
        (
            "src/cvml/models/new.py",
            "from cvml.data import calendar\ncalendar.published_signal_returns('cs')",
            "published_signal_returns",
        ),
        (
            "src/cvml/models/new.py",
            "from cvml.data import calendar\ngetattr(calendar, 'published_signal_returns')",
            "published_signal_returns",
        ),
        ("src/cvml/models/new.py", "from cvml.data.calendar import *", "published_signal_returns"),
        ("scripts/new.py", "from cvml.data.calendar import _join_next", "_join_next"),
        ("src/cvml/evaluate/reconcile.py", "x = calendar._read_columns", "_read_columns"),
        ("src/cvml/data/daily.py", "path = raw_panel_path()", "raw_panel_path"),
        ("scripts/run", "#!/bin/sh\ncat data/raw/main_panel_2026.parquet", "main_panel"),
        ("scripts/new.py", "p = f'{root}/monthly_main/x.parquet'", "monthly_main"),
        ("src/cvml/data/panel.py", "p = 'stage1_daily_panel_2026.parquet'", "daily_panel"),
        ("src/cvml/data/panel.py", "p = 'returns_alt_2026.parquet'", "returns_alt"),
        (
            "src/cvml/data/calendar.py",
            "p = 'mmn_price_based_signals_2026.parquet'",
            "mmn_price_based",
        ),
        # Private names stay private.
        ("src/cvml/models/protocol.py", "from cvml.data.daily import _read_days", "_read_days"),
        ("src/cvml/models/new.py", "from cvml.data import daily\ndaily._read_days", "_read_days"),
        ("src/cvml/models/new.py", "import cvml.data.daily as d\nd._read_days", "_read_days"),
        ("src/cvml/models/new.py", "import cvml.data.daily\ncvml.data.daily._ENDS", "_ENDS"),
        ("src/cvml/models/new.py", "from ..data import daily\ndaily._wanted", "_wanted"),
        ("src/cvml/models/new.py", "from ..data.daily import _ends_of", "_ends_of"),
        ("scripts/new.py", "from cvml import data\ngetattr(data.daily, '_wanted')", "_wanted"),
        ("scripts/run", "#!/bin/sh\npython -c 'from cvml.data.daily import _wanted'", "_wanted"),
        ("src/cvml/data/panel.py", "from cvml.data.calendar import _join_next", "_join_next"),
        ("src/cvml/data/panel.py", "from cvml.data import calendar\ncalendar._keyed", "_keyed"),
        ("src/cvml/data/daily.py", "from cvml.data.calendar import _keyed", "_keyed"),
        # Only the named modules find the raw folder.
        (
            "src/cvml/models/protocol.py",
            "from cvml.data.daily import raw_daily_path",
            "raw_daily_path",
        ),
        ("src/cvml/models/new.py", "stock_path()", "stock_path"),
        ("scripts/new.py", 'default_dir().rglob("*.parquet")', "default_dir"),
        ("src/cvml/data/panel.py", "from cvml.data.manifest import load_manifest", "load_manifest"),
    ],
)
def test_C20_a_guarded_use_elsewhere_is_found(
    tmp_path: Path, where: str, code: str, what: str
) -> None:
    _plant(tmp_path, where, code)
    assert f"{where}: {what}" in _trespasses(tmp_path)


def _plant(repository: Path, where: str, code: str) -> None:
    """Copy the sources to ``repository`` and add ``code`` to the file ``where``."""
    for folder in ("src", "scripts"):
        shutil.copytree(
            REPOSITORY / folder,
            repository / folder,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    target = repository / where
    before = target.read_text() if target.exists() else ""
    target.write_text(f"{before}\n{code}\n" if before else f"{code}\n")


_MODEL = "src/cvml/models/protocol.py"
_SCRIPT = "scripts/new.py"
# The fixed list of test case C20: where each is planted, the code and what is found.
PLANTED = {
    "P1": (
        _MODEL,
        "from cvml.data.calendar import published_signal_returns",
        ["published_signal_returns"],
    ),
    "P2": (_MODEL, "from cvml.data.daily import raw_daily_path", ["raw_daily_path"]),
    "P3_import": (_MODEL, "from cvml.data.daily import _read_days", ["_read_days"]),
    "P3_attribute": (_MODEL, "from cvml.data import daily\ndaily._read_days", ["_read_days"]),
    "P4": (
        _MODEL,
        "from cvml.evaluate.reconcile import _published_factors",
        ["_published_factors"],
    ),
    "P5": (_MODEL, "import polars as pl\npl.read_parquet(path)", ["read_parquet"]),
    "P6": (
        _MODEL,
        """import polars as pl\npl.sql("SELECT prfull FROM read_parquet('x/*.parquet')")""",
        ["read_parquet"],
    ),
    "P7": (_SCRIPT, 'default_dir().rglob("*.parquet")', ["default_dir"]),
    "P8_variable": (
        _SCRIPT,
        'Path(os.environ["CVML_ROOT"]) / "data" / "raw"',
        ["CVML_ROOT", "raw folder"],
    ),
    "P8_written_out": (_SCRIPT, 'Path("data/raw").rglob("*.parquet")', ["raw folder"]),
    "P9_monthly": (_MODEL, 'p = "main_panel_2026.parquet"', ["main_panel"]),
    "P9_daily": (_MODEL, 'p = "stage1_daily_panel_2026.parquet"', ["daily_panel"]),
    "P9_factors": (_MODEL, 'p = "single_sort_extended_2026.parquet"', ["single_sort"]),
}


@pytest.mark.parametrize(("where", "code", "what"), PLANTED.values(), ids=PLANTED.keys())
def test_C20_a_planted_trespass_is_found(
    tmp_path: Path, where: str, code: str, what: list[str]
) -> None:
    _plant(tmp_path, where, code)
    assert _trespasses(tmp_path) == [f"{where}: {name}" for name in what]


def test_C20_a_harmless_text_is_not_reported(tmp_path: Path) -> None:
    _plant(tmp_path, _MODEL, 'note = "raw values kept"')
    assert _trespasses(tmp_path) == []


@pytest.mark.parametrize("name", OPENERS)
def test_C20_no_other_module_opens_a_data_file(tmp_path: Path, name: str) -> None:
    where = "src/cvml/models/new.py"
    _plant(tmp_path, where, f"import polars as pl\npl.{name}(path)")
    assert _trespasses(tmp_path) == [f"{where}: {name}"]


def test_C20_a_new_raw_path_stays_in_its_module(tmp_path: Path) -> None:
    _plant(tmp_path, "src/cvml/data/equity.py", "def raw_extra_path():\n    return None")
    assert _trespasses(tmp_path) == []
    other = tmp_path / "src/cvml/models/new.py"
    other.write_text("from cvml.data.equity import raw_extra_path\n")
    assert _trespasses(tmp_path) == ["src/cvml/models/new.py: raw_extra_path"]


def _developing_to(year: int, month: int):
    """The study settings with the development period ending in another month."""
    periods = CONFIG.periods
    development = replace(periods.development, last=Month(year, month))
    return replace(CONFIG, periods=replace(periods, development=development))


@pytest.mark.parametrize("last", [(2019, 1), (2019, 12)], ids=["one_month", "one_year"])
def test_C20_settings_cannot_move_the_lock_later(last: tuple[int, int]) -> None:
    config = _developing_to(*last)
    with pytest.raises(calendar.HoldoutRecordError, match="cannot end in"):
        calendar.returns_locked(pl.col("month"), config)
    with pytest.raises(calendar.HoldoutRecordError, match="cannot end in"):
        calendar.forward_returns(_around_holdout(), config)


def test_C20_settings_may_lock_earlier() -> None:
    result = calendar.forward_returns(_around_holdout(), _developing_to(2018, 6))
    june = 2018 * 12 + 6
    assert set(result.filter(pl.col("month") >= june)["status"]) == {"locked"}
    assert "locked" not in set(result.filter(pl.col("month") < june)["status"])
    assert result.filter(pl.col("month") >= june)["next_ret_vw"].is_null().all()


def test_C20_an_opened_holdout_serves_any_settings(closed_holdout: Path) -> None:
    closed_holdout.write_text(_record())
    result = calendar.forward_returns(_around_holdout(), _developing_to(2019, 12))
    assert "locked" not in set(result["status"])


def test_C20_the_record_is_the_one_under_results() -> None:
    repository = Path(__file__).resolve().parents[1]
    source = Path(calendar.__file__).resolve()
    assert source.parents[3] == repository
    assert 'parents[3] / "results" / "HOLDOUT_OPENED.json"' in source.read_text()


def _factor_file(folder: Path) -> Path:
    """An artificial file of published factor returns, 2018-11 to 2020-03."""
    months = [(2018, 11), (2018, 12), *((2019, m) for m in range(1, 13))]
    months += [(2020, 1), (2020, 2), (2020, 3)]
    keys = [
        (datetime(year, month, 28), signal, return_type)
        for year, month in months
        for signal in reconcile.SIGNALS
        for return_type in reconcile.RETURN_TYPES
    ]
    path = folder / "factors.parquet"
    pl.DataFrame(
        {
            "date": [date for date, _, _ in keys],
            "factor": [signal for _, signal, _ in keys],
            "return_type": [return_type for _, _, return_type in keys],
            "rating_type": ["all"] * len(keys),
            "leg": ["ls"] * len(keys),
            "weighting": ["vw"] * len(keys),
            "num_portfolios": [10] * len(keys),
            "return": [0.001 * (date.month + 1) for date, _, _ in keys],
        }
    ).write_parquet(path)
    return path


def test_C20_published_factor_returns_are_locked(closed_holdout: Path, tmp_path: Path) -> None:
    path = _factor_file(tmp_path)
    per_month = len(reconcile.SIGNALS) * len(reconcile.RETURN_TYPES)
    closed = reconcile.load_published(path)
    assert closed.height == 17 * per_month
    open_ = closed.filter(pl.col("month") <= DEVELOPMENT_END)
    late = closed.filter(pl.col("month") > DEVELOPMENT_END)
    assert open_.height == 2 * per_month and open_["published"].null_count() == 0
    assert late.height == 15 * per_month and late["published"].null_count() == late.height

    closed_holdout.write_text("{}")
    with pytest.raises(calendar.HoldoutRecordError):
        reconcile.load_published(path)

    closed_holdout.write_text(_record())
    opened = reconcile.load_published(path)
    assert opened.height == closed.height and opened["published"].null_count() == 0
    assert_frame_equal(opened.drop("published"), closed.drop("published"))


def test_C20_functions_without_returns_serve_none() -> None:
    panel = _around_holdout()
    for table in (calendar.next_month_status(panel), calendar.default_events(panel)):
        assert not [name for name in table.columns if "ret" in name]


@pytest.mark.parametrize(
    "signals",
    ["md_dur", "ret_vw", "my_model", ["cs", "my_model"], [], ["cs", "cs"], "val_ipr "],
)
def test_C20_published_signals_only(signals, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="distinct names among"):
        calendar.published_signal_returns(signals, tmp_path / "not_read.parquet")


def test_C20_published_signal_returns_cover_the_whole_period(tmp_path: Path) -> None:
    panel = _around_holdout()
    path = tmp_path / "panel.parquet"
    panel.write_parquet(path)
    result = calendar.published_signal_returns(list(calendar.PUBLISHED_SIGNALS), path)
    assert result.columns == [
        "cusip",
        "date",
        "month",
        "sze",
        "mcap_e",
        *calendar.PUBLISHED_SIGNALS,
        "status",
        "next_ret_vw",
        "next_tret",
        "next_rfret",
    ]
    assert result.height == panel.height
    assert "locked" not in set(result["status"])
    late = result.filter(pl.col("month") >= DEVELOPMENT_END, status="next_month")
    assert late.height > 0 and late["next_ret_vw"].null_count() == 0
    one = calendar.published_signal_returns("val_hz", path)
    assert_frame_equal(one, result.select(one.columns))


def _public_functions(module: ModuleType) -> set[str]:
    """``module.name`` of every public function: listed in ``__all__`` or defined there."""
    listed = {name for name in module.__all__ if callable(getattr(module, name))}
    defined = {
        name
        for name, value in vars(module).items()
        if inspect.isfunction(value)
        and value.__module__ == module.__name__
        and not name.startswith("_")
    }
    errors = {"HoldoutRecordError", "RowAccountError"}
    short = module.__name__.rsplit(".", 1)[-1]
    return {f"{short}.{name}" for name in (listed | defined) - errors}


def test_C20_every_public_function_is_accounted_for() -> None:
    """A new public function must be placed here, so that someone checks what it serves."""
    public = set().union(*map(_public_functions, (calendar, daily, equity, panel, reconcile)))
    # Hide every value after the development period while the holdout is closed.
    locked = {
        "calendar.forward_returns",
        "daily.convexity_check",
        "daily.next_prices",
        "daily.period_spreads",
        "panel.build_panel",
        "panel.load_panel",
        "reconcile.load_published",
    }
    # Cover the whole period, for the reconciliation only. The scan limits who may
    # use the first; the second returns summaries.
    reconciliation = {"calendar.published_signal_returns", "reconcile.rebuild"}
    # Serve no bond return, price, yield, credit spread or factor return of a
    # holdout month: paths, counts, bid-ask spreads, stock signals, whole-period
    # summaries, and calculations on a table the caller already has.
    no_locked_value = {
        "calendar.account",
        "calendar.default_events",
        "calendar.holdout_opened",
        "calendar.month_index",
        "calendar.next_month_status",
        "calendar.raw_panel_path",
        "calendar.returns_locked",
        "calendar.settings_hash",
        "daily.cost_summary",
        "daily.dealer_spread_by_year",
        "daily.estimate_convexity",
        "daily.half_spreads",
        "daily.main",
        "daily.raw_daily_path",
        "daily.spread_coverage",
        "equity.attach_equity",
        "equity.coverage",
        "equity.load_stock",
        "equity.main",
        "equity.stock_path",
        "panel.default_derived_dir",
        "reconcile.as_expected",
        "reconcile.long_short",
        "reconcile.main",
        "reconcile.reconcile",
        "reconcile.variant_bonds",
    }
    groups = (locked, reconciliation, no_locked_value)
    assert public == set().union(*groups)
    assert sum(map(len, groups)) == len(public), "a function is in two groups"
