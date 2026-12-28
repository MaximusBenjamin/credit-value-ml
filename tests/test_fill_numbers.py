"""The script that fills numbers from result files, and the numbers of ``checks.csv``."""

import csv
import functools
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import worlds

from cvml.synthetic import SyntheticSettings

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "results" / "checks.csv"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("fill_numbers", ROOT / "scripts/fill_numbers.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load()

TABLE = """universe,model,sharpe,months,verdict,edge
ig,l1,0.41234,132,,0.5
ig,m1,-0.5,132,no detectable edge,
hy,m1,1234.5,132,ML adds value,0.6
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "main.csv").write_text(TABLE)
    return tmp_path


def _one(row: str, column: str = "sharpe", spec: str = ".2f") -> str:
    return f"{{{{main.csv; {row}; {column}; {spec}}}}}"


def _run(root: Path, template: str, *flags: str, text: str = "out.md") -> int:
    (root / "template.md").write_text(template)
    return script.main([str(root / "template.md"), str(root / text), *flags], root=root)


def test_each_format_is_filled_and_the_result_passes_the_check(root: Path) -> None:
    template = (
        f"L1 {_one('universe=ig, model=l1')}, M1 {_one('model=m1, universe=ig', spec='.1%')}, "
        f"HY {_one('universe=hy', spec=',.1f')}: {_one('universe=hy', 'verdict', 's')}.\n"
    )
    assert _run(root, template) == 0
    assert (root / "out.md").read_text() == "L1 0.41, M1 -50.0%, HY 1,234.5: ML adds value.\n"
    assert _run(root, template, "--check") == 0


@pytest.mark.parametrize(
    ("placeholder", "reason"),
    [
        (_one("universe=xx"), "0 rows"),
        (_one("universe=ig"), "2 rows"),
        (_one("nothing=ig"), "no column 'nothing'"),
        (_one("universe=hy", "nothing"), "no column 'nothing'"),
        (_one("universe=ig, model=m1", "edge"), "is empty"),
        (_one("universe=hy", "verdict"), "could not convert"),
        (_one("universe"), "not column=value"),
        ("{{gone.csv; a=b; c; s}}", "can not read gone.csv"),
        ("{{main.csv; universe=hy; sharpe}}", "needs file; row; column; format"),
        ("{{main.csv; universe=hy; sharpe; .2f", "no closing"),
    ],
)
def test_a_placeholder_that_can_not_be_filled_fails_and_writes_nothing(
    root: Path, capsys: pytest.CaptureFixture[str], placeholder: str, reason: str
) -> None:
    for flags in ((), ("--check",)):
        assert _run(root, f"Edge: {placeholder}\n", *flags) == 1
        assert reason in capsys.readouterr().err
    assert not (root / "out.md").exists()


def test_a_value_with_a_comma_can_be_named(root: Path) -> None:
    value = "hindsight (bound, not usable in practice)"
    (root / "adapting.csv").write_text(f'of,universe,loss\n"{value}",ig,0.5\nfixed,ig,0.7\n')
    template = f"Loss {{{{adapting.csv; of={value}, universe=ig; loss; .2f}}}}\n"
    assert _run(root, template) == 0
    assert (root / "out.md").read_text() == "Loss 0.50\n"


@pytest.mark.parametrize("cell", ["nan", "NaN", "inf", "-inf"])
def test_a_cell_that_is_no_finite_number_is_not_written_as_one(
    root: Path, capsys: pytest.CaptureFixture[str], cell: str
) -> None:
    (root / "edge.csv").write_text(f"name,edge\nsmallest,{cell}\n")
    assert _run(root, "{{edge.csv; name=smallest; edge; .2f}}\n") == 1
    assert "not a finite number" in capsys.readouterr().err
    assert not (root / "out.md").exists()
    # As text it can still be put in.
    assert _run(root, "{{edge.csv; name=smallest; edge; s}}\n") == 0
    assert (root / "out.md").read_text() == f"{cell}\n"


def test_check_fails_when_the_text_is_out_of_date(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    template = f"Sharpe {_one('universe=hy')}\n"
    assert _run(root, template, "--check") == 1  # never written
    assert _run(root, template) == 0
    (root / "main.csv").write_text(TABLE.replace("1234.5", "1234.6"))
    assert _run(root, template, "--check") == 1
    assert "out of date" in capsys.readouterr().err
    assert (root / "out.md").read_text() == "Sharpe 1234.50\n"


@pytest.mark.parametrize(
    "text",
    [
        "The gap is 0.31.",
        "Turnover is 15%.",
        "It is 95 percent.",
        "A level of 15% is not 5%.",
        "Version 3.2008 of it.",
        "Over 132 months.",
        "The gap is -2.",
        "It costs $7.",
        "A sample of 2,008 bonds.",
        "See [the 40 cases](docs/a.md).",
    ],
)
def test_check_fails_on_a_number_that_comes_from_no_file(
    root: Path, capsys: pytest.CaptureFixture[str], text: str
) -> None:
    assert _run(root, f"First line.\n{text}\n") == 0
    assert _run(root, f"First line.\n{text}\n", "--check") == 1
    assert "line 2: the number" in capsys.readouterr().err


def test_constants_names_addresses_and_list_markers_are_no_numbers(root: Path) -> None:
    template = (
        "1. M1 and L1-complete use vol12 over 12 months, 2008-2018, holdout from 2019.\n"
        "2. A 95% interval, a test at 5%, 80% power.\n"
        "3. Data: CC BY 4.0, [the source](https://example.org/a/1234), https://doi.org/10.1/x2.\n"
    )
    assert script.loose_numbers(template) == []
    assert all(script.CONSTANTS.values()), "every constant has its reason"


def test_a_readme_is_written_and_checked_only_between_the_marks(root: Path) -> None:
    readme = root / "README.md"
    before, after = "# Study 1.0\n\n", "\n\nPython 3.12.\n"
    readme.write_text(f"{before}{script.START}\nNot there yet.\n{script.END}{after}")
    template = f"Sharpe {_one('universe=hy')}\n"
    assert _run(root, template, "--check", text="README.md") == 1
    assert _run(root, template, text="README.md") == 0
    written = f"{before}{script.START}\nSharpe 1234.50\n{script.END}{after}"
    assert readme.read_text() == written
    assert _run(root, template, "--check", text="README.md") == 0


@pytest.mark.parametrize("old", ["No marks.\n", "<!-- numbers:end -->\n<!-- numbers:start -->\n"])
def test_a_readme_without_its_marks_is_left_alone(root: Path, old: str) -> None:
    (root / "README.md").write_text(old)
    assert _run(root, "Text.\n", text="README.md") == 1
    assert (root / "README.md").read_text() == old


def _checks() -> list[dict[str, str]]:
    with CHECKS.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_every_check_names_a_test_that_exists() -> None:
    rows = _checks()
    assert len({row["name"] for row in rows}) == len(rows)
    for row in rows:
        file, test = row["made_by"].split("::")
        assert f"def {test.split('[')[0]}(" in (ROOT / file).read_text(), row["name"]


def test_c45_hy_bonds_a_month(monkeypatch: pytest.MonkeyPatch) -> None:
    """HY bonds a month on the panel that judges M2 against L1, and with four times its issuers."""
    counted = {}
    for suffix, times in (("", 1), ("_four_times", 4)):
        issuers = times * SyntheticSettings().n_issuers
        with monkeypatch.context() as patch:
            settings = functools.partial(SyntheticSettings, n_issuers=issuers)
            patch.setattr(worlds, "SyntheticSettings", settings)
            # Past the cache, which does not know the number of issuers.
            data = worlds.world.__wrapped__(
                worlds.CONFIG.base_seed, worlds.PLANTED_SD, "interactions"
            )
        hy = data.bonds.filter(worlds.rows_of(data, "hy"))
        # The months that are scored, so without the panel's first year.
        bonds = hy.filter(hy["month"].is_in(data.months)).group_by("month").len()["len"]
        counted[f"c45_hy_bonds_min{suffix}"] = bonds.min()
        counted[f"c45_hy_bonds_max{suffix}"] = bonds.max()
    print(f"\nHY bonds a month in C45: {counted}")
    written = {r["name"]: int(r["value"]) for r in _checks() if r["name"].startswith("c45_")}
    assert written == counted
