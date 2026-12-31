"""The five figures, on tables the study's own functions make from artificial units."""

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import polars as pl
import pytest
from test_main_result import COMMIT, _main, _planted, _raw, _save, _written
from test_secondary import FEW, FIXED_DATE, _study_units

from cvml import checkpoint, figures, run_signals
from cvml.data import calendar, daily
from cvml.data.panel import build_panel
from cvml.evaluate import adapting, decompose_report

FOLDERS = {"development": "dev", "holdout": "holdout"}
NAMES = ("cumulative", "depth", "gaps", "parts_by_period", "sharpe_parts")
PARTS = ("carry", "spread_change", "default_missing", "unexplained", "costs")
# Every column a figure reads, by table.
NEEDED = {
    "monthly_long_short": ("universe", "bonds", "model", "month", "ret"),
    "main": ("universe", "bonds", "model", "leverage_for_target_volatility", "sharpe", *PARTS),
    "comparison": (
        *("universe", "arm", "against", "setting", "bonds", "n_months"),
        *("difference", "ci_low", "ci_high"),
    ),
    "chosen_settings": ("universe", "date", "run", "depth", "median_cs"),
    "decomposition": ("universe", "arm", "period", "total", *PARTS),
}


def _chosen_settings(root: Path, period: str) -> pl.DataFrame:
    """``chosen_settings.csv`` as :mod:`cvml.evaluate.adapting` builds it."""
    key = checkpoint.Key(COMMIT, "settings", "input", "folds")
    dates = sorted({study.month for study in run_signals.studies("m1", period, FEW)})
    arms = [("m1", dates, 0)]
    if period == "development":  # repeats are not run in the holdout
        repeats = [month.index for month in FEW.models.repeat_dates]
        arms += [(f"m1-repeat-{run}", repeats, run) for run in (1, 2)]

    def studied(arm: str, at: list[int], run: int) -> pl.DataFrame:
        for name, tables in _study_units(arm, at).items():
            checkpoint.write_unit(root / period / name, key, tables)
        return adapting.study_tables((root / period, key), arm, at, run, FEW)[0]

    trials = pl.concat([studied(*arm) for arm in arms])
    fixed = adapting.chosen(studied("m1-fixed", [FIXED_DATE], 0))
    spreads = pl.DataFrame(
        [
            {"universe": universe, "date": date, "median_cs": 0.01 + 0.0001 * (date % 24)}
            for universe in ("ig", "hy")
            for date in dates
        ]
    )
    return adapting.chosen_table(trials, fixed, spreads, adapting.SPACE)


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """A folder with ``results/dev`` and ``results/holdout`` of one artificial world."""
    root = tmp_path_factory.mktemp("figures")
    record = root / "record.json"
    fields = {"commit": "c", "opened_at": "now", "approved_by": "test"}
    record.write_text(json.dumps({**fields, "settings_hash": calendar.settings_hash()}))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(calendar, "HOLDOUT_RECORD", record)
        patch.setenv("CVML_COMMIT", COMMIT)
        panel = build_panel(_raw()[0])
        patch.setattr(decompose_report, "load_panel", lambda: panel)
        patch.setattr(daily, "_daily_file", lambda path: path or _raw()[1])
        for period in FOLDERS:
            _save(root, period, _planted(panel, period))
        job = _written(root, "development").parents[1]
        for period, folder in FOLDERS.items():
            assert _main(root, period, "--period", period) == 0
            listing = root / "results" / folder
            assert not decompose_report.main(["--period", period], listing_dir=listing, job_dir=job)
            table = _chosen_settings(root / "units", period)
            table.write_csv(job / "results" / folder / "chosen_settings.csv", float_precision=10)
    yield job


@pytest.fixture
def root(made: Path, tmp_path: Path) -> Path:
    """A copy of the tables that a test may change."""
    shutil.copytree(made / "results", tmp_path / "root" / "results")
    return tmp_path / "root"


def _tables(root: Path, name: str) -> dict[str, pl.DataFrame]:
    return {
        period: pl.read_csv(root / "results" / folder / f"{name}.csv", infer_schema_length=None)
        for period, folder in FOLDERS.items()
        if (root / "results" / folder / f"{name}.csv").exists()
    }


def _files(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def _texts(svg: bytes) -> str:
    found = ElementTree.fromstring(svg).iter("{http://www.w3.org/2000/svg}text")
    return "\n".join("".join(element.itertext()) for element in found)


def test_five_figures_of_both_periods_with_text_as_text_and_no_date(root: Path) -> None:
    assert figures.main([], root=root) == 0

    written = _files(root / "results" / "figures")
    assert sorted(written) == sorted(f"{name}.svg" for name in NAMES)
    for name, svg in written.items():
        assert b"<dc:date>" not in svg, name
        assert "Investment grade" in _texts(svg) and "High yield" in _texts(svg), name
        assert "holdout" in _texts(svg), name
    assert "Sum of monthly net returns, %" in _texts(written["cumulative.svg"])
    assert "non-callable bonds" in _texts(written["gaps.svg"])
    assert "spread change" in _texts(written["sharpe_parts.svg"])
    assert "Median spread, %" in _texts(written["depth.svg"])
    assert "2020" in _texts(written["parts_by_period.svg"])


def test_a_viewer_without_the_font_is_given_another_sans_serif(root: Path) -> None:
    assert figures.main([], root=root) == 0

    for name, svg in _files(root / "results" / "figures").items():
        texts = list(ElementTree.fromstring(svg).iter("{http://www.w3.org/2000/svg}text"))
        assert texts, name
        for element in texts:
            found = re.search(r"font-family: ([^;]+)", element.get("style", ""))
            assert found, (name, element.attrib)
            families = found[1].split(", ")
            assert families[0] == "'DejaVu Sans'" and families[-1] == "sans-serif", (name, found[1])


def test_the_same_tables_give_the_same_bytes_whatever_the_machine_is_set_to(
    root: Path, tmp_path: Path
) -> None:
    assert figures.main(["--pdf", str(tmp_path / "one")], root=root) == 0
    first = _files(root / "results" / "figures"), _files(tmp_path / "one")

    # Another process, with a user's own plot settings and another hash seed.
    settings = tmp_path / "settings"
    settings.mkdir()
    (settings / "matplotlibrc").write_text(
        "font.size: 20\nfont.family: serif\nsvg.fonttype: path\nsavefig.bbox: tight\n"
        "figure.facecolor: black\n"
    )
    code = "import sys; from pathlib import Path; from cvml import figures; "
    code += "sys.exit(figures.main(['--pdf', sys.argv[2]], root=Path(sys.argv[1])))"
    subprocess.run(
        [sys.executable, "-c", code, str(root), str(tmp_path / "two")],
        env={**os.environ, "MPLCONFIGDIR": str(settings), "PYTHONHASHSEED": "7"},
        check=True,
    )

    assert (_files(root / "results" / "figures"), _files(tmp_path / "two")) == first
    assert sorted(first[1]) == sorted(f"{name}.pdf" for name in NAMES)
    assert all(
        data.startswith(b"%PDF") and b"CreationDate" not in data for data in first[1].values()
    )


def test_without_holdout_tables_only_the_development_period_is_drawn(root: Path) -> None:
    holdout = root / "results" / "holdout"
    for path in holdout.iterdir():
        path.unlink()
    (holdout / "signals.json").write_text("{}")  # the folder alone opens nothing

    assert figures.main([], root=root) == 0

    for name, svg in _files(root / "results" / "figures").items():
        assert "holdout" not in _texts(svg), name
        assert "2020" not in _texts(svg), name


@pytest.mark.parametrize("folder", FOLDERS.values())
@pytest.mark.parametrize("table", NEEDED)
def test_a_missing_table_is_named(root: Path, folder: str, table: str) -> None:
    (root / "results" / folder / f"{table}.csv").unlink()

    with pytest.raises(FileNotFoundError, match=f"{folder}/{table}.csv"):
        figures.main([], root=root)

    assert not (root / "results" / "figures").exists()


@pytest.mark.parametrize(
    ("table", "column"), [(table, column) for table, needed in NEEDED.items() for column in needed]
)
def test_a_missing_column_is_named(root: Path, table: str, column: str) -> None:
    path = root / "results" / "holdout" / f"{table}.csv"
    pl.read_csv(path, infer_schema=False).rename({column: "renamed"}).write_csv(path)

    with pytest.raises(ValueError, match=rf"holdout/{table}.csv: no column {column}$"):
        figures.main([], root=root)

    assert not (root / "results" / "figures").exists()


def test_a_missing_row_is_named(root: Path) -> None:
    path = root / "results" / "dev" / "comparison.csv"
    table = pl.read_csv(path, infer_schema=False)
    table.filter(pl.col("setting") != "equal_weights").write_csv(path)

    with pytest.raises(ValueError, match=r"dev/comparison\.csv: 0 rows with .*equal_weights"):
        figures.main([], root=root)


def test_tables_by_an_unknown_period_or_none_are_refused(made: Path) -> None:
    for draw, names in figures._FIGURES.values():
        tables = [_tables(made, name) for name in names]
        misnamed = [{"dev": given["development"]} for given in tables]
        mixed = [{"dev": given["development"], "holdout": given["holdout"]} for given in tables]
        for given in (misnamed, mixed):
            with pytest.raises(ValueError, match=r"unknown period dev;.*development and holdout"):
                draw(*given)
        with pytest.raises(ValueError, match="no table"):
            draw(*[{}] * len(names))


def test_cumulative_adds_up_the_returns_at_equal_risk(made: Path) -> None:
    monthly, main = _tables(made, "monthly_long_short"), _tables(made, "main")
    figure = figures.cumulative(monthly, main)

    for ax, universe in zip(figure.axes, ("ig", "hy"), strict=True):
        for line, model in zip(ax.lines[:2], ("l1", "m1"), strict=True):
            steps = np.diff(line.get_ydata(), prepend=0)
            assert len(steps) == 132 + 83
            keys = {"universe": universe, "bonds": "all", "model": model}
            for period, here in (("development", steps[:132]), ("holdout", steps[132:])):
                scale = main[period].filter(**keys)["leverage_for_target_volatility"].item()
                returns = monthly[period].filter(**keys).sort("month")["ret"].to_numpy()
                np.testing.assert_allclose(here, returns * scale * 100)
                # Equal risk: each period of each portfolio has 5% a year.
                assert np.std(here, ddof=1) * np.sqrt(12) == pytest.approx(5, abs=1e-5)
            # The last month of development ends where the holdout's line stands.
            assert line.get_xdata()[131] == pytest.approx(2019)
        assert list(ax.lines[-1].get_xdata()) == [2019, 2019]


def test_gaps_shows_every_row_or_says_how_few_months_it_has(made: Path) -> None:
    comparison = _tables(made, "comparison")
    figure = figures.gaps(comparison)

    panels = [(p, u) for p in FOLDERS for u in ("ig", "hy")]
    short_rows = 0
    for ax, (period, universe) in zip(figure.axes, panels, strict=True):
        rows = comparison[period].filter(universe=universe, arm="m1", against="l1")
        assert rows.height == 6
        full = rows.filter(pl.col("difference").is_not_null())
        drawn = sorted(
            (bars.lines[0].get_xdata()[0], *bars.lines[2][0].get_segments()[0][:, 0])
            for bars in ax.containers
        )
        np.testing.assert_allclose(
            drawn, sorted(full.select("difference", "ci_low", "ci_high").rows())
        )
        # This world has few non-callable bonds, so the study leaves that row blank.
        months = 132 if period == "development" else 83
        short = rows.filter(pl.col("difference").is_null())
        assert [text.get_text() for text in ax.texts] == [
            f"too few bonds ({n} of {months} months)" for n in short["n_months"]
        ]
        assert [text.get_position()[1] for text in ax.texts] == [4] * short.height
        short_rows += short.height
    assert short_rows == 4


def _stacks(ax: object) -> tuple[np.ndarray, np.ndarray]:
    """The sum of the bars at each position, and the diamonds."""
    heights = np.array([[bar.get_height() for bar in bars] for bars in ax.containers])
    assert heights.shape[0] == len(PARTS)
    (diamonds,) = [line for line in ax.lines if line.get_marker() == "D"]
    return heights.sum(axis=0), np.asarray(diamonds.get_ydata(), dtype=float)


def test_the_parts_of_every_bar_add_up_to_its_diamond(made: Path) -> None:
    main, decomposition = _tables(made, "main"), _tables(made, "decomposition")

    for ax, universe, period in zip(
        figures.sharpe_parts(main).axes,
        ("ig", "hy") * 2,
        ("development",) * 2 + ("holdout",) * 2,
        strict=True,
    ):
        sums, diamonds = _stacks(ax)
        rows = main[period].filter(universe=universe, bonds="all")
        sharpe = dict(rows.select("model", "sharpe").iter_rows())
        np.testing.assert_allclose(diamonds, [sharpe[m] for m in ("l0", "l1", "m1", "m2")])
        np.testing.assert_allclose(sums, diamonds, atol=1e-8)

    windows = [
        (period, window)
        for period in FOLDERS
        for window in decomposition[period]["period"].unique(maintain_order=True)
    ]
    assert ("development", "2008-09") in windows and ("holdout", "2020") in windows
    for ax, universe in zip(figures.parts_by_period(decomposition).axes, ("ig", "hy"), strict=True):
        sums, diamonds = _stacks(ax)
        totals = [
            decomposition[period].filter(universe=universe, arm=arm, period=window)["total"].item()
            for period, window in windows
            for arm in ("l0", "l1", "m1", "m2")
        ]
        np.testing.assert_allclose(diamonds, np.array(totals) * 100)
        np.testing.assert_allclose(sums, diamonds, atol=1e-6)


def test_depth_draws_the_chosen_setting_and_the_range_of_the_repeats(made: Path) -> None:
    chosen = _tables(made, "chosen_settings")
    figure = figures.depth(chosen)
    dev = chosen["development"]

    for ax, universe in zip(figure.axes[:2], ("ig", "hy"), strict=True):
        line = ax.lines[0]
        retuned = pl.concat(chosen.values()).filter(universe=universe, run="retuned")
        retuned = retuned.unique("date", keep="first", maintain_order=True).sort("date")
        assert retuned.height < sum(
            t.filter(universe=universe, run="retuned").height for t in chosen.values()
        )  # a date of both periods is drawn once
        np.testing.assert_allclose(line.get_ydata(), retuned["depth"])
        assert np.all(np.diff(line.get_xdata()) == 0.5)

        repeated = dev.filter(universe=universe).filter(
            pl.col("date").is_in(dev.filter(run="repeat-1")["date"].implode())
        )
        spans = repeated.group_by("date").agg(low=pl.col("depth").min(), high=pl.col("depth").max())
        (bars,) = ax.collections
        drawn = sorted(tuple(segment[:, 1]) for segment in bars.get_segments())
        assert drawn == sorted(spans.select("low", "high").rows())


@pytest.mark.parametrize("inside", ["results/pdf", "."])
def test_pdf_is_not_written_into_the_repository(
    root: Path, inside: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        figures.main(["--pdf", str(root / inside)], root=root)

    assert "inside the repository" in capsys.readouterr().err
    assert not list(root.rglob("*.pdf")) and not (root / "results" / "figures").exists()
