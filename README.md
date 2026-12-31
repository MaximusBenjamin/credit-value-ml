# credit-value-ml

Does machine learning judge the value of US corporate bonds better than a linear model? This study
asks it on public data only. It is a replication of the author's work on valuing corporate bonds
during an internship at Northern Trust. None of the firm's data, code or results are in it, and the
firm did not take part in it or approve it. The approach was rebuilt from scratch, without reusing
any of the original code, on a new dataset and with the same main techniques. It is not a
like-for-like replication: the data, the inputs and parts of the design differ, so its numbers need
not match that work. The introduction of [the paper](docs/PAPER.md) says more.

## The question

With the same bonds, the same columns of information and the same dates on which each was known,
does a flexible model of the fair credit spread give a better value signal than a linear one, after
measured trading costs and in a portfolio one could hold? The tree model reads the values of the
columns; ridge and the neural net read their ranks.

Further questions, on a long-only portfolio, carry, risk control, missing accounts, retuning, the
training window and predicting spread quintiles, never change that verdict.

## The method in short

- **Data.** US corporate bonds by month, August 2002 to November 2025, with the equity and account
  signals of their issuers. Investment grade (IG) and high yield (HY) are studied separately.
- **Fair spread.** A model explains each bond's spread from its terms, its risk and its issuer. No
  price, yield, spread or duration is an input, nor anything calculated from their level. How much
  the bond's price *moved* is one: two inputs measure its volatility within the month, and one over
  the 12 months before. A bond that pays more than the model says is cheap.
- **Models.** Ridge regression with splines is the linear opponent; gradient-boosted trees
  (XGBoost) are the main flexible model. A small neural net and a classic least-squares fit are
  shown beside them.
- **Same information.** The model that scores a bond is fitted on other issuers, over 12 months, the
  month it scores included. Ridge, XGBoost and the net are tuned alike, every half year, from
  earlier months and never from a return.
- **Portfolio.** Every month, long the cheapest fifth and short the dearest, weighted by market
  value and neutral to duration-times-spread. Returns are over duration-matched Treasuries, less
  half the measured bid-ask spread on each trade. The cost of borrowing bonds to sell them short is
  not included.
- **The one number.** The yearly Sharpe ratio of the XGBoost portfolio minus that of the ridge
  portfolio, both after costs, per universe. So the two are compared at equal risk.
- **Periods.** 2008 to 2018 is for development. 2019 to 2025 is the holdout, which the code keeps
  locked until it is opened once. It is closed to tuning but not blind: among other things, how
  credit markets behaved in those years is widely known. There is one exception to the lock. To
  check the data against the publisher's factor returns, one function reads bond returns of the
  whole period, beside only the publisher's own value signals and spread and two market values of
  each bond. So [results/reconciliation.csv](results/reconciliation.csv) shows mean factor returns
  that include the holdout.

"Machine learning adds value" is said of a universe only if all of these hold, fixed before any
result of this study ([docs/PROTOCOL.md](docs/PROTOCOL.md) says when each rule was fixed):

1. The gap in Sharpe ratio is positive and significant at 5% in the development period, corrected
   for testing two universes.
2. The flexible portfolio itself earns more than zero after costs.
3. The gap is not just carry: it is also there in the part of the return from spread changes and
   defaults.
4. It is not just exposure to the credit market or to a plain carry factor.
5. It is positive in the holdout.
6. It is positive when each return starts from a price of the next month, when every signal was
   known.

If not, the study says either that the gain is carry or market risk, or that it detected no edge,
and then gives the interval and the smallest edge the sample could have detected. In investment
grade there is no such edge to give: this sample cannot guarantee detection of any gap. Only an
investment-grade flag is public, so nothing here is a claim about value within a rating notch.

## Results

<!-- numbers:start -->
By a rule fixed before any of its results, the verdict is **"No detectable edge"** in both universes. From
2008 to 2018 the XGBoost and the ridge portfolio both lose money after costs. In investment grade
their Sharpe ratios after costs cannot be told apart. In high yield that of XGBoost is higher: the
gap is +0.58 (95% interval +0.14 to +1.03) in those years and +0.43 (+0.05 to +0.81) in the
holdout, 2019 to 2025. The p-values, corrected for the two universes, are 0.031 and 0.062. That gap is
fragile. From 2008 to 2018 it owes much to two months of the financial crisis, and it shrinks when
risk is controlled in another way, without account data, or among bonds of non-financial firms
alone. None of these four drops was itself tested.
<!-- numbers:end -->

The whole study, with its limits, is in [the paper](docs/PAPER.md).

The development period already settles the verdict, "No detectable edge" in both universes. What
those results support, and what they do not, is in [docs/DEV_RESULTS.md](docs/DEV_RESULTS.md).

## Run the example

A small run of the same path on made-up data. It needs [uv](https://docs.astral.sh/uv/) and Python
3.12, which `uv` fetches itself if it is missing, and no download of data, no GPU and no other machine.

```sh
git clone https://github.com/MaximusBenjamin/credit-value-ml.git
cd credit-value-ml
uv sync
uv run python -m cvml.demo
```

It builds an artificial panel, fits the linear and the tree model with fixed settings, sorts, takes
off costs and prints the gap in Sharpe ratio with its interval. It took about a minute and a half on
a 14-core Mac and ends like this:

```text
MADE-UP DATA. Yearly Sharpe ratio of the long-short portfolio over 48 months,
net of trading costs:

universe     L1     M1   M1 - L1   95% interval
IG         0.85   0.63     -0.22   -0.85 to 0.40
HY         1.71   2.11      0.40   -0.77 to 1.57
```

`L1` is the ridge model and `M1` is XGBoost. The numbers can differ a little on another system.
**The data are invented, so the numbers say nothing about real bonds.**

The tests run with `uv run pytest`, in about half an hour on the same Mac; those that need the data
or a GPU are skipped. See [tests/README.md](tests/README.md).

## Get the data

No data file is in this repository. This downloads the pinned public files, about 5.6 GB, into
`data/raw/` and checks each against its hash:

```sh
uv run python -m cvml.data.manifest fetch
```

The files and their columns are described in [docs/DATA.md](docs/DATA.md). The full study needs a
Linux machine with an NVIDIA GPU and about 44 GB of memory, and takes days. Which module does what,
and in which order a result is made, is in [docs/README.md](docs/README.md).

## Sources and citations

| Source | Used for | Terms |
|---|---|---|
| [Open Source Bond Asset Pricing](https://openbondassetpricing.com), Hugging Face [`OpenBondAssetPricing/CorporateBonds`](https://huggingface.co/datasets/OpenBondAssetPricing/CorporateBonds), commit `a287eef0d09d12bd37d9d176fb9e39d6389b6e8a` | all bond data | data [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the publisher's own code is MIT |
| [Open Source Asset Pricing](https://www.openassetpricing.com), Hugging Face [`OpenSourceAP/CrossSection`](https://huggingface.co/datasets/OpenSourceAP/CrossSection), commit `ad1dfba5a6d80c4ce53ce6b8127f5a949dda1e40` | stock signals | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

- Dickerson, A., Robotti, C., & Rossetti, G. (2026). The Corporate Bond Factor Replication Crisis.
  Working paper, arXiv [2604.07880](https://arxiv.org/abs/2604.07880).
- Chen, A. Y., & Zimmermann, T. (2022). Open Source Cross-Sectional Asset Pricing. *Critical
  Finance Review* 11(2), 207-264. <https://doi.org/10.1561/104.00000112>

The test that decides the study is the equal-weighted cosine test of Lazarus, Lewis, Stock and
Watson (2018), *Journal of Business & Economic Statistics* 36(4).

The code of this repository is under the [MIT licence](LICENSE).
