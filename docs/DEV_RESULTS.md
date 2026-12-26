# What the development results support

This covers return months 2008-01 to 2018-12. The holdout (2019 to 2025) is still closed.

**In both investment grade (IG) and high yield (HY), the verdict will be "No detectable edge",
whatever the holdout shows.** The rule was fixed before any result. It asks, among other things,
that the XGBoost portfolio earns more than zero after costs, and it does not in either universe.

The models are L0 (classic least squares), L1 (ridge, the linear opponent), M1 (XGBoost) and M2 (a
small neural net). A gap is the yearly Sharpe ratio after costs of the first model minus that of the
second, unless stated otherwise.

The numbers come from [main.csv](../results/dev/main.csv),
[comparison.csv](../results/dev/comparison.csv) and
[after_the_fact.csv](../results/dev/after_the_fact.csv). The last one holds checks that were chosen
**after** the result was seen. They decide nothing, and their p-values are not corrected for the
number of checks.

## The verdict

| M1 against L1 | IG | HY |
|---|---|---|
| Gap | -0.03 | +0.58 |
| 95% interval | -0.21 to +0.15 | +0.14 to +1.03 |
| p-value, corrected for two universes | 0.75 | 0.031 |
| Yearly return of M1 after costs | -3.1% | -1.2% |
| Conditions that fail | significant gap, profit after costs, gap with next month's return | profit after costs |
| Smallest gap this sample reliably finds | none | 0.67 |

- **HY has a significant gap and still gets "No detectable edge".** That is the rule's name for
  every outcome that is not one of the two favourable ones. What failed in HY is profit after costs,
  not detection.
- `comparison.csv` keeps the label `pending holdout`, as the rule prescribes. Beside it,
  `failed_conditions` names what failed and `verdict_whatever_the_holdout` gives the verdict that no
  holdout can change. The holdout can still show whether the gap persists.
- **In IG this sample cannot guarantee detection of any gap**, however large, at the required 80%
  power. That is why `smallest_detectable_edge` is empty there. The interval is the better guide: it
  leaves little room for a gap above +0.15.

## The high-yield gap is fragile

| M1 against L1 in HY | Gap | 95% interval | p-value |
|---|---|---|---|
| As decided by the rule | +0.58 | +0.14 to +1.03 | 0.015 (0.031 corrected) |
| Without December 2008 and March 2009 | +0.23 | not tested | not tested |
| 2010 to 2018 only | +0.33 | -0.17 to +0.82 | 0.17 |
| Before costs | +0.31 | -0.12 to +0.74 | 0.14 |
| After the credit market and carry factors | +0.40 | -0.06 to +0.87 | |
| Each month scaled by the volatility before it | +0.40 | -0.004 to +0.81 | |
| Equal weights | +0.18 | -0.12 to +0.48 | 0.21 |
| Non-callable bonds only (9% of the bond-months) | +0.15 | -0.46 to +0.76 | 0.59 |
| Return that starts a month later | +0.56 | +0.03 to +1.09 | 0.040 |
| Without changes of the IG or HY flag | +0.57 | +0.08 to +1.06 | 0.028 |

- **Two crisis months bring 74% of the summed return difference** between M1 and L1. They were
  picked because they add the most, so dropping them must shrink the gap.
- The difference in mean return is +2.5% a year with a p-value of 0.15. It is the Sharpe ratio that
  differs significantly, not the return.
- `not_just_exposure` is true because the rule asks only for a positive sign. The interval after the
  market and carry factors includes zero, so this sample does not show that the gap is more than
  exposure.

## The simplest model is not beaten

| Gap after costs | IG | p-value | HY | p-value |
|---|---|---|---|---|
| M1 against L1 (the rule) | -0.03 | 0.75 | +0.58 | 0.015 |
| M2 against L1 | -0.19 | 0.021 | +0.06 | 0.77 |
| M1 against L0 | -0.30 | 0.21 | -0.14 | 0.76 |
| L1 against L0 | -0.28 | 0.14 | -0.72 | 0.13 |

- L0 has a higher Sharpe ratio after costs than M1 in both universes, though neither gap is
  significant. **The HY result is about XGBoost against this ridge model, not about machine learning
  against linear models in general.** A weak L1 may explain much of it.
- Parts of the period and returns before costs differ. In IG from 2010 to 2018, L0 is significantly
  ahead after costs, by 1.04 over M1 (p = 0.0005) and by 1.15 over L1 (p = 0.004). Before costs, M1
  is significantly ahead of L0 in IG (+0.47, p = 0.006).
- The other flexible model does not confirm it. After costs, M2 shows no gain in HY and is worse than
  L1 in IG. Before costs its gap over L1 in HY is +0.30 (p = 0.0497).
- M1 reads the inputs as they are, while L1 and M2 read ranks. The gap therefore mixes flexibility
  with the form of the inputs.
- L0 is not a like-for-like opponent: it is fitted within the month on the bonds it scores. The
  other models never see the issuer they score.

## Costs decide the result

| M1 against L1 | IG | HY |
|---|---|---|
| Gap in Sharpe ratio before costs | +0.18 (p = 0.002) | +0.31 (p = 0.14) |
| Gap in Sharpe ratio after costs | -0.03 (p = 0.75) | +0.58 (p = 0.015) |
| Gap in yearly return before costs | +0.5% (p = 0.09) | +2.8% (p = 0.15) |
| Gap in yearly return after costs | +0.2% (p = 0.52) | +2.5% (p = 0.15) |

- **In HY the gap in Sharpe ratio grows after costs while the return gap shrinks.** M1 pays more in
  costs than L1 (6.7% against 6.4% a year) but less for each unit of risk (costs divided by
  volatility after costs: 1.24 against 1.40). Its volatility also falls more once costs are taken
  off, from 6.4% to 5.4% against 4.9% to 4.6%, mostly because its costs move more with its return
  before costs (correlation 0.62 against 0.37).
- **All 20 portfolios lose money after costs**, between 0.5% and 6.0% a year. For the four models on
  all bonds, costs take 5.3% to 6.9% a year.
- **In IG, costs erase the gain of M1.** Its Sharpe ratio is clearly higher before costs and no
  higher after them.
- **Sharpe ratios below zero rank badly**, because more risk then makes the ratio look better. In
  IG, M1 loses less money than L1 and still has the lower Sharpe ratio. `after_the_fact.csv`
  therefore gives the return gap beside every gap in Sharpe ratio. Both HY ratios are below zero
  too (-0.21 for M1, -0.80 for L1). There M1 also loses less money than L1, so the ratio and the
  return rank the two alike.
- **The cost of borrowing bonds to sell them short is not included.** Real returns would be lower
  still. How that would change the gaps is unknown.
- **HY looks cheaper to trade than IG** in 23 of the 24 years of
  [cost_summary.csv](../results/cost_summary.csv): a median half-spread of 14.8 against 18.6 basis
  points in 2018. Many readers will expect the opposite. Longer maturities in IG may explain it, but
  that has not been checked: there is no table of half-spreads by maturity yet.
