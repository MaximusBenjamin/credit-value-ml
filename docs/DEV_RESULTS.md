Written before the holdout was opened; [the paper](PAPER.md) is the final text.

# What the development results support

This covers return months 2008-01 to 2018-12. The holdout (2019 to 2025) was still closed when this
was written.

**In both investment grade (IG) and high yield (HY), the verdict will be "No detectable edge",
whatever the holdout shows.** The rule was fixed before any result of this study. It asks, among
other things, that the XGBoost portfolio earns more than zero after costs, and it does not in either
universe.

The models are L0 (classic least squares), L1 (ridge, the linear opponent), M1 (XGBoost) and M2 (a
small neural net). A gap is the yearly Sharpe ratio after costs of the first model minus that of the
second, unless stated otherwise.

The numbers come from [main.csv](../results/dev/main.csv),
[comparison.csv](../results/dev/comparison.csv) and
[after_the_fact.csv](../results/dev/after_the_fact.csv). The last one holds checks that were chosen
**after** the result was seen. They decide nothing, and their p-values are not corrected for the
number of checks.

[The other questions](#the-other-questions) has tables of its own:
[secondary_tests.csv](../results/dev/secondary_tests.csv),
[longonly.csv](../results/dev/longonly.csv),
[decomposition.csv](../results/dev/decomposition.csv),
[risk_control.csv](../results/dev/risk_control.csv),
[missing.csv](../results/dev/missing.csv),
[adapting.csv](../results/dev/adapting.csv),
[fit.csv](../results/dev/fit.csv) (the average error of M1),
[classification.csv](../results/dev/classification.csv) and
[attrition.csv](../results/dev/attrition.csv). None of them changes the verdict.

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
| Risk controlled by duration and spread | +0.08 | no interval | |
| Risk controlled by duration alone | +0.23 | no interval | |
| Models without account data | +0.23 | -0.08 to +0.53 | |

- **Two crisis months bring 74% of the summed return difference** between M1 and L1. They were
  picked because they add the most, so dropping them must shrink the gap.
- The difference in mean return is +2.5% a year with a p-value of 0.15. It is the Sharpe ratio that
  differs significantly, not the return.
- `not_just_exposure` is true because the rule asks only for a positive sign. The interval after the
  market and carry factors includes zero, so this sample does not show that the gap is more than
  exposure.
- **The gap depends on how risk is controlled.** The rule compares bonds of similar duration times
  spread (DTS, explained in question 3 below), and that gives +0.58. The two other controls in the
  table give much less. In IG the gap is -0.03 with DTS, +0.48 with duration and spread, and +0.03
  with duration alone. None of the gaps with another control has an interval, so none is evidence
  for or against a model. Under every control, both models still lose money after costs in both
  universes.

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
- **HY looks cheaper to trade than IG** in 23 of the 24 years from 2002 to 2025 in
  [cost_summary.csv](../results/cost_summary.csv): a median half-spread of 14.8 against 18.6 basis
  points in 2018. That table holds costs only, no returns. Many readers will expect the opposite.
  Longer maturities in IG may explain it, but that has not been checked: there is no table of
  half-spreads by maturity yet.

## The other questions

Seven more questions were fixed before any result of this study. **No answer shows that something
helps, and none changes the verdict.** All numbers are for 2008 to 2018 and, unless stated
otherwise, after costs.

Questions 1, 5, 6 and 7 are tested. Many tests give some lucky hits, so the p-values are corrected:
over eight tests of the Sharpe ratio (return divided by how much it swings) and, separately, over
four tests of how well a model fits. "Corrected p" below means this. A value under 0.05 counts as
significant. Questions 2, 3 and 4 and the check on vanished bonds are measurements. Their 95%
intervals are not corrected, and there are many of them, so one that leaves out zero is not a claim.

| Tested question | Compared | IG | Corrected p | HY | Corrected p |
|---|---|---|---|---|---|
| 1. Long-only portfolio | M1 minus L1 | 0.00 | 1.00 | -0.09 | 1.00 |
| 5. Settings chosen again every half year | M1 minus M1 with fixed settings | -0.04 | 0.086 | +0.24 | 0.035 |
| 6. Training on all past months | M1 on all months minus M1 | +0.23 | 1.00 | -0.17 | 1.00 |
| 7. Predicting classes | M1 on classes minus M1 | -0.15 | 1.00 | -0.04 | 1.00 |

The numbers are gaps in yearly Sharpe ratio. For question 1 the ratio uses the return above the
benchmark instead (the information ratio).

### 1. Does the edge survive without selling short?

**No edge is shown.** This portfolio only buys bonds, stays close to a benchmark of the larger bonds
in its universe, and has a limit on how much it trades. The gap between M1 and L1 is 0.00 in IG (95%
interval -0.55 to +0.55) and -0.09 in HY (-0.57 to +0.39). These intervals are wide: they rule out
neither a useful gain nor a real loss.

All four models end up behind the benchmark. M1 trails it by 0.7% a year in IG and 0.9% in HY, after
trading costs of 1.0% and 1.7%. The benchmark itself pays no costs in this comparison.

### 2. Is the return carry or spread change?

A bond's spread is the extra yield it pays over a Treasury bond. *Carry* is the income from that
spread, mostly pay for bearing credit risk. *Spread change* is the price gain when the spread
narrows, which is what a value signal hopes for.

| M1, % a year | IG | 95% interval | HY | 95% interval |
|---|---|---|---|---|
| Carry | +1.0 | +0.5 to +1.6 | +3.8 | +2.7 to +4.8 |
| Spread change | +3.1 | +0.4 to +5.7 | +2.1 | -1.7 to +5.9 |
| Defaults and very large moves | -0.5 | -1.4 to +0.4 | +1.1 | -1.2 to +3.5 |
| Not explained | -0.2 | -0.8 to +0.4 | -1.4 | -2.3 to -0.6 |
| Costs | -6.4 | -9.8 to -3.0 | -6.7 | -10.7 to -2.8 |
| Left after costs | -3.1 | -5.0 to -1.1 | -1.2 | -4.5 to +2.2 |

- **Costs take more than carry and spread change bring in together,** in both universes. In HY the
  spread change cannot be told apart from zero.
- L1 shows the same pattern with less spread change: carry of 0.9% and spread change of 2.7% in IG,
  3.4% and 0.9% in HY.
- In 2008 and 2009 carry, costs and spread change were all larger. M1's carry was 2.4% a year in IG
  and 6.2% in HY, against 0.7% and 3.2% in the other years. Its costs were 15.6% and 16.9%, against
  4.4% and 4.5%. Its spread change was 9.0% and 7.4%, but over only 24 months both intervals include
  zero. In HY in 2008 and 2009 the part that is not explained was -0.9% a year (-1.6 to -0.1).

### 3. Is DTS the better control of risk?

**That is not shown.** Duration says how strongly a bond's price reacts to a change in yield. DTS
multiplies it by the spread. The study compares bonds of similar DTS, so that a model cannot look
good just by buying riskier bonds. The alternative keeps duration and spread as two separate
numbers.

- **Forecasting risk:** duration and spread together forecast how much bond returns swing better
  than DTS did in 10 of 11 years, in both universes. The typical error, in monthly volatility, was
  1.8 against 2.3 percentage points in IG and 3.0 against 3.6 in HY.
- **Risk left over:** with DTS, the bonds M1 buys have a duration 3.4 years shorter than the bonds
  it sells in IG, and 2.0 years shorter in HY. With duration and spread, the difference is 0.0 and
  0.2 years. That control also leaves no more exposure to the market as a whole. DTS leaves less
  DTS, as it must.
- The main result keeps DTS, because that was fixed in advance. What the choice does to the gap is
  under [The high-yield gap is fragile](#the-high-yield-gap-is-fragile).

### 4. What do bonds with missing company accounts do?

The simple way out is to drop a bond when any input is missing. Here that would remove 61% of the
monthly bond observations in IG and 56% in HY. Among banks, insurers and other financial firms it
would remove 88% and 86%. The main result keeps them all.

| M1 against L1 | IG gap | 95% interval | HY gap | 95% interval |
|---|---|---|---|---|
| All bonds, all inputs (the main result) | -0.03 | -0.21 to +0.15 | +0.58 | +0.14 to +1.03 |
| All bonds, models without account data | -0.12 | -0.53 to +0.29 | +0.23 | -0.08 to +0.53 |
| Only bonds with every input, models trained on all bonds | +0.43 | +0.09 to +0.76 | +0.68 | +0.06 to +1.30 |
| Only bonds with every input, models trained on those alone | +0.13 | -0.18 to +0.44 | +0.70 | +0.19 to +1.20 |

- **Without account data the HY gap is smaller, and its interval includes zero.**
- **On bonds with every input, M1 is ahead of L1 in IG too.** The interval lies above zero only when
  both models learned from all bonds. When they learned from those bonds alone, it includes zero.
- For financial firms alone, dropping bonds leaves too little to judge HY: 19 months with a
  portfolio out of 132. In IG, with models trained on the bonds that remain, M1 is behind L1 there
  (-0.36, interval -0.67 to -0.05). On all IG financials the gap is +0.08 (-0.08 to +0.24).

### 5. Does it help to choose the settings again every half year?

**It is not shown that adapting helps.** M1 gets new settings, such as the depth of its trees, every
half year. The comparison model keeps one set, chosen once on 2005 to 2007. Both learn from new data
every month. The claim needs two passed tests, a rule older than any result: a better fit *and* a
better Sharpe ratio.

| M1 against fixed settings | IG | Corrected p | HY | Corrected p |
|---|---|---|---|---|
| Fit: how much larger the error of the fixed settings is | +0.03% | 0.94 | +0.9% | 0.087 |
| Gap in Sharpe ratio | -0.04 | 0.086 | +0.24 | 0.035 |

- **In HY the Sharpe ratio passes and the fit does not,** so the claim fails. The +0.24 also has a
  weakness that no test here sees: M1 is compared with one fixed choice, and that choice may have
  been unlucky.
- The fit test itself can be fooled. On made-up data in which nothing ever changed, it said "helps"
  in 5 of 50 runs for IG and in none of 50 for HY.
- **Do a date's own settings suit that date?** In IG they do a little better there than settings
  from other dates: the error is about 1.3% lower, with an interval above zero. On made-up data in
  which nothing ever changed, that interval also lay above zero in 2 of 50 runs for IG and 4 of 50
  for HY. In HY the interval includes zero, so this test shows no sign of it. That does not mean
  that nothing changed: with a large lasting change planted in made-up data, the interval lay above
  zero in only 0 of 10 runs for IG and 1 of 10 for HY.
- **This text does not say that M1 adapts to market regimes, although the first rule would have
  allowed the word in IG.** That rule asked only for the interval above zero, and
  `regime_word_allowed` in `adapting.csv` still shows its answer: yes for IG. A second condition, a
  significantly better fit, was added after the made-up data had shown how the tests behave and
  before this table was made. IG does not meet it (p = 0.94).

### 6. Does training on all past months help?

**That is not shown, and the fit is clearly worse.** M1 learns from the last 12 months and gives
recent months more weight. The variant learns from every month since 2002, all with equal weight.
Its error is 21% higher in IG and 39% higher in HY (corrected p below 0.001 in both). Its Sharpe
ratio is 0.23 higher in IG and 0.17 lower in HY, and neither gap is significant (corrected p =
1.00).

### 7. Is it better to predict classes than exact spreads?

**It is not shown that classification helps.** Instead of the exact spread, this variant of M1
predicts in which fifth of the market a bond's spread lies, from tight to wide. Its Sharpe ratio is
0.15 lower in IG and 0.04 lower in HY, and neither gap is significant (corrected p = 1.00). That
does not prove the two are equal. The 95% intervals leave room for a gain of up to 0.10 in IG and
0.53 in HY.

### What about bonds that vanish?

In about 12% of the bond-months that M1 holds in IG, and 10% in HY, the bond has no return for the
next month, and the main result leaves these out. This could hide losses, so the main comparison was
repeated in two ways.

| M1 against L1 | IG gap | Corrected p | HY gap | Corrected p |
|---|---|---|---|---|
| Main result | -0.03 | 0.75 | +0.58 | 0.031 |
| With the return to the next price within six months | -0.05 | 0.58 | +0.55 | 0.033 |
| Also with an assumed return for bonds never priced again | -0.05 | 0.57 | +0.61 | 0.010 |

**Neither changes the sign of a gap or whether it is significant.** The last row assumes a loss of
30% for HY bonds that were not close to maturity, and no gain or loss over Treasuries for the
others. It is a stress test, not an estimate. Here p is corrected for the two universes, as in the
main result.
