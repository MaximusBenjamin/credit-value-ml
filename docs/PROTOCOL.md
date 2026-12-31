# The rules of the study, and when they were fixed

The question, the decision rule, the periods and the settings were fixed before any return of a
model of this study was calculated. What was decided later is marked as later. Times are author
times in git, by the author's clock (UTC+1): when a change was written. Some changes joined the main
line later. For the rules, the settings and the code behind the first table that was at most five
hours, and before that table was made. For some tools, tests and pages, the first version of this
page among them, it was up to three days.

## The question

With identical bonds, inputs and information dates, does a flexible model of the fair credit spread
give a better corporate-bond value signal than a linear one, after measured trading costs and in a
portfolio one could hold?

Each universe, investment grade (IG) and high yield (HY), has one primary number: the yearly Sharpe
ratio of the XGBoost long-short portfolio minus that of the ridge one, both after costs. Portfolios
are value-weighted quintiles, neutral to duration-times-spread (DTS) and duration-adjusted, under
what the code calls protocol B. Sharpe ratios compare the two at equal risk.

## The six conditions

"ML adds value" needs all six, on the development period unless stated:

1. The primary number is positive, with a two-sided p-value of at most 0.05, Holm-corrected over
   the two universes.
2. The XGBoost portfolio earns more than zero after costs.
3. Not just carry: at equal risk, the part of the gap from spread changes and defaults is positive,
   with and without the unexplained part.
4. Not just market or carry exposure: after a regression on the credit market and a plain carry
   factor, the equal-risk gap still has a positive intercept.
5. The primary number is positive in the holdout.
6. It is positive with the return that starts in the next month.

Conditions 2 to 6 ask for the sign only. They can only make the claim harder. The test of
condition 1 is the equal-weighted cosine test, with 0.4 × months^(2/3) cosine terms, rounded down.

## The outcomes, one for each universe

| Verdict | When |
|---|---|
| ML adds value | all six conditions hold |
| ML earns more, but as carry or market risk | 1, 2, 5 and 6 hold, and 3 or 4 fails |
| No detectable edge | anything else. The confidence interval and the smallest edge the sample could have detected (at 80% power) are published |
| Invalid | a check that must never break fails. No performance number is published |

## The seven further questions

They never change the verdict.

1. Does the edge survive in a long-only, benchmark-relative portfolio with a turnover limit?
2. How much of each model's value return is carry and how much spread change, over time and in
   crises?
3. Is DTS a better risk control than duration plus spread?
4. What does dropping bonds with missing accounts do, especially for financials?
5. Does half-yearly retuning, to adapt to market regimes, beat settings fixed once before 2008?
6. Does training on all past months beat training on the last 12?
7. Does predicting the spread quintile beat predicting the spread, and if so, why?

Questions 2, 3 and 4 are measured, with intervals and no claim of significance. Questions 1, 5, 6
and 7 are tested on XGBoost, two-sided, by the Sharpe gap in both universes: eight tests,
Holm-corrected together. A yes to 5 or 6 also needs a better model fit, four tests corrected as a
second group. A yes to 7 also needs the same sign for the neural net.

## The periods

| Period | Return months |
|---|---|
| Warm-up | August 2002 to December 2007 |
| Development | January 2008 to December 2018, 132 months |
| Holdout, opened once | January 2019 to November 2025, 83 months |

## Which bonds

A bond counts in a month if its spread is above zero, it has a duration and its return type is the
ordinary one, so it is not in default. It is high yield if it is not flagged investment grade. A
universe has a portfolio in a month only if at least 50 bonds can be ranked.

## What the models see

| Inputs | Known as of |
|---|---|
| Bond: maturity, age, amount outstanding, callable and Rule 144A flags, rating flags, industry | the month of the bond row |
| Bond risk: two volatilities from daily returns | the same month, without its last trading day |
| Bond risk: 12-month volatility of the return over Treasuries | ending one month earlier |
| Issuer's equity: volatility, beta, momentum, dollar volume and the like | one month earlier |
| Issuer's accounts: book-to-market, leverage, profitability, growth and the like | one month earlier |

The full list is in `src/cvml/features/registry.py`. Banned is whatever contains the spread or price
being explained, or looks ahead: yields, spreads, DTS, prices and amounts valued at a price, the
publisher's value signals and unadjusted price-based signals, and anything about the next month.
Duration is banned too: calculated at the bond's own yield, together with maturity it gives away the
spread.

XGBoost, ridge and the neural net are given the same input columns: the trees read their values,
ridge and the net their ranks.

## Tuning and costs

Ridge, XGBoost and the neural net are tuned alike, each by the loss it is fitted with (squared
errors; for the net, one that gives large errors less weight): 100 settings, every January and July,
from earlier months only and never from a return. The first 25 settings are the same at every date.
Under protocol B a model trains on 12 months, the month it scores included, weights halving every 3
months, in five folds, with five different fold assignments. The five folds are groups of issuers,
so that no issuer is trained on and scored by the same model. Measured trading costs are taken off;
half and twice their size are shown beside them. The cost of a trade is half the bond's own dealer
bid-ask spread, or, where that is missing, half the median spread of a group of similar bonds.

## When each rule was fixed

| 2026 | What |
|---|---|
| 23 December, 17:40 | The test of the decision: equal-weighted cosine instead of Newey-West, which rejects too often in samples this short. The choice makes a claim harder |
| 23 December, 18:01 | The six conditions and the verdict (`src/cvml/evaluate/compare.py`). **The logic has not changed since**; a commit of 26 December, 11:48 adds the names of failed conditions and the verdict no holdout can change |
| 23 December, 21:08 to 21:46 | The inputs. Duration was taken out in the second step, because the tree model could read the spread from it better than ridge |
| 23 December, 23:41 | Last change of `config/study.toml`: periods, seeds, tuning, portfolio, significance level |
| 24 December, 23:54 | The signals of the development period are finished |
| 25 December, 03:03 | **The first table with a return of a model:** `main.csv`, `comparison.csv`, `monthly_long_short.csv` |

Also settled between 23 and 25 December, before that table: a held bond that still has a row but
can not be ranked is kept for up to three months, so that its loss counts, and one without a row is
sold at once; weights by market value at the
start of the return; the cost of a bond without a usable spread; where very large spread moves are
counted; two more tuning dates in 2007; how the question on quintiles is read; and a stricter test
of whether a date's own settings suit it, with new random draws.

## Decided after the first table

| 2026 | What | Why it can not have been chosen to help a result |
|---|---|---|
| 26 December | `after_the_fact.csv`: checks chosen after the result was seen | They decide nothing and are named so |
| 27 December, before `adapting.csv` was made | "Market regime" may only be said if the retuned settings also fit significantly better, not only if the interval of a date's own advantage lies above zero | It came from runs on made-up data (`results/regime_check.csv`) and only makes the claim harder. The column `regime_word_allowed` still shows the first rule |
| 28 December, before anything of the holdout was read or counted | A main series that lacks a month stops the run. A side series that lacks one is shown without numbers | It names no result and changes no number of 2008 to 2018 |
| 31 December, after the holdout was read | `results/holdout/after_the_fact.csv`: checks of the holdout chosen after it was read | They decide nothing and are named so |

## What a high-yield holdout result is taken to mean

Written on 27 December, before the holdout was opened. This repository can show only that it was
here on 29 December at 00:09, by the author date, an hour before the opening. The HY gap of 2008 to
2018 was +0.58. The verdict no longer depends on the holdout, because condition 2 fails in 2008 to
2018. What the holdout can show is whether the gap lasts.

| HY gap in 2019 to 2025 | Meaning |
|---|---|
| Positive, interval above zero | The gap lasted. XGBoost ranks HY bonds better than this ridge model. Still no edge under the rule |
| Positive, interval includes zero | Fits a real gap, and also luck. The question stays open |
| Zero or negative, interval includes zero | The 2008 to 2018 gap probably owed much to the crisis. Not proof that it was never there |
| Interval below zero | The gap reversed. Do not rely on it |

With 83 months the test is weak. From a simulation with the spread of the development returns, which
is not part of this repository:

| If the true gap is | Chance of a positive result | Chance that the interval lies above zero |
|---|---|---|
| 0.58, as measured | 99% | about 50% |
| 0.23, as without December 2008 and March 2009 | about 80% | about 10% |
| 0 | 50% | 2 to 3% |

## What this page can and can not prove

- The rule, the settings and the first tables are separate commits, in this order. The times are
  those of the author's computer; no outside service has stamped them.
- The holdout was opened on 29 December 2026 at 01:06. This page was written at 00:09 that day,
  with three sentences added at 00:30, and joined the main line afterwards, so in the history it
  stands after the opening; its author date shows when it was written. This line and the row of
  31 December came later.
- The history was rewritten once before publication. The commit ids changed, the order and the
  times did not.
- The holdout is not blind. Among other things, everybody knows roughly how credit markets did after
  2019, and average returns of the publisher's own factors over the whole period had been seen
  during the preparation. No holdout return of a model of this study had been.
- The lock on the holdout stops accidents, not intent: the raw files hold those years, and a record
  file opens it.
- Before publication some words on this page were corrected: what its times mean, what this
  repository can show about the table above, how the net is tuned, that training includes the scored
  month, and that a held bond without a row is sold at once. No rule, setting or number changed.
