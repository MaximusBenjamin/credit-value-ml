# Can machine learning value corporate bonds better than a linear model?

A replication of internship work on US corporate bonds, on public data only

Maximus Bakker

## Abstract

By a rule fixed before any of its results, this study does not show that it can: in investment grade (IG) and in high yield (HY), the verdict is "No detectable edge". The rule also asks for a profit, and from 2008 to 2018 the portfolios of the flexible model, XGBoost, and of the linear one, ridge, both lose money after trading costs. The study replicates, on public data only, the author's work on valuing corporate bonds during an internship at Northern Trust; none of the firm's data, code or results are in it. It explains credit spreads, buys the cheapest fifth of the bonds, sells the dearest fifth short, and compares yearly Sharpe ratios (return divided by volatility) after costs. In these years the gap of XGBoost over ridge is -0.03 in IG. In HY it is +0.58 (95% interval +0.14 to +1.03), significant but fragile. Two crisis months bring most of the difference in return, the gap is far smaller under two other controls of risk, a comparison without a test, and without account data its interval includes zero. Among bonds of non-financial firms alone it is +0.03. In those years the simplest model, least squares within the month, is not beaten after costs. In the holdout, the years 2019 to 2025 that were kept apart until the end, the HY gap is +0.43 (+0.05 to +0.81), so it showed up again, still without an edge by the rule. Its p-value there, corrected for the two universes, is 0.062.

## 1 Introduction

A corporate bond pays more than a Treasury bond of the same maturity. The extra yield is its *credit spread*. Part of it pays for the risk that the company fails, part for how hard the bond is to sell, and part may simply be a mistake of the market. An investor who can tell the last part from the others can buy bonds that are cheap and avoid those that are dear. This is value investing in credit.

To find the mistake one needs a *fair spread*: what a bond with these terms, from this company, should pay. The usual tool is a linear regression. But a fair spread is hardly linear. A year of maturity matters more for a weak company than for a strong one, and leverage may not matter until it is high. In Merton (1974), for a given maturity, the premium depends on how volatile the firm is and on its debt relative to its value, and that formula is not linear. So a flexible model that finds curves and interactions by itself should have an advantage. The question of this paper is whether that advantage reaches the portfolio:

> With the same bonds, the same input columns and the same dates, does a flexible model of the fair spread give a better value signal than a linear one, after measured trading costs and in a portfolio one could hold?

The flexible model is XGBoost, a method that adds up many small decision trees. The linear one is ridge regression, which is least squares with a brake on large coefficients. Investment grade (IG), the safer half of the market, and high yield (HY), the riskier one, are judged separately. So there are two answers and no combined one.

**Where this study comes from.** It is a replication, on public data, of the author's work on valuing corporate bonds during an internship at Northern Trust. The approach was rebuilt from scratch, without reusing any of the original code, on a new dataset and with the same main techniques: predict the spread a bond should pay, buy the bonds that pay more, sell those that pay less, compare machine learning with a linear model and classification with regression, tune with Optuna, and split the return into carry and spread change. It is not a like-for-like replication. The data, the inputs and parts of the design differ. The earlier work left out trading costs, and its models did not always see the same bonds or inputs; here costs are measured, and the linear and the flexible model get the same bonds and columns. So the numbers here need not match that work, and a difference has no single cause. None of the firm's data, code or results are in this study, and the firm did not take part in it or approve it.

**The finding.** By the rule of this study there is no detectable edge in either universe. Four things stand behind that sentence:

- *Both portfolios lose money after costs.* From 2008 to 2018 the XGBoost portfolio returns -3.1% a year in IG and -1.2% in HY.
- *In IG, costs erase the gain of XGBoost.* Its Sharpe ratio (return divided by volatility) in these years is clearly higher than that of ridge before costs and no higher after them.
- *In HY, the gap over ridge is significant and fragile.* It depends on two months of the crisis, on how risk is controlled, on the data from company accounts, and on having financial and other firms in one portfolio. The gap is smaller in each of these four checks, but none of the drops was itself tested.
- *The simplest model is not beaten in these years.* A least squares fit within each month has a higher Sharpe ratio after costs than XGBoost in both universes, though neither difference is significant. It is fitted on the very bonds it scores, which the other models are not.

In the holdout the HY gap showed up again, still without an edge by the rule. The gain in IG before costs did not.

**The closest work.** That value works in credit is not new. Correia, Richardson and Tuna (2012) find that spreads take in information about default with a delay, which points to a role for value investing. Houweling and van Zundert (2017) and Israel, Palhares and Richardson (2018) study value factors, which are portfolios that favour cheap bonds, and other characteristics of corporate bonds, and Bartram, Grinblatt and Nozawa (2025) show that a bond's book-to-market ratio predicts its return.

A second group uses machine learning to forecast bond returns directly. Bali, Goyal, Huang, Jiang and Wen (2020) and Feng, He, Wang and Wu (2025) report clear gains in predicting returns, and Bell, Kakhbod, Lettau and Nazemi (2026) use a model that can be read and find nonlinear relationships and interactions. A related paper, Kelly, Palhares and Pruitt (2023), models returns with a few factors whose loadings change over time. Trading costs can undo such gains: Qiao, Shi and Zhu (2025) find that costs take 60 to 80% of the gains of machine learning portfolios of corporate bonds, because these trade so much, and Ivashchenko and Kosowski (2024) that bond strategies with high turnover can take in little money before costs use up the return. This study differs in what the model learns: it explains today's spread and is never fitted to a return.

Two papers are closest to this one. 't Hoen, Houweling and Messow (2025) build a value factor from an ensemble of machine learning methods. It earns less from taking risk and more from repricing than existing value factors, and has the highest returns after costs. The portfolios here lose money after costs from 2008 to 2018, and this study cannot say why the two differ. Imagawa (2026) compares a weighted linear regression with tree models on IG bonds. On bonds they have not seen, boosted trees explain spreads best, but a better fit does not clearly go with a better investment. Comparing a bond with the bonds that the trees find similar tends to do better than the value the model gives it. That paper names issuer accounts, equity information and trading costs as work still to do.

For stocks, Geertsema and Lu (2023) find that machine learning values companies more accurately than traditional models, and that the prices of cheap and dear stocks then move towards that value.

The third group explains spreads for their own sake. Collin-Dufresne, Goldstein and Martin (2001) find that the variables theory asks for explain only a limited part of the changes in spreads, and that what is left moves together. Gilchrist and Zakrajšek (2012) split the spread into expected default and a remainder. Both are a warning for this study: what a model leaves unexplained is not all mispricing.

**What is different here.** This study uses only public data, covers IG and HY, gives the linear and the flexible model the same columns, including the issuer's equity and accounts, charges measured costs, and fixed its rule for the answer before the first return of one of its models was calculated. None of these is new by itself.

The paper goes on with the data (Section 2) and the method (Section 3). Section 4 gives the main result, Section 5 how far it holds, Section 6 seven further questions, Section 7 the limits and Section 8 the conclusion.

## 2 Data

**Bonds.** All bond data come from Open Source Bond Asset Pricing, the project behind Dickerson, Robotti and Rossetti (2026). It cleans TRACE, the public record of US corporate bond trades, and gives one row for each bond and month, from August 2002 to November 2025: returns, spreads, a rating flag, terms and dealer prices. A second file has one row for each bond and trading day. That paper is also a warning. It shows that errors in transaction prices can enter both a signal and the return the signal is judged on, which is why the rule below has its sixth condition. It also shows that some studies filter returns with knowledge of the future. Once both are corrected, most published factors earn nothing significant beyond the bond market. Value factors based on the credit spread are among the few that do, with about half their premium.

**Issuers.** The equity and account signals of the companies come from Open Source Asset Pricing (Chen and Zimmermann, 2022), which reproduces published predictors of stock returns. They are joined to the bonds through the stock identifier in the bond file.

Both sources are free to download under CC BY 4.0. [DATA.md](DATA.md) lists the files with their hashes and columns.

**Which bonds count.** A bond is in the study in a month if its spread is above zero, it has a duration (how strongly its price reacts to a change in yield), and it is not in default. It belongs to HY if it is not flagged as investment grade, and to IG otherwise. The public file has only this flag, not the exact rating.

**Periods.** The months to the end of 2007 warm up the models. The 132 return months from January 2008 to December 2018 are the *development period*, on which the rule is judged. The 83 months from January 2019 to November 2025 are the *holdout*: the code refused to read their returns until a record file opened them, once.

*Table 1. The sample, 2008 to 2018. A bond-month is one bond in one month. The first row counts the bond-months that all four models score. The half-spreads are those of all bonds in the file.*

| | IG | HY |
|---|---|---|
| Bond-months | 610,808 | 184,933 |
| Months with a portfolio | 132 | 132 |
| Bond-months without at least one input | 373,359 | 104,025 |
| Median half-spread in 2008, basis points | 86.1 | 57.7 |
| Median half-spread in 2018, basis points | 18.6 | 14.8 |

A *half-spread* is half the distance between the price at which dealers buy and the price at which they sell. It is what one trade costs. A basis point is a hundredth of a percent. HY looks cheaper to trade than IG in these data, which many readers will not expect. Longer maturities in IG may explain it, but no table here tests that.

**Test of the data.** A program rebuilds three of the publisher's own value factors from the bond file and compares them with the published returns. They agree to rounding in all 279 months. Four deliberate mistakes, such as using the return of the wrong month, all fail the same comparison. So the dates, the weights and the returns are read as the publisher means them. This comparison covers the whole period, so it shows average returns of the publisher's factors that include the holdout. It uses no model of this study.

## 3 Method

### 3.1 The fair spread

For bond $i$ in month $t$ with spread $s_{it}$, the models explain

$$y_{it} = \log s_{it} - \overline{\log s}_{t},$$

the log spread minus its average over the universe in that month. So a model learns why one bond pays more than another, not whether spreads are high this year. The *signal* is $y_{it} - \hat y_{it}$, the actual value minus the prediction. A high signal means that the bond pays more than bonds like it: it looks cheap.

**Inputs.** The models see the bond's terms (maturity, age, size, whether it can be called, whether it was privately placed, rating flags, industry), three measures of how much its price moved, seven signals from the issuer's stock and nine from its accounts. The [appendix](#inputs) lists them. Stock and account signals are those of the month before.

**What is banned.** No price, yield or spread of the bond is an input, nor anything calculated from their level, since the model could then read off the answer. How much the price *moved* is an input. Duration, the sensitivity of the price to the yield, is not. It is calculated from the bond's own yield, so together with maturity it gives the spread away, and trees could use that better than a line.

**A possible leak that stays.** Two of the three measures of price movement come from daily returns within the same month as the spread. They say how much the price moved and not in which direction, and the publisher leaves out the last trading day. But a price that is wrong or stale can make a bond look volatile and cheap at once, and the return may then start from that same price. This would flatter a model that uses volatility well. The sixth condition of the rule, with returns that start a month later, is the test of it.

### 3.2 Four models

*Table 2. The models. The verdict is about M1 against L1. The other two are there for comparison.*

| Name | Model | Trained on |
|---|---|---|
| L0 | Least squares on rating flags, maturity, callability, volatility and industry | The bonds of the same month, including those it scores |
| L1 | Ridge regression on all inputs, with curves for maturity and volatility, and interactions of the yes/no inputs (callable, privately placed, rating) with those two; no other interactions | Other issuers, last 12 months |
| M1 | XGBoost (Chen and Guestrin, 2016) on all inputs | Other issuers, last 12 months |
| M2 | A small neural net on all inputs | Other issuers, last 12 months |

L0 is close to what the literature does. M2 shows whether a result is special to trees, which tend to beat neural nets on medium-sized tables (Grinsztajn, Oyallon and Varoquaux, 2022).

L1, M1 and M2 get the same columns, but not in the same form. Trees read the values as they are. Ridge and the net read ranks within the month, because one extreme value can bend a line and hardly touches a tree. So the gap between M1 and L1 mixes flexibility with the form of the inputs.

**No model sees the issuer it scores.** Bonds of one company have similar spreads. A flexible model could remember the company instead of learning what its bonds should pay. So the issuers are split at random into five groups, and each group is scored by a model trained on the other four. This is done for five different splits, and the predictions are averaged. Training uses 12 months, the month of the scored bonds included, and a month counts half as much as one three months later.

**Tuning.** Every model has settings, such as the depth of the trees. L1, M1 and M2 are tuned alike: every January and July, a hundred settings are tried with the search of Akiba, Sano, Yanase, Ohta and Koyama (2019), on earlier months only. The best one is the one that predicts the spreads of unseen issuers best, on one of the five splits. Each model is judged by the loss it is fitted with: squared errors for ridge and XGBoost, and for the net a loss that gives large errors less weight. Ridge has one setting to choose, XGBoost seven. No return is ever used to choose a model.

### 3.3 The portfolio

At the end of every month each portfolio buys the cheapest fifth of the bonds and sells short the dearest fifth, weighted by market value. To sell short is to borrow a bond and sell it, which gains when it does badly. This runs separately in IG and HY, and a month needs at least 50 bonds that can be ranked.

**Risk control.** Cheap bonds are often just risky bonds. Ben Dor and others (2007) find that the volatility of a bond's return over Treasuries is proportional to its duration times its spread, or *DTS*. Before the sort, the signal is therefore compared only among bonds of similar DTS: the average of its DTS fifth is taken off.

**Returns.** Every return is over a Treasury with the same duration, so a general move of interest rates adds nothing. A bond that defaults after it was bought stays in the results with its loss. A held bond that still has a row in the data but cannot be ranked is kept for up to three months and then sold, so its loss counts as well. A held bond without a row is sold in that month, though often it only did not trade.

**Costs.** Every trade pays the bond's half-spread, measured from dealer prices of that month. A bond without a usable one gets the median of similar bonds, and a bond that is sold because it has no row pays the last one it had. Returns are shown before costs, after costs and at twice the costs.

### 3.4 The one number

A riskier portfolio earns more in good times without being better. So the two portfolios are compared by their *Sharpe ratio*, the average return divided by its volatility. The primary number of each universe is

$$\hat D = \sqrt{12}\,\left(\hat S_{\mathrm{XGB}} - \hat S_{\mathrm{ridge}}\right), \qquad \hat S = \bar r / \hat\sigma,$$

the yearly Sharpe ratio of the XGBoost portfolio minus that of the ridge portfolio, both after costs. This paper calls it *the gap*.

**The test.** Ledoit and Wolf (2008) show that the common test of such a difference fails when returns have fat tails or depend on earlier months. Here each portfolio's return is first turned into its monthly contribution to the Sharpe ratio,

$$\psi_t = z_t - \tfrac{1}{2}\hat S\left(z_t^2 - 1\right), \qquad z_t = (r_t - \bar r)/\hat\sigma,$$

which carries the uncertainty of the average and of the volatility. With $u_t$ the difference of the two contributions, the standard error comes from the equal-weighted cosine test of Lazarus, Lewis, Stock and Watson (2018):

$$\Lambda_j = \sqrt{\tfrac{2}{T}}\,\sum_{t=1}^{T} u_t \cos\left(\pi j\,\tfrac{t - 1/2}{T}\right), \qquad \mathrm{se}^2 = \frac{1}{T}\cdot\frac{1}{\nu}\sum_{j=1}^{\nu}\Lambda_j^2, \qquad \nu = \lfloor 0.4\,T^{2/3} \rfloor .$$

The gap divided by $\sqrt{12}\,\mathrm{se}$, which is the same error per year, is compared with a Student-t distribution with $\nu$ degrees of freedom. That gives $\nu = 10$ for the development period and $\nu = 7$ for the holdout. The usual choice, Newey and West (1987) with its usual settings, finds too many false results in samples this short (Lazarus, Lewis, Stock and Watson, 2018), so it decides nothing here. A *p-value* is the chance of a gap at least this far from zero if there were no true gap, and a *95% interval* holds the true gaps that fit the data. *Significant* means a p-value of at most 5%. Testing two universes gives two chances of a lucky hit, so the p-values are corrected with the method of Holm (1979).

### 3.5 The rule

*ML adds value* in a universe only if all six conditions hold:

1. **A significant gap.** The gap is positive from 2008 to 2018, with a corrected two-sided p-value of at most 5%.
2. **Profit.** The XGBoost portfolio itself earns more than zero after costs.
3. **Not just carry.** *Carry* is the spread an investor collects by waiting. At equal risk, the part of the gap from spread changes and defaults has to be positive, with and without the part that cannot be explained.
4. **Not just exposure.** Something positive has to be left of the gap after the credit market and a plain carry factor.
5. **Positive in the holdout.**
6. **Positive with a later start.** The gap is positive when each return starts from a price of the next month, when every signal was known for sure.

If the first, second, fifth and sixth hold and the third or fourth fails, the verdict is *ML earns more, but as carry or market risk*. Anything else is *No detectable edge*. If one of the checks that must never fail does fail, the study is invalid and no performance number is published. Conditions two to six ask only for a sign. They can make the claim harder and never easier.

**When this was fixed.** The six conditions, the test, the periods and the settings were written on 23 December 2026 and were in the repository before the first table with a return of a model was made, on 25 December. Some choices came later and are marked as later: a set of checks picked after the result was seen, a stricter condition for the word "regime", and what happens when a series lacks a month. [PROTOCOL.md](PROTOCOL.md) lists the rules with their dates, and says what those dates can and cannot prove.

## 4 Results

### 4.1 The answer

#### Investment grade

**No detectable edge** in investment grade, by the rule of Section 3.5. From 2008 to 2018 the XGBoost portfolio had a yearly Sharpe ratio of -0.97 after costs and the ridge portfolio -0.95, a gap of -0.03 (95% interval -0.21 to +0.15, corrected p-value 0.753). In the holdout, 2019 to 2025, the gap was +0.15. Its 95% interval, -0.10 to +0.40, includes zero, so the holdout alone settles nothing either. In those years, too, the XGBoost portfolio did not earn more than zero after costs: its Sharpe ratio was -0.53.

That does not show that the two models are equally good. The returns are so uneven that a sample like this cannot promise to find a gap of any size. The interval is the better guide.

#### High yield

**No detectable edge** in high yield, by the rule of Section 3.5, although the gap from 2008 to 2018 is significant. The XGBoost portfolio had a yearly Sharpe ratio of -0.21 after costs and the ridge portfolio -0.80, a gap of +0.58 (95% interval +0.14 to +1.03, corrected p-value 0.031). In the holdout, 2019 to 2025, the gap was +0.43. Its 95% interval, +0.05 to +0.81, lies above zero as well. So the gap over this ridge model showed up again. In those years the XGBoost portfolio earned more than zero after costs, with a Sharpe ratio of 0.14. The rule asks for profit from 2008 to 2018, so that is an idea for later and does not change the verdict.

The rule asks for more than a significant gap, and its name for every other outcome is "No detectable edge". Here detection is not what failed. The XGBoost portfolio itself does not earn more than zero after costs, so it only loses less than ridge.

That reason is about 2008 to 2018, the years on which condition two is judged. The profit from 2019 to 2025 cannot be told from zero (Section 4.2).

**The verdict is final because of the rule, not because of the statistics.** Condition two asks for profit from 2008 to 2018, and neither XGBoost portfolio made one, so no holdout result could have changed the verdict. That does not prove that XGBoost must lose money in HY. Its Sharpe ratio there has a 95% interval from -0.94 to +0.51, so the loss cannot be told apart from zero. In IG the whole interval, -1.57 to -0.38, lies below zero.

**The HY gap is smaller than the gap this sample finds reliably.** It is 0.58, and the sample finds a true gap of 0.67 about 80% of the time. For a true gap of the measured size, the chance to pass the test was lower than that. When a test passes against such odds, the measured gap tends to be larger than the true one, because the lucky samples are the ones that pass. This is a reason to trust the size of the gap less. It does not make the gap zero.

*Table 3. The verdict and the primary number. The gap is the yearly Sharpe ratio of XGBoost minus that of ridge, after costs. The smallest reliable gap is the one a sample like this finds about 80% of the time, at half the usual level, which the correction asks of the smaller of the two p-values; "none" means that the sample cannot promise that for any size.*

| | IG | HY |
|---|---|---|
| Verdict | No detectable edge | No detectable edge |
| Gap, 2008 to 2018 | -0.03 | +0.58 |
| 95% interval | -0.21 to +0.15 | +0.14 to +1.03 |
| p-value, 2008 to 2018, corrected for two universes | 0.753 | 0.031 |
| Smallest reliable gap | none | 0.67 |
| Gap, 2019 to 2025 | +0.15 | +0.43 |
| 95% interval | -0.10 to +0.40 | +0.05 to +0.81 |

*Table 4. The six conditions of Section 3.5. All but the fifth are judged on 2008 to 2018.*

| Condition | IG | HY |
|---|---|---|
| Positive and significant gap | fails | holds |
| XGBoost earns more than zero after costs | fails | fails |
| Not just carry | holds | holds |
| Not just exposure | holds | holds |
| Positive in the holdout | holds | holds |
| Positive with the later start | fails | holds |

![Cumulative return of the ridge and the XGBoost portfolio after costs, one panel for each universe](../results/figures/cumulative.svg)

*Figure 1. Cumulative return after costs of the ridge and the XGBoost portfolio, IG and HY. Monthly returns are added up, not compounded. In each period each portfolio is scaled to the same yearly volatility with one factor, which is known only afterwards. So the picture compares the two at equal risk and shows no strategy that could have been traded. There is one marker a year.*

### 4.2 The holdout

Table 5 repeats the comparison on the 83 months from 2019 to 2025. The first row is the one the fifth condition reads. The other rows are repeats that decide nothing. With so few months the test is weak. In a simulation that is not part of this repository, with the spread of the earlier returns, a true HY gap as large as the one measured from 2008 to 2018 gives an interval above zero only about half the time; the table is in [PROTOCOL.md](PROTOCOL.md).

*Table 5. The gap in the holdout, 2019 to 2025: yearly Sharpe ratio of the first model minus that of the second, after costs, with the 95% interval in brackets. "Too few bonds" means that some months had fewer than 50 bonds to rank; such a row has no numbers. The brackets then give the number of months that do have a portfolio. The intervals and p-values are not corrected for the number of rows.*

| | IG | HY |
|---|---|---|
| **XGBoost minus ridge** | +0.15 (-0.10 to +0.40) | +0.43 (+0.05 to +0.81) |
| Return starts in the next month | +0.16 (-0.13 to +0.44) | +0.35 (-0.03 to +0.74) |
| Equal weights | +0.30 (-0.18 to +0.77) | -0.23 (-0.92 to +0.46) |
| Only bonds that cannot be called | -0.52 (-1.03 to -0.01) | too few bonds (60 of 83 months) |
| Without bonds that just moved between IG and HY | +0.15 (-0.09 to +0.40) | +0.37 (-0.05 to +0.79) |
| Only bonds with the publisher's signals | +0.13 (-0.20 to +0.47) | +0.40 (+0.02 to +0.79) |
| Vanished bonds get their next price | +0.17 (-0.08 to +0.42) | +0.40 (+0.03 to +0.77) |
| The same, and a loss for bonds never seen again | +0.17 (-0.08 to +0.41) | +0.45 (+0.04 to +0.86) |
| Models without account data | -0.01 (-0.37 to +0.34) | +0.13 (-0.17 to +0.43) |
| **Neural net minus ridge** | +0.02 (-0.08 to +0.13) | -0.03 (-0.42 to +0.36) |
| p-value | 0.612 | 0.842 |
| **XGBoost minus the publisher's signal** | -0.05 (-0.55 to +0.45) | +0.37 (-0.43 to +1.17) |
| p-value | 0.824 | 0.311 |

The Sharpe ratio of the XGBoost portfolio in these years is -0.53 (-1.24 to +0.18) in IG and 0.14 (-0.59 to +0.87) in HY, so neither can be told from zero. That of the ridge portfolio is -0.68 and -0.29.

**Added after these tables had been read.** Nothing in this paragraph was planned, and it decides nothing. Corrected for the two universes, the p-value of the HY gap is 0.062, above 5%. The HY portfolio of XGBoost returned +0.3% a year after costs, which cannot be told from zero. That is +1.1% a year more than ridge, not at equal risk (p-value 0.045, not corrected). Without May 2020 and September 2025, the two months in which XGBoost was furthest ahead, the HY gap is +0.26, not tested. With equal weights it is -0.23 (-0.92 to +0.46), so below zero, with a wide interval. In IG both portfolios lose about the same, -0.9% and -0.9% a year, and the gap is above zero because the returns of XGBoost vary more (volatility 1.8% against 1.3%). Costs alone add +0.64 to the IG gap, so apart from them it is below zero, while from 2008 to 2018 it was above. Before costs, the gap to ridge in IG is -0.56 (p-value 0.052, not corrected). In HY costs change the gap by -0.30, after +0.15 from 2008 to 2018. On the IG bonds that cannot be called the gap is -0.52 (-1.03 to -0.01), against XGBoost; it is one row of many. XGBoost ended ahead of L0 in HY (0.14 against -0.23, p-value 0.307) and behind it in IG (-0.53 against -0.15, p-value 0.044), and neither p-value is corrected.

### 4.3 Every model

The rest of Section 4 is about 2008 to 2018, unless it names other years. The main differences in the holdout stand at the end of Section 4.2.

*Table 6. All four models on the same bonds, 2008 to 2018. Returns are per year, over Treasuries. Replaced is the share of the portfolio that is replaced in a month, the average of the side that is bought and the side that is sold short. Break-even is how many times the measured costs a portfolio could pay before it earns nothing.*

| | Before costs | After costs | At double costs | Sharpe ratio after costs (95% interval) | Replaced a month | Break-even |
|---|---|---|---|---|---|---|
| IG, L0 | +2.3% | -3.0% | -8.3% | -0.67 (-1.15 to -0.19) | 27% | 0.43 |
| IG, L1 ridge | +2.8% | -3.3% | -9.3% | -0.95 (-1.41 to -0.49) | 33% | 0.46 |
| IG, M1 XGBoost | +3.4% | -3.1% | -9.5% | -0.97 (-1.57 to -0.38) | 36% | 0.52 |
| IG, M2 net | +2.8% | -3.6% | -10.0% | -1.13 (-1.58 to -0.69) | 35% | 0.43 |
| HY, L0 | +5.3% | -0.5% | -6.3% | -0.08 (-0.96 to +0.81) | 30% | 0.91 |
| HY, L1 ridge | +2.7% | -3.7% | -10.1% | -0.80 (-1.36 to -0.23) | 36% | 0.43 |
| HY, M1 XGBoost | +5.6% | -1.2% | -7.9% | -0.21 (-0.94 to +0.51) | 36% | 0.83 |
| HY, M2 net | +4.0% | -2.9% | -9.7% | -0.74 (-1.53 to +0.05) | 38% | 0.58 |

From 2008 to 2018 every portfolio earns something before costs and loses money after them. On average 27% to 38% of each portfolio is replaced in a month, and at these costs that is too much.

A Sharpe ratio below zero ranks badly, because more risk then makes it look better. In IG, XGBoost loses less money than ridge and still has the lower ratio. In HY the ratio and the return rank the two alike.

**XGBoost does explain spreads better.** On issuers it has not seen, it explains 65% of the differences in log spread within a month in IG, against 59% for ridge, and 62% against 54% in HY. These are averages over the months of 2008 to 2018. They were added after all results were known and are not tested. The better fit did not become a profit after costs.

*Table 7. Other pairs of models, 2008 to 2018: gap in yearly Sharpe ratio, with a p-value for each. The rows before costs and those with L0 were chosen after the result was seen. No p-value here is corrected for the number of pairs, so they describe and decide nothing in the rule.*

| Gap | IG | p-value | HY | p-value |
|---|---|---|---|---|
| XGBoost minus ridge, after costs | -0.03 | 0.753 | +0.58 | 0.015 |
| XGBoost minus ridge, before costs | +0.18 | 0.002 | +0.31 | 0.135 |
| Neural net minus ridge, after costs | -0.19 | 0.021 | +0.06 | 0.772 |
| Neural net minus ridge, before costs | +0.05 | 0.345 | +0.30 | 0.050 |
| XGBoost minus L0, after costs | -0.30 | 0.210 | -0.14 | 0.757 |
| XGBoost minus L0, before costs | +0.47 | 0.006 | +0.12 | 0.677 |
| Ridge minus L0, after costs | -0.28 | 0.141 | -0.72 | 0.131 |
| XGBoost minus the publisher's signal, after costs | -0.14 | 0.605 | -0.03 | 0.955 |

The last row compares XGBoost with a value signal of the data publisher (`val_ipr_dts`) that knows the exact ratings, on the bonds that have it.

**The simplest model is not beaten from 2008 to 2018.** L0 has a higher Sharpe ratio after costs than XGBoost in both universes, though neither gap is significant. So the HY result is about XGBoost against this ridge model. It is not about machine learning against linear models in general, and a weak ridge model may explain much of it. L0 is not a like-for-like opponent, though: it is fitted on the very bonds it scores, while the other models never see the issuer they score. Other cuts of the data, chosen after the result was seen and with p-values that are not corrected, give other pictures. In IG from 2010 on, L0 is ahead of XGBoost after costs (-1.04 for XGBoost minus L0, p-value below 0.001). Before costs and over all of 2008 to 2018, XGBoost is ahead of L0 in IG (+0.47, p-value 0.006).

**The other flexible model does not confirm the HY gap.** After costs the neural net shows no gain over ridge in HY and is worse in IG.

### 4.4 Costs decide the result

In IG, from 2008 to 2018, XGBoost has a clearly higher Sharpe ratio before costs: the gap is +0.18 (p-value 0.002, not corrected). After costs nothing is left of it. XGBoost trades more, 36% of the portfolio a month against 33% for ridge, and pays more for it.

HY is less intuitive: the gap in Sharpe ratio *grows* once costs are taken off, from +0.31 to +0.58, although XGBoost pays more in costs than ridge. The difference in yearly return does shrink, from +2.8% to +2.5%. The reason is risk. XGBoost pays less for each unit of volatility, and its volatility falls more once costs are taken off, mostly because its costs are high in the months in which it earns much. The difference in return is itself not significant (p-value 0.154). It is the Sharpe ratio that differs significantly, not the return.

### 4.5 Where the gap comes from

The return of a bond over Treasuries can be split. *Carry* is the spread at the start times the days held. *Spread change* is the gain when the spread narrows by $\Delta s$, for a bond with duration $D$ and convexity $C$, which measures how the duration itself changes with the yield:

$$-D\,\Delta s + \tfrac{1}{2}\,C\,(\Delta s)^2 .$$

If a bond defaults, has no spread at one end, or moves too far for this formula, its whole return except carry goes into a third part. What the formula misses for all other bonds is the fourth part, *unexplained*.

*Table 8. The gap between XGBoost and ridge, 2008 to 2018, by the part of the return it comes from. All rows are in units of the yearly Sharpe ratio: each portfolio's return is divided by its own volatility. The first five rows add up to the gap. The last row is what a regression on the credit market and a plain carry factor leaves, with its 95% interval.*

| Part | IG | HY |
|---|---|---|
| Carry | +0.06 | -0.05 |
| Spread change | +0.18 | +0.20 |
| Defaults, distress and missing spreads | -0.00 | +0.17 |
| Unexplained | +0.01 | +0.11 |
| Costs | -0.27 | +0.15 |
| Left after market and carry exposure | +0.01 (-0.16 to +0.17) | +0.40 (-0.06 to +0.87) |

The spread-change part includes *roll-down*: a bond's spread tends to fall as it gets closer to its end. That can be forecast and is no mispricing, so not all of this part is good judgement. The fourth condition holds in both universes because it asks only for a positive sign. The interval of what is left includes zero in both, so this sample does not show that the gap is more than exposure.

![Parts of the Sharpe ratio of the four models, one panel for each universe and period](../results/figures/sharpe_parts.svg)

*Figure 2. Where the Sharpe ratio of each model comes from. Every part is in units of the yearly Sharpe ratio, so the return is divided by the portfolio's own volatility. The parts add up to the diamond, the Sharpe ratio after costs. Upper panels: 2008 to 2018. Lower panels: 2019 to 2025.*

## 5 Robustness

This section is about 2008 to 2018. Table 5 has most of the same changes for the holdout.

### 5.1 One change at a time

*Table 9. The gap between XGBoost and ridge, 2008 to 2018, with one thing changed at a time: yearly Sharpe ratio after costs, 95% interval in brackets. Only the second row belongs to the rule, as its sixth condition. The others decide nothing and are not corrected for their number.*

| Changed | IG | HY |
|---|---|---|
| Nothing: the primary number | -0.03 (-0.21 to +0.15) | +0.58 (+0.14 to +1.03) |
| Return starts in the next month | -0.10 (-0.30 to +0.10) | +0.56 (+0.03 to +1.09) |
| Equal weights | -0.18 (-0.44 to +0.08) | +0.18 (-0.12 to +0.48) |
| Only bonds that cannot be called | +0.02 (-0.20 to +0.24) | +0.15 (-0.46 to +0.76) |
| Without bonds that just moved between IG and HY | -0.03 (-0.22 to +0.16) | +0.57 (+0.08 to +1.06) |
| Only bonds with the publisher's signals | +0.08 (-0.11 to +0.28) | +0.60 (+0.08 to +1.12) |
| Each month scaled by the volatility before it | +0.03 (-0.41 to +0.47) | +0.40 (-0.00 to +0.81) |
| Vanished bonds get their next price | -0.05 (-0.24 to +0.14) | +0.55 (+0.12 to +0.97) |
| The same, and a loss for bonds never seen again | -0.05 (-0.24 to +0.14) | +0.61 (+0.23 to +0.98) |

![The gap between XGBoost and ridge and its repeats, with 95% intervals](../results/figures/gaps.svg)

*Figure 3. The gap in yearly Sharpe ratio between XGBoost and ridge after costs, with 95% intervals. The top row is the primary number. The others are repeats that are not tested and decide nothing. "Without IG/HY switches" leaves out a bond in the month its rating class changes. Upper panels: 2008 to 2018. Lower panels: 2019 to 2025. "60 of 83 months" is the number of months that do have a portfolio.*

In HY the gap survives a later start and stays when bonds that just changed class are left out. With equal weights, or on the few bonds that cannot be called, it is much smaller and its interval includes zero. With each month scaled by the volatility before it, the gap is smaller too, and its interval just includes zero. In the holdout, the intervals for the later start and without the bonds that just changed class both include zero (Table 5).

### 5.2 The high-yield gap is fragile

*Table 10. Checks of the HY gap that were chosen after the result was seen: XGBoost minus ridge, 2008 to 2018. They decide nothing. The summed difference adds up the monthly return of XGBoost minus that of ridge; "1.00" would be 100%. The row without two months is not tested, because the test needs months without a hole.*

| | Gap in Sharpe ratio | p-value | Summed difference in return |
|---|---|---|---|
| All 132 months, after costs | +0.58 | 0.015 | +0.28 |
| Without December 2008 and March 2009 | +0.23 | not tested | +0.07 |
| 2010 to 2018 only | +0.33 | 0.173 | +0.11 |
| All 132 months, before costs | +0.31 | 0.135 | +0.31 |

**Two months.** December 2008 and March 2009 bring most of the summed difference in return. They were picked because they add the most, so leaving them out must shrink the gap. Still, a result that rests on two months of one crisis is not a steady advantage.

**The control of risk.** The rule compares bonds of similar DTS. Table 11 repeats the sort with two other controls. In HY the two Sharpe ratios are then much closer together. In IG, XGBoost is ahead with one of them and level with the other. None of these differences has an interval, so none is evidence for or against a model. From 2008 to 2018 both models lose money after costs under every control, in both universes. In the holdout, with duration alone, both end above zero in both universes, untested; that control also leaves the most exposure to the market.

*Table 11. Yearly Sharpe ratio after costs of the ridge and the XGBoost portfolio under three ways to control risk, 2008 to 2018. The first is the one of the rule.*

| Bonds compared at similar | IG, ridge | IG, XGBoost | HY, ridge | HY, XGBoost |
|---|---|---|---|---|
| Duration times spread (the rule) | -0.95 | -0.97 | -0.80 | -0.21 |
| Duration, and spread within it | -2.74 | -2.27 | -0.86 | -0.78 |
| Duration alone | -0.46 | -0.43 | -0.46 | -0.22 |

**Account data.** When the models get no data from company accounts, the HY gap is +0.23 (-0.08 to +0.53), less than half as large, and its interval includes zero. Both models kept the settings that were chosen with the account data.

**Financial and other firms.** Built from the bonds of non-financial firms alone, 152,084 of the 184,933 HY bond-months, the portfolios have a gap of +0.03 (-0.48 to +0.54): close to zero, with a wide interval. Among financial firms alone it is +0.22 (+0.08 to +0.35). Both are well below the +0.58 of all bonds together. The drop was not tested, and this study does not show where it comes from. In the holdout the gap among non-financial firms is +0.33 (-0.08 to +0.74).

### 5.3 Bonds that vanish

Some bonds have a row in one month and none in the next, so their return is unknown. The main result leaves such months out, which can hide losses. In IG, 28,809 of the bond-months the XGBoost portfolio holds have no return, beside 220,571 that have one. In HY it is 7,440 beside 67,703.

The last two rows of Table 9 fill the holes in. The first uses the return to the bond's next price within six months. The second also assumes a loss of thirty percent for an HY bond that is never priced again and was not close to its end, and no gain or loss over Treasuries for the others. The thirty percent is an assumption for a stress test, not an estimate. Neither changes the sign of a gap or whether it is significant.

This does not catch every default. The bond file has 1,530 defaults from 2002 to 2025, and 424 of them come in a month after one in which the bond had no row. No return from one month to the next can show those losses.

### 5.4 Would the numbers come out again?

The published numbers were made on Linux (x86-64) with the locked versions of all packages. There, a fit repeats to rounding. On macOS the same random seed made the trees draw other rows and columns in a check that is not part of this repository, so their results differ from the published ones as they would with another seed. A separate program, which is not part of this repository and shares only the settings and the loading of data with the code of the study, calculated the main tables of both periods again from the saved signals. It got the same numbers to rounding. The main table was not made again with other seeds of XGBoost, so how much of the gap is luck of the draw is not measured.

## 6 Seven further questions

Seven more questions belong to the study. All are about 2008 to 2018 and returns after costs, unless stated otherwise. Section 6.8 has the holdout. None can change the verdict. **No answer shows that something helps.**

Questions one, five, six and seven are tested. Their p-values are corrected over eight tests of the Sharpe ratio and, separately, four tests of how well a model fits. Questions two, three and four are measurements. Their intervals are not corrected, and there are many, so an interval that leaves out zero is no claim.

*Table 12. The four tested questions, 2008 to 2018: gap in yearly Sharpe ratio after costs. For the first question it is the gap in information ratio, explained below. p-values are corrected over all eight tests.*

| Question | Compared | IG | p-value | HY | p-value |
|---|---|---|---|---|---|
| 1. Long-only | XGBoost minus ridge | +0.00 | 1.000 | -0.09 | 1.000 |
| 5. Retuning | Retuned minus fixed settings | -0.04 | 0.086 | +0.24 | 0.035 |
| 6. All past months | Long window minus 12 months | +0.23 | 1.000 | -0.17 | 1.000 |
| 7. Classes | Classes minus exact spread | -0.15 | 1.000 | -0.04 | 1.000 |

### 6.1 Does it work without selling short?

Many investors cannot sell corporate bonds short. So a second portfolio only buys. It stays close to a benchmark of the larger bonds in its universe, with limits on duration, DTS, industries, issuers and single bonds, and trades at most 5% a month by choice. It is judged by its *information ratio*: the return above the benchmark divided by the volatility of that difference.

*Table 13. The long-only portfolios, 2008 to 2018, after costs. Returns above the benchmark are per year. The benchmark pays no costs. "No signal" is the same construction with the same signal for every bond.*

| | IG, return above benchmark | IG, information ratio | HY, return above benchmark | HY, information ratio |
|---|---|---|---|---|
| L0 | -1.1% | -1.08 | -0.9% | -0.29 |
| L1 ridge | -0.5% | -0.90 | -0.7% | -0.31 |
| M1 XGBoost | -0.7% | -0.90 | -0.9% | -0.40 |
| M2 net | -0.5% | -0.77 | -0.4% | -0.20 |
| No signal | -0.1% | -0.28 | -1.1% | -0.95 |

**No edge is shown.** The gap between XGBoost and ridge is +0.00 (-0.55 to +0.55) in IG and -0.09 (-0.57 to +0.39) in HY. These intervals are wide and rule out neither a useful gain nor a real loss. All four models end up behind the benchmark. In IG the portfolio without any signal does better than all four of them: acting on a model's signal cost more there than it brought in. In HY it does worse than all four.

Turnover and costs are too high in this table. A held bond is sold when it has no row in the data that month, often only because it did not trade, and no investor would have to sell it then. With the plain spread as the signal, all forced sales together are 9% of the portfolio a month in IG and 10% in HY.

### 6.2 Is the return carry or spread change?

*Table 14. The return of the ridge and the XGBoost portfolio by part, in percent a year and not scaled for risk. The crisis years 2008 and 2009 are also shown by themselves.*

| | Carry | Spread change | Defaults, distress | Unexplained | Costs | Total |
|---|---|---|---|---|---|---|
| IG, all years, ridge | +0.9% | +2.7% | -0.5% | -0.3% | -6.1% | -3.3% |
| IG, all years, XGBoost | +1.0% | +3.1% | -0.5% | -0.2% | -6.4% | -3.1% |
| IG, 2008-09, ridge | +2.1% | +8.4% | -2.9% | +0.0% | -14.9% | -7.3% |
| IG, 2008-09, XGBoost | +2.4% | +9.0% | -2.7% | +0.6% | -15.6% | -6.2% |
| HY, all years, ridge | +3.4% | +0.9% | +0.2% | -1.7% | -6.4% | -3.7% |
| HY, all years, XGBoost | +3.8% | +2.1% | +1.1% | -1.4% | -6.7% | -1.2% |
| HY, 2008-09, ridge | +5.2% | +4.1% | +2.3% | -1.7% | -15.6% | -5.7% |
| HY, 2008-09, XGBoost | +6.2% | +7.4% | +6.6% | -0.9% | -16.9% | +2.5% |

**Costs take more than carry and spread change bring in together,** for both models and in both universes. In IG the spread change of XGBoost is positive with a 95% interval from +0.4% to +5.7% a year. In HY the interval, -1.7% to +5.9%, includes zero.

**For XGBoost in HY the unexplained part is larger than the whole loss.** It is -1.4% a year (95% interval -2.3% to -0.6%), against a total of -1.2%. So the split cannot say what the HY portfolio lost its money on. In 2008 and 2009 the unexplained part was -0.9% (-1.6% to -0.1%).

![Parts of the yearly return of the four portfolios, by period, one panel for each universe](../results/figures/parts_by_period.svg)

*Figure 4. The parts of the return of all four portfolios by period, in percent a year and not scaled for risk. The parts add up to the diamond, the return after costs. "2008-09" is 24 months and "2020" is 12.*

### 6.3 Is DTS the better control of risk?

A control is better if it leaves less risk behind, not if it earns more.

*Table 15. What the XGBoost portfolio still carries under each control, 2008 to 2018. DTS and duration are the distance between the bonds it buys and those it sells, as an average over the months of its size, whichever side is longer: DTS in years times spread, duration in years. Market beta is how strongly the portfolio moves with the credit market. Zero means no risk of that kind is left.*

| Bonds compared at similar | IG, DTS | IG, duration | IG, market beta | HY, DTS | HY, duration | HY, market beta |
|---|---|---|---|---|---|---|
| Duration times spread | 0.011 | 3.4 | +0.11 | 0.038 | 2.0 | -0.04 |
| Duration, and spread within it | 0.017 | 0.4 | -0.05 | 0.044 | 0.3 | +0.01 |
| Duration alone | 0.090 | 0.5 | +0.91 | 0.189 | 0.3 | +0.64 |

With DTS as the control, the bonds XGBoost buys have a duration 3.4 years shorter than those it sells in IG, and 2.0 years shorter in HY.

A second measurement forecasts how much the returns of a group of bonds will swing in the next year. The typical error, in monthly volatility, is 2.3% with DTS and 1.8% with duration and spread as two separate numbers in IG, and 3.6% against 3.0% in HY.

**It is not shown that DTS is better.** Two separate numbers forecast volatility better in ten of the eleven years, in both universes. They also leave far less duration behind, and no more exposure to the market. DTS leaves less DTS, as it must. The main result keeps DTS all the same, because that was fixed in advance. Section 5.2 shows what the choice does to the gap.

### 6.4 What do bonds with missing accounts do?

Many bonds lack at least one input, often an account signal. The easy way out is to drop them. That would leave 237,449 of 610,808 bond-months in IG and 80,908 of 184,933 in HY. Banks, insurers and other financial firms would be hit harder than the rest: in IG, 28,692 of 242,263 would remain. The main result keeps every bond, and each model deals with the holes in its own way.

*Table 16. The gap between XGBoost and ridge by how missing accounts are handled, 2008 to 2018: yearly Sharpe ratio after costs, 95% interval in brackets. "Too few bonds" means that some months had fewer than 50 bonds to rank. The brackets then give the number of months that do have a portfolio. Models trained on other bonds or without account data keep the settings of the main result.*

| Scored on | Trained on | IG | HY |
|---|---|---|---|
| All bonds | All bonds (the main result) | -0.03 (-0.21 to +0.15) | +0.58 (+0.14 to +1.03) |
| All bonds | All bonds, no account data | -0.12 (-0.53 to +0.29) | +0.23 (-0.08 to +0.53) |
| Bonds with every input | All bonds | +0.43 (+0.09 to +0.76) | +0.68 (+0.06 to +1.30) |
| Bonds with every input | Bonds with every input | +0.13 (-0.18 to +0.44) | +0.70 (+0.19 to +1.20) |
| Financials | All bonds | +0.08 (-0.08 to +0.24) | +0.22 (+0.08 to +0.35) |
| All other firms | All bonds | +0.02 (-0.17 to +0.22) | +0.03 (-0.48 to +0.54) |
| Financials with every input | Bonds with every input | -0.36 (-0.67 to -0.05) | too few bonds (19 of 132 months) |

On bonds with every input, XGBoost is ahead of ridge in IG too, but the interval lies above zero only when both models learned from all bonds. So dropping bonds changes the picture, and among financials it leaves too little to judge HY at all.

### 6.5 Does it help to tune again every half year?

XGBoost gets new settings every half year. The comparison keeps one set, chosen once on 2005 to 2007. Both learn from new data every month. A claim that adapting helps needs two passed tests: a better fit *and* a better Sharpe ratio.

*Table 17. Retuned against fixed settings, 2008 to 2018. Errors are mean squared errors of the log spread. Both p-values are corrected. The advantage of a date's own settings is how much larger the error is at a date with the settings of other dates.*

| | IG | HY |
|---|---|---|
| Error of the fixed settings minus that of the retuned ones | +0.0000 | +0.0010 |
| p-value | 0.939 | 0.087 |
| Sharpe ratio, retuned minus fixed | -0.04 (-0.07 to -0.01) | +0.24 (+0.09 to +0.38) |
| p-value | 0.086 | 0.035 |
| Average error at the tuning dates, retuned | 0.1344 | 0.1114 |
| Average error at the tuning dates, fixed | 0.1373 | 0.1180 |
| Advantage of a date's own settings | +0.0018 (+0.0012 to +0.0024) | +0.0013 (-0.0003 to +0.0029) |
| Share of the movement in tree depth beyond noise | 59% | 87% |

The two average errors at the tuning dates are no evidence of a gain. The first comes partly from the winning trials themselves, so it looks a little too good.

**It is not shown that adapting helps.** In HY the Sharpe ratio passes its test and the fit does not, so the claim fails. The gap in Sharpe ratio has another weakness that no test here sees: the retuned model is compared with one fixed choice, and that choice may have been unlucky.

**How far these tests can be trusted** was measured on made-up data, with fewer settings tried (20 instead of 100) and one split of the issuers instead of five. In 50 made-up histories in which nothing ever changed, the fit test still said "helps" in 5 for IG and 0 for HY. It said that the retuned settings fit significantly worse in 24 and 25. Five wrong "helps" was the most that was allowed beforehand, so IG is exactly at the limit. The settings, the limit and the test are in `tests/test_regime.py`.

**Nothing here is called a market regime.** In IG a date's own settings do a little better at that date, with an interval above zero. In the made-up histories without any change, that interval also lay above zero in 2 of 50 for IG and 4 of 50 for HY. The word "regime" therefore needs a second condition, a significantly better fit, and IG does not meet it. This has to be said openly: the first version of the rule asked only for the interval and would have allowed the word in IG. The second condition was added after the made-up data had shown how the tests behave, and before the real table was made. In HY the interval includes zero. That is no proof that nothing changed: with a large lasting change planted in made-up data, the interval lay above zero in only 0 of 10 histories for IG and 1 of 10 for HY.

![Chosen tree depth of XGBoost over time above the median spread, one column for each universe](../results/figures/depth.svg)

*Figure 5. The depth of the trees chosen for XGBoost at each tuning date, above the median spread of the universe. At six dates the tuning was repeated twice with other groups of issuers and another start of the search. The bars there show the range of the choices, which is noise.*

**The edge of the range.** In IG, XGBoost chose the deepest trees it was allowed at 25% of its 24 tuning dates. The limit set before the run, in notes that are not part of this repository, was that more than a quarter would call for a wider range, so the range stayed. Two more facts come from checks whose tables are not part of this repository. Two variants went to the edge more often in IG: the one trained on all past months at more than half of its dates, and the one that predicts classes at more than a quarter. And the tuning was scored again with only the depth raised beyond the limit. The error at those dates moved by less than half a percent on average, except for XGBoost in HY, where depth 12 made it 0.85% larger at the two dates concerned. So the limit does not explain the much larger errors in the next question.

### 6.6 Does it help to train on all past months?

XGBoost learns from the last 12 months. The variant learns from every month since 2002, all with equal weight, and is tuned for that. Its error is larger by +0.0276 (+0.0229 to +0.0323) in IG and +0.0427 (+0.0249 to +0.0605) in HY. The corrected p-value is below 0.001 in IG and below 0.001 in HY. The gap in Sharpe ratio is +0.23 (-0.16 to +0.62) in IG and -0.17 (-0.52 to +0.17) in HY. **It is not shown that the longer window helps, and its fit is clearly worse.** To see the size of the error, compare it with the average errors in Table 17.

### 6.7 Is it better to predict classes?

Instead of the exact spread, a model can predict in which fifth of the market a bond's spread lies. That throws detail away but cares less about extreme spreads. The variant answers four ordered questions, whether the bond lies above each of the four borders. The signal is the bond's actual place within the range the model predicts for it.

*Table 18. Variants of XGBoost and of the neural net, 2008 to 2018: gap in yearly Sharpe ratio after costs, 95% interval in brackets. Only the first row is tested, in Table 12. The others help to explain it. The net with squared errors in the last row is not the net of the other tables, which gives large errors less weight.*

| Gap | IG | HY |
|---|---|---|
| Classes minus exact spread | -0.15 (-0.39 to +0.10) | -0.04 (-0.62 to +0.53) |
| Less weight on large errors, minus plain | +0.05 (-0.05 to +0.15) | -0.14 (-0.31 to +0.03) |
| Same model with a ranked signal, minus plain | -0.48 (-0.68 to -0.27) | -0.10 (-0.48 to +0.29) |
| Neural net, classes minus squared error | +0.06 (-0.15 to +0.28) | -0.03 (-0.72 to +0.66) |

What each pattern would mean was fixed before the first table of results. Both universes fit the pattern that was called "no evidence that classes help": it is not shown that they help, and a gain in yearly Sharpe ratio of up to 0.10 in IG and 0.53 in HY cannot be ruled out.

### 6.8 The same tests in the holdout

*Table 19. The four tested questions once more, 2019 to 2025, as in Table 12.*

| Question | IG | p-value | HY | p-value |
|---|---|---|---|---|
| 1. Long-only | +0.03 | 1.000 | +0.31 | 0.514 |
| 5. Retuning | -0.02 | 1.000 | +0.24 | 0.111 |
| 6. All past months | +0.08 | 0.748 | +0.14 | 1.000 |
| 7. Classes | +0.00 | 1.000 | -0.20 | 0.579 |

This is a second look with fewer months and the same weakness, so it does not replace the answers above. In IG the retuned settings do fit better in the holdout (corrected p-value below 0.001), without a detectable gain in Sharpe ratio. So the answer stays the same. In IG, XGBoost chose the deepest trees at 44% of the 16 tuning dates from January 2018 to July 2025, more often than the limit of a quarter. Nothing was changed after the opening, so whether deeper trees would do better there is not known. The other tables of these questions for the holdout are in the folder [results/holdout](../results/holdout).

## 7 Limits

**Ratings.** The public data say whether a bond is IG or HY, not its exact rating. "Cheap" means cheap given the risks the data show, and part of it may be rating risk that they do not show. Nothing here is a claim about value within a rating.

**Options.** The spread is the yield minus that of a Treasury with the same maturity. It is not adjusted for the issuer's right to repay the bond early. The comparison is repeated on bonds without that right, but few HY bonds lack it, so that says little there.

**Seniority.** The data do not say which bonds are paid first in a default. A junior bond can look cheap for that reason alone.

**The holdout** was locked, but it is not blind. The lock stops accidents, not intent: the raw files hold those years, and a record file opens them. Among other things, everybody knows roughly how credit markets did after 2019. Average returns of the publisher's own factors over the whole period were seen while the study was prepared. No holdout return of a model of this study had been seen.

**Costs** are half the average dealer spread. That average includes small trades, and Edwards, Harris and Piwowar (2007) find that costs fall as trades get larger, so a large manager would probably pay less. In the other direction, a bond without a usable spread gets the median of similar bonds, which is clearly lower than what the same bonds cost a month earlier (a check whose table is not part of this repository). The column with double costs shows how much hangs on this. Selling every bond that has no row in a month makes turnover and costs too high, here as in Section 6.1; by how much was not measured. The cost of borrowing bonds to sell them short is not included, and neither is the cost of leverage. Real returns would be lower still, and what that does to the gap is unknown. How much money the portfolios could hold before they move prices was not measured either.

**Leverage.** At equal risk, a quiet strategy needs leverage to matter. For a volatility of 5% a year from 2008 to 2018, each side of the XGBoost portfolio would have to be 1.6 times as large as the money behind it in IG and 0.9 times in HY.

**Bonds right after a default.** Some HY bonds count as ordinary again the month after a default, because the publisher marks them so. An investor would have known that at the time, so they stay in, but their spreads are very wide. From 2008 to 2018 there are 52 such bond-months right after a default (median spread 22%) and 225 right after a spell of trading in default (13%).

**The neural net in HY** failed a test on made-up data. With 64 to 89 HY bonds a month it fitted worse than ridge, although the made-up spreads had interactions that a net should find. With 317 to 422 it fitted better, so it seems to need more bonds. Its HY results should be read with that in mind.

**Smaller points.**

- Three inputs (callable, privately placed, industry) never change over a bond's life in these files. They may be today's values applied to the past.
- The exact date of the IG or HY flag is not known. One of the repeats therefore leaves out bonds that just changed class.
- Some issuers have no stock identifier. If such a company issued bonds under two issuer codes, nothing in the data links them, and a model may have seen the company after all.
- The spreads of a month are observed over a few days. A fit can contain spreads from just after a return has started. The sixth condition is the test of this.
- Which issuers share a group depends on company links in the whole file, later years included. A later link can change the draw. It tells a model nothing about a later spread or return.

## 8 Conclusion

Does machine learning value corporate bonds better than a linear model? By the rule of this study it does not show an edge, in investment grade or in high yield. Both portfolios lose money after costs from 2008 to 2018. In IG, from 2008 to 2018, XGBoost has a clearly higher Sharpe ratio than ridge before costs, and trading takes the gain away. In HY, in the same years, its Sharpe ratio is higher than that of ridge, and that gap is significant, though the difference in return is not. But the gap is fragile: it owes much to two months of the financial crisis, shrinks when risk is controlled in another way, is less than half as large without account data, and is close to zero among bonds of non-financial firms alone. None of these four drops was itself tested. In those years a plain least squares fit within the month is not beaten by either after costs. That is no like-for-like comparison, since it is fitted on the very bonds it scores.

The holdout adds two things. In HY the gap showed up again from 2019 to 2025, with an interval above zero. That does not settle whether XGBoost ranks HY bonds better than this ridge model: the interval is not corrected for testing two universes, the corrected p-value is 0.062, above 5%, and with equal weights the gap is -0.23, with an interval that includes zero. By the rule there is still no edge, because the XGBoost portfolio did not earn money after costs in the years the rule was set for. In IG the gain before costs did not come back: from 2019 to 2025 XGBoost was behind ridge before costs (-0.56, p-value 0.052, not corrected and looked at afterwards).

The most useful lesson may be about costs. From 2008 to 2018 all four portfolios have a positive average return before costs, and none keeps it, because on average between a quarter and two fifths of each portfolio is replaced in a month. Qiao, Shi and Zhu (2025) find much the same when machine learning forecasts returns. A next study should let the portfolio trade less, for instance by weighing the signal against the cost of acting on it, before it looks for a better model. It should also start from the simplest model: none of the other three portfolios in Table 6 has a higher Sharpe ratio after costs.

## References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. Proceedings of KDD '19, 2623-2631. <https://doi.org/10.1145/3292500.3330701>
- Bali, T. G., Goyal, A., Huang, D., Jiang, F., & Wen, Q. (2020). Predicting Corporate Bond Returns: Merton Meets Machine Learning. Working paper, revised 2022. <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3686164>
- Bartram, S. M., Grinblatt, M., & Nozawa, Y. (2025). Book-to-Market, Mispricing, and the Cross Section of Corporate Bond Returns. Journal of Financial and Quantitative Analysis 60(3), 1185-1233. <https://doi.org/10.1017/S0022109024000048>
- Bell, S., Kakhbod, A., Lettau, M., & Nazemi, A. (2026). Glass box machine learning and corporate bond returns. Journal of Financial Economics 181, 104294. <https://doi.org/10.1016/j.jfineco.2026.104294>
- Ben Dor, A., Dynkin, L., Hyman, J., Houweling, P., van Leeuwen, E., & Penninga, O. (2007). DTS (Duration Times Spread). Journal of Portfolio Management 33(2), 77-100. <https://doi.org/10.3905/jpm.2007.674795>
- Chen, A. Y., & Zimmermann, T. (2022). Open Source Cross-Sectional Asset Pricing. Critical Finance Review 11(2), 207-264. <https://doi.org/10.1561/104.00000112>
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. Proceedings of KDD '16, 785-794. <https://doi.org/10.1145/2939672.2939785>
- Collin-Dufresne, P., Goldstein, R. S., & Martin, J. S. (2001). The Determinants of Credit Spread Changes. Journal of Finance 56(6), 2177-2207. <https://doi.org/10.1111/0022-1082.00402>
- Correia, M., Richardson, S., & Tuna, A. İ. (2012). Value investing in credit markets. Review of Accounting Studies 17(3), 572-609. <https://doi.org/10.1007/s11142-012-9191-x>
- Dickerson, A., Robotti, C., & Rossetti, G. (2026). The Corporate Bond Factor Replication Crisis. Working paper, arXiv 2604.07880. <https://doi.org/10.2139/ssrn.6088966>
- Edwards, A. K., Harris, L. E., & Piwowar, M. S. (2007). Corporate Bond Market Transaction Costs and Transparency. Journal of Finance 62(3), 1421-1451. <https://doi.org/10.1111/j.1540-6261.2007.01240.x>
- Feng, G., He, X., Wang, Y., & Wu, C. (2025). Predicting individual corporate bond returns. Journal of Banking & Finance 171, 107372. <https://doi.org/10.1016/j.jbankfin.2024.107372>
- Geertsema, P., & Lu, H. (2023). Relative Valuation with Machine Learning. Journal of Accounting Research 61(1), 329-376. <https://doi.org/10.1111/1475-679X.12464>
- Gilchrist, S., & Zakrajšek, E. (2012). Credit Spreads and Business Cycle Fluctuations. American Economic Review 102(4), 1692-1720. <https://doi.org/10.1257/aer.102.4.1692>
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? NeurIPS 2022, Datasets and Benchmarks. arXiv 2207.08815. <https://arxiv.org/abs/2207.08815>
- Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics 6(2), 65-70. <https://www.jstor.org/stable/4615733>
- Houweling, P., & van Zundert, J. (2017). Factor Investing in the Corporate Bond Market. Financial Analysts Journal 73(2), 100-115. <https://doi.org/10.2469/faj.v73.n2.1>
- Imagawa, K. (2026). Corporate Bond Valuation with Machine Learning: Model Choice and Investment Performance. arXiv 2612.21541. <https://arxiv.org/abs/2612.21541>
- Israel, R., Palhares, D., & Richardson, S. (2018). Common Factors in Corporate Bond Returns. Journal of Investment Management 16(2), 17-46. <https://lbsresearch.london.edu/id/eprint/884/>
- Ivashchenko, A., & Kosowski, R. (2024). Transaction Costs and Capacity of Systematic Corporate Bond Strategies. Financial Analysts Journal 80(4), 53-80. <https://doi.org/10.1080/0015198X.2024.2360390>
- Kelly, B., Palhares, D., & Pruitt, S. (2023). Modeling Corporate Bond Returns. Journal of Finance 78(4), 1967-2008. <https://doi.org/10.1111/jofi.13233>
- Lazarus, E., Lewis, D. J., Stock, J. H., & Watson, M. W. (2018). HAR Inference: Recommendations for Practice. Journal of Business & Economic Statistics 36(4), 541-559. <https://doi.org/10.1080/07350015.2018.1506926>
- Ledoit, O., & Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. Journal of Empirical Finance 15(5), 850-859. <https://doi.org/10.1016/j.jempfin.2008.03.002>
- Merton, R. C. (1974). On the Pricing of Corporate Debt: The Risk Structure of Interest Rates. Journal of Finance 29(2), 449-470. <https://doi.org/10.1111/j.1540-6261.1974.tb03058.x>
- Newey, W. K., & West, K. D. (1987). A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. Econometrica 55(3), 703-708. <https://doi.org/10.2307/1913610>
- Qiao, F., Shi, Z., & Zhu, Y. (2025). Harness Machine Learning with Carry. Working paper, version of 31 May 2025. <https://www.pbcsf.tsinghua.edu.cn/__local/D/08/E0/762FDAFBA6C0E31DD3F3E0C0696_EE0D73B6_8D450E.pdf>
- 't Hoen, R.-J., Houweling, P., & Messow, P. (2025). True Value Investing in the Corporate Bond Market. Financial Analysts Journal 81(3), 100-121. <https://doi.org/10.1080/0015198X.2025.2483183>

## Appendix

### Settings

All dates, thresholds and seeds are in `config/study.toml`. Table 20 lists the main ones. The range of every tuned setting is the `SPACE` of the model's module in `src/cvml/models/`.

*Table 20. The main settings of the study.*

| Setting | Value |
|---|---|
| Development period, return months | 2008-01 to 2018-12 |
| Holdout, return months | 2019-01 to 2025-11 |
| Training window, months | 12 |
| Half-life of the weights, months | 3.0 |
| Groups of issuers, and different splits | 5 and 5 |
| Settings tried at each tuning date | 100, of which the first 25 are the same at every date |
| Months before the tuning date on which a setting is scored | 1, 3, 5 |
| Nets trained for each split of the issuers | 2 |
| Groups by signal, and by DTS | 5 and 5 |
| Fewest bonds to rank in a month | 50 |
| Level of the test | 0.05 |
| Power for the smallest reliable gap | 0.8 |
| Longest maturity as an input, years | 40.0 |
| Random seed | 20261223 |

### Inputs

*Table 21. The inputs of ridge, XGBoost and the neural net. Names in code type are those of the source files.*

| Group | Inputs | Known as of |
|---|---|---|
| Terms | log of maturity, log of age, log of the amount outstanding, `call`, `144a`, rating flags of two agencies (`spc_rat`, `mdc_rat`), industry (`ff17num`) | The month of the spread |
| Price movement within the month | `dvol`, `rvol`, both from daily returns | The month of the spread, without its last trading day |
| Price movement over a year | Volatility of the return over Treasuries in 12 months | One month before |
| Equity | `RealizedVol`, `IdioVol3F`, `Beta`, `High52`, `MaxRet`, `Mom12m`, `DolVol` | One month before |
| Accounts | `BMdec`, `BookLeverage`, `RoE`, `AssetGrowth`, `GP`, `NOA`, `ShareIss1Y`, `NetDebtFinance`, `Accruals` | One month before |

Ridge and the net get a flag for each missing value. XGBoost learns at each split where bonds with a missing value belong.

### How to reproduce

The code is in this repository. `uv sync` installs the locked packages, and `uv run python -m cvml.demo` runs a small version of the path on made-up data in about two minutes, without a download. `uv run python -m cvml.data.manifest fetch` downloads the public files and compares each with its recorded hash. The full study needs a Linux machine with an NVIDIA graphics card and takes days. [docs/README.md](README.md) gives the commands in order and the file each one writes.

A program fills the results in this text from the tables in `results/`. The few that come from checks outside this repository are named as such. The sentences around the numbers that depend on the outcome were written for every outcome of the rule before the tables of the holdout were there. The program picked the ones that fit the tables. The history of this repository cannot show that order, because the text joined it on 31 December, after those tables. One of these paragraphs was corrected afterwards, the one on the holdout in the conclusion: it had said that XGBoost seems to rank HY bonds better than ridge, and it had left out what the holdout shows in IG. Added after the tables of the holdout had been read: the marked paragraph in Section 4.2, the paragraph on how well the models explain spreads in Section 4.3, the one on financial and other firms in Section 5.2, two points in Section 6.8, the corrected p-value of the holdout gap in the abstract and in the conclusion, and short additions elsewhere. Some sentences about 2008 to 2018 and about the checks were corrected or completed, and one was taken out.

### Data credits

The bond data are from [Open Source Bond Asset Pricing](https://openbondassetpricing.com) by Alexander Dickerson, Cesare Robotti and Giulio Rossetti. The stock signals are from [Open Source Asset Pricing](https://www.openassetpricing.com) by Andrew Chen and Tom Zimmermann. Both are used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Everything here was calculated from their files, and any mistakes are mine.
