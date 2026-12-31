By a rule fixed before any result, the verdict is **"No detectable edge"** in both universes. From
2008 to 2018 the XGBoost and the ridge portfolio both lose money after costs. In investment grade
their Sharpe ratios after costs cannot be told apart. In high yield that of XGBoost is higher: the
gap is {{results/dev/comparison.csv; universe=hy,arm=m1,against=l1,setting=main,bonds=all; difference; +.2f}} (95% interval {{results/dev/comparison.csv; universe=hy,arm=m1,against=l1,setting=main,bonds=all; ci_low; +.2f}} to {{results/dev/comparison.csv; universe=hy,arm=m1,against=l1,setting=main,bonds=all; ci_high; +.2f}}) in those years and {{results/holdout/comparison.csv; universe=hy,arm=m1,against=l1,setting=main,bonds=all; difference; +.2f}} ({{results/holdout/comparison.csv; universe=hy,arm=m1,against=l1,setting=main,bonds=all; ci_low; +.2f}} to {{results/holdout/comparison.csv; universe=hy,arm=m1,against=l1,setting=main,bonds=all; ci_high; +.2f}}) in the
holdout, 2019 to 2025. There its p-value, corrected for the two universes, is {{results/holdout/attrition.csv; table=comparison,variant=main,universe=hy; adjusted_p_value; .3f}}. That gap is
fragile. From 2008 to 2018 it owes much to two months of the financial crisis, and it shrinks when
risk is controlled in another way or without account data. None of these three drops was itself
tested.

The whole study, with its limits, is in [the paper](docs/PAPER.md).
