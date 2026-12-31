# The tests

```sh
uv run pytest
```

The tests in `realdata/` need the public files and skip without them; some also need a GPU.
Everything else runs on invented data.

## Numbers in test names

A number such as `C07` in `test_C07_gap_is_not_bridged` is the entry in the study's list of checks
that the test covers. This is what each one checks.

### The data

| Number | Checks that |
|---|---|
| C01 | the raw files match the manifest and are read-only |
| C02 | a changed, missing or wrong raw file is named and never read |
| C03 | there is one row per bond and month |
| C04 | the columns of the real panel are in the stated units |
| C05 | the prices of consecutive months chain together |
| C06 | a row's signals were observed before the price that ends its return |
| C07 | next month is month `t + 1` exactly, and a gap is not bridged |
| C08 | the shares of bonds with and without a next return are as expected |
| C09 | a bond that defaults next month stays in and keeps its loss |
| C10 | a bond in default is not eligible, and every row says why it is out |
| C11 | every change in the number of rows is accounted for and logged |
| C12 | the order of the input rows changes nothing |
| C13 | a stock signal reaches a bond one month after its date, never the same month |
| C14 | many bonds may share a stock row, and a stock month appears once |
| C15 | how many bonds carry each stock signal |
| C16 | stock rows after the last bond month are dropped |
| C17 | trading costs and their fallback are never missing or negative |
| C18 | the dealer spread needs both a bid and an ask |
| C19 | the credit spread is found at both ends of a return, and stays missing otherwise |
| C20 | nothing of the holdout can be read before it is opened |
| C52 | convexity is in years squared |

### What the models see and how they are fitted

| Number | Checks that |
|---|---|
| C21 | the future does not change any input |
| C22 | the 12-month volatility uses no return of its own or a later month |
| C23 | a banned input can not be registered |
| C24 | the volatility window is in calendar months and needs enough of them |
| C25 | a missing input keeps the row and is not filled from another month |
| C37 | no issuer is in both the training and the scored rows |
| C38 | each protocol trains on the months and folds it says |
| C39 | folds are the same in every process and follow the seed |
| C43 | a mispricing planted in made-up data is found and earns a return |
| C44 | where the truth is linear, the flexible model does not beat ridge falsely |
| C45 | where inputs interact, the flexible model fits better than ridge |
| C46 | without mispricing there is no return but carry, and a look-ahead is caught |
| C47 | tuning uses nothing from the retuning month on |
| C48 | every model is tuned with the same budget, on issuers it did not see, and never on returns |
| C50 | every eligible bond of every month gets a signal |
| C84 | the spread quintiles and the ranks within them |
| C85 | the variants differ from the main model only where they say |
| C86 | the models that predict quintiles find a planted mispricing |
| C87 | a gross data error moves a squared loss more than a Huber loss |
| C90 | the settings chosen once ignore 2008 and later |
| C92 | the long training window holds every past month with equal weight |

### Portfolios and statistics

| Number | Checks that |
|---|---|
| C26 | next month's return, used as a signal, earns from the right side |
| C27 | shuffled signals earn nothing |
| C28 | a neutral signal has mean zero in every risk group |
| C29 | turnover, costs, weights and returns, worked by hand |
| C30 | a portfolio that only drifts does not trade |
| C31 | net return is gross return less cost |
| C32 | ties, too few bonds and infinite signals are handled as stated |
| C33 | the scale of a signal and rounding change nothing |
| C34 | the two tests of a mean match a second implementation |
| C35 | the decision test keeps its level |
| C36 | the adjusted Sharpe ratio and the smallest detectable effect are right |
| C40 | the publisher's factor returns are rebuilt from the bond panel |
| C41 | the same for returns over Treasuries |
| C42 | planted mistakes in the rebuild fail its limits |
| C51 | both sides of a comparison hold the same bonds |
| C53 | the parts of a return add up to it |
| C55 | the better volatility forecast wins in a made-up world |
| C56 | dropping bonds with missing accounts is counted |
| C57 | the returns of bonds that vanish are filled in as stated |
| C58 | the long-only portfolio meets every limit, using nothing later than the trade |
| C59 | a signal that says nothing trades only what the limits and forced sales need |
| C77 | borrowing more can not win the comparison |
| C78 | equal Sharpe ratios are not told apart, and the stated smallest gap is found |
| C79 | a gain from more carry is not counted as mispricing |
| C80 | the parts of the Sharpe ratio add up to the primary number |
| C81 | a default loss is in its own part and counts against the model |
| C82 | the verdict follows the rule for every combination of the six conditions |
| C83 | the market and carry factors, worked by hand |
| C105 | months with too few bonds stop the run or leave a row without numbers |
| C114 | the replaced shares and fit averages of `checks.csv` follow from the committed tables |

### Retuning

| Number | Checks that |
|---|---|
| C88 | where nothing changes, no market regime is found |
| C89 | where something changes, it is found |
| C91 | the advantage of a date's own settings, worked a second way |
| C100 | a lucky random draw does not count as an advantage |
| C111 | the published counts of the made-up worlds follow from the published table |
| C112 | the checks chosen after a result was seen follow from its committed months |

### Long runs and the compute machine

| Number | Checks that |
|---|---|
| C49 | a run stopped anywhere and resumed gives the same result |
| C70 | code with uncommitted changes is not sent |
| C71 | two jobs run side by side in separate folders |
| C72 | memory limits and locks hold |
| C73 | a job outlives the connection that started it |
| C74 | an interrupted write or build leaves nothing half made |
| C75 | only the project's own units and folder are touched |
| C76 | a job is refused when the disk or the GPU it needs is missing |
| C93 | a crash at exit after all work is done counts as success |
| C94 | a crashed worker is replaced, and a fault that repeats stops the run |
| C95 | a damaged or foreign unit of work is never read as valid |
| C96 | many short GPU workers in a row all finish |
| C97 | a unit computed again gives the same numbers |
| C98 | a pool process that dies is retried, and none is left behind |
| C99 | two results agree only within the stated tolerance |
