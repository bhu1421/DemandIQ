# Sales data

`sales.csv.gz` retains the 913,000 historical observations from the original repository. It was normalized from the committed Power BI history export at upstream revision `5066b55`. The conversion dropped six derived calendar columns, preserved the four original observation fields and reproduced every normalized row after decompression. The normalized CSV SHA-256 is `038f25690a65149c94f86ddd3deceda20c037a5cfd754cafdfc539a72992f2ed`. [Original export](https://github.com/Yahya-osama-mohmamed/store-demand-forecasting/blob/5066b55/dashboard/data/sales_history.csv) · [Kaggle dataset](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data)

| Field | Meaning |
|---|---|
| `date` | Trading date in YYYY-MM-DD format |
| `store` | Positive store identifier |
| `item` | Positive product identifier |
| `sales` | Nonnegative whole units sold on the date |

The dataset spans 2013-01-01 through 2017-12-31. There are ten stores, fifty products and 1,826 observations per store-product pair. The code repository uses the MIT license. Kaggle governs the competition data under its data terms. [Competition rules](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/rules)

The training CLI also accepts a compatible balanced panel through `--data`. Keep comparison runs separate with `--output-dir`. The dashboard's default history and artifact locations are configured for the bundled dataset.
