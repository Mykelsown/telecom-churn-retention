# Data

The data belongs to the client ("Company A", an anonymised telecom provider) and was
provided for the GCI World 2026 final assignment. It is **not** included in this
repository.

Place both files here before running the pipeline:

| File | Rows | Columns | Contents |
|---|---|---|---|
| `Client.csv` | 100,000 | 52 | subscriber, handset, household and demographic attributes |
| `Record.csv` | 100,000 | 51 | monthly usage and revenue averages, `churn` label, `months` in service |

Both files share the key `Customer_ID`. `churn = 1` means the customer left in the
31 to 60 days after the observation date.

No data? Run `python scripts/make_synthetic_data.py` to create files with the same
schema, so the pipeline can be run end to end.
