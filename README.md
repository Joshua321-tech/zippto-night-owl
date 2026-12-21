# Zippto Night Owl

An AI-assisted, reproducible analysis of whether midnight-to-4 AM grocery orders make or lose money.

## Deliverables

- [`REPORT.md`](REPORT.md): CFO decision memo, data-quality log, all 12 answers, experiment results, methods, risks, and AI judgment.
- [`answers.csv`](answers.csv): each of the 12 answers alongside its SQL query.
- [`experiment_summary.csv`](experiment_summary.csv): intent-to-treat effects, user-level bootstrap confidence intervals, and permutation p-values.
- [`experiment_weekly.csv`](experiment_weekly.csv): weekly order-frequency trend for the novelty check.
- [`data_quality.csv`](data_quality.csv): issue counts before and after cleaning.
- [`app.py`](app.py): interactive Streamlit dashboard with city, week, hour-band, hour, and experiment-group filters and order drill-down.
- [`analysis.py`](analysis.py): end-to-end cleaning and analysis pipeline.

The app and report are computed from the supplied source files. The checked-in CSVs are compact result snapshots; running `python analysis.py` regenerates the full result set under `outputs/`. The generated `outputs/clean_orders.csv` is intentionally excluded from Git because it is reproducible and about 63 MB. The dashboard rebuilds cleaned data automatically if that file is absent. Source files can be read individually or from `dataset.zip`, which keeps the repository upload within GitHub's per-file limit.

## Source data

`dataset.zip` contains the supplied orders, customer/store/rider dimensions, experiment assignments, cost sheets, and business questions. The analysis reads the archive directly, so deployment does not require the individual CSVs.

## Run locally

Use Python 3.10 or later:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python analysis.py
python -m streamlit run app.py
```

Run the focused checks with:

```powershell
python -m unittest test_analysis -v
```

## Cleaning and metric definitions

- `Z` timestamps are UTC and converted to Asia/Kolkata. Naive app timestamps are treated as IST before classifying night orders.
- City aliases are normalized to the four canonical cities and checked against the store dimension.
- Duplicate business records are detected by `order_id` after canonicalizing city and timestamp. Refund IDs end in `-R`; they are deduplicated separately and joined to the original delivered order by the base ID.
- The delivered-order population excludes test, cancelled, and refund event rows. Negative refund GMV is retained as a linked adjustment to the original sale.
- Net revenue per order is `22% × (GMV + linked negative refund GMV − discount) + delivery fee`. Subtract rider cost for the IST order hour and INR 7 packaging.
- Night-store fixed cost is INR 2,300 per night-enabled store-night from launch through the last observed post-launch order date. Non-empty store-nights are allocated to their delivered night orders; empty-store-night cost is spread across the city's night orders in the same week, with a city-period fallback if a full city-week has no night orders. The allocation reconciles to the total fixed cost and is described in the report.
- Experiment outcomes use all assigned customers (intent-to-treat), including those with no night orders. Confidence intervals resample customers; p-values come from two-sided permutations preserving assigned group sizes.

## Publish and deploy

Repository: https://github.com/Joshua321-tech/zippto-night-owl

The public dashboard URL will be added here after the Streamlit Community Cloud deployment completes. To deploy:

1. In Streamlit Community Cloud, create an app from this repository's `main` branch and set the main file to `app.py`.
2. Keep the default dependency file, `requirements.txt`, and deploy.
3. Open the public dashboard URL and verify it loads before submitting both links.

The supplied source dataset is included as `dataset.zip`. If competition rules prohibit redistributing the supplied data, remove the archive from the public repo and configure a permitted data source before deployment; never commit secrets.
