# Zippto Night Owl: analysis and CFO decision

**Decision memo (one page).** Do not expand the current night operation or free-delivery subsidy uniformly. Night contribution margin is negative; free delivery raises order frequency but reduces variable contribution per assigned user. Keep a holdout and run a targeted city/hour pilot with explicit margin guardrails.

## CFO memo

**Decision.** Do not expand the current night operation or free-delivery subsidy uniformly. Night contribution margin is negative; free delivery raises order frequency but reduces variable contribution per assigned user. Keep a holdout and run a targeted city/hour pilot with explicit margin guardrails.

**Evidence.**
1. **Night unit economics:** Night: INR -24.36; Day: INR 94.88. Store-night fixed costs include every night-enabled store-night from launch through 2026-11-22, including nights without orders.
2. **Customer behavior:** 85.72% (7,687 of 8,968 customers). This is repeat behavior among customers who already placed a night order, not a population-wide retention estimate.
3. **Free-delivery experiment:** night orders per assigned user were 0.7467 vs 0.6501 (difference 0.0966, 95% CI 0.0665 to 0.1253, permutation p <0.001). Conversion was 0.2153 vs 0.2118 (difference 0.0035, 95% CI -0.0048 to 0.0110, permutation p 0.375), while variable CM per assigned user changed by INR -12.73 (-14.21 to -11.11). Estimates are intent-to-treat and include all assigned users, including those with no night orders.

**Risks and guardrails.** The launch window is short (eight complete weeks plus a partial final day); the estimated frequency lift faded to approximately zero by week 8, so early novelty is not proof of durable habit. City balance was not detectably different (chi-square p=0.492); signup tenure had a small standardized difference (-0.026, p=0.009), so validate with covariate-adjusted sensitivity before final causal claims. Fully loaded margin depends on the provided 22% goods margin and the allocation of fixed store-night costs. Cross-user spillovers and treatment non-compliance cannot be ruled out from the supplied data.

## Twelve business answers

| ID | Question | Answer |
|---|---|---|
| Q1 | How many delivered orders are there after cleaning (all 16 weeks)? | 316,981 |
| Q2 | Net GMV by city since launch, ranked. | 1. Bengaluru: INR 32,123,771.74 | 2. Mumbai: INR 29,164,027.49 | 3. Gurugram: INR 17,017,372.66 | 4. Hyderabad: INR 16,815,852.52 |
| Q3 | Share of orders since launch that are night orders. | 16.89% |
| Q4 | Average GMV per order for night and day since launch. | Night: INR 475.08; Day: INR 575.30 |
| Q5 | On-time percentage for night and day since launch. | Night: 80.31%; Day: 66.58% |
| Q6 | Contribution margin per delivered order for night and day since launch. | Night: INR -24.36; Day: INR 94.88 |
| Q7 | City with the most negative contribution margin per night order. | Hyderabad: INR -54.67 per night order |
| Q8 | Night repeat rate among customers with at least one night order. | 85.72% (7,687 of 8,968 customers) |
| Q9 | Refunded GMV as a percentage of GMV for night and day since launch. | Night: 2.72%; Day: 1.81% |
| Q10 | Duplicate order rows removed. | 3,702 |
| Q11 | Raw rows with timestamps stamped in UTC. | 102,224 |
| Q12 | Night orders per assigned user since launch and percent lift. | Free delivery: 0.7467; Control: 0.6501; Lift: 14.85% |

Each answer's reproducible SQL query is in [`answers.csv`](answers.csv); the SQL references the logical `clean_orders` and `raw_orders` tables produced by the pipeline. The analysis is implemented in [`analysis.py`](analysis.py). Run the pipeline to create the full cleaned-order export locally.

## Data quality and cleaning

Timestamps with an explicit `Z` are UTC and converted to Asia/Kolkata. Naive app timestamps are treated as IST. City aliases are normalized and checked against the store dimension. Repeated `order_id` records are compared after these normalizations and deduplicated; refund rows end in `-R`, are deduplicated separately, and link to delivered orders by the base order ID. Test orders and non-delivered records are excluded from the delivered-order analysis.

| issue | rows_before | affected_rows | rows_after | resolution |
| --- | --- | --- | --- | --- |
| Raw rows | 340249 | 340249 | 340249 | Input row count; no transformation. |
| Repeated order IDs | 340249 | 3702 | 336547 | Keep one canonical record per order_id after normalizing city and IST timestamp. All repeated IDs agree on transaction fields. |
| Exact full-row duplicates (subset of repeated IDs) | 340249 | 1133 | 339116 | Reported as a diagnostic only; not subtracted separately from repeated order IDs. |
| Non-canonical city strings | 340249 | 102359 | 340249 | Trim/case-fold and map aliases to the four canonical cities; confirm against store dimension. |
| UTC-stamped timestamps | 340249 | 102224 | 340249 | Convert explicit Z timestamps from UTC to Asia/Kolkata; parse naive app timestamps as IST. |
| Naive IST timestamps | 340249 | 238025 | 340249 | Treat the app's timestamps without a timezone suffix as IST; do not shift them. |
| Night/day classification changes from UTC conversion | 102224 | 17710 | 102224 | Classify 00:00-04:00 only after converting UTC rows to IST; treating the raw UTC clock as local would misclassify these rows. |
| Test orders | 336547 | 900 | 335647 | Raw flags: 917; 900 unique order IDs remain after deduplication and are removed. |
| Refund rows (negative GMV) | 340249 | 10128 | 10005 | Deduplicate refund IDs separately; preserve signed negative GMV, strip -R to link to delivered order, and include refunds in net GMV/refund rate. |
| Missing delivered_minutes | 340249 | 18921 | 0 | All missing delivery-minute values are on non-delivered rows; no delivered order is imputed or dropped for this field. |
| Cancelled rows | 8793 | 132 | 8661 | 8,691 unique cancelled rows after deduplication; exclude 30 test rows and all remaining cancellations. |
| Non-delivered rows after deduplication and test removal | 335647 | 18666 | 316981 | Retain delivered rows only. 10,005 unique negative refund rows are linked to delivered orders by removing the -R suffix and used for net GMV/refund metrics. |
| Delivered rows | 321328 | 4347 | 316981 | 317,851 unique delivered orders after deduplication; remove 870 test orders. Final clean delivered population across all 16 weeks. |

Raw input rows: **340,249**. Clean delivered orders: **316,981**. UTC rows converted: **102,224**. Extra repeated-order rows removed: **3,702** (including 1,133 exact full-row duplicates). Refund records are not treated as orders; 10,005 unique negative refund rows were linked to delivered orders.

## Unit-economics method

Per delivered order, goods contribution is `22% × (GMV + linked negative refund GMV − discount)`, then delivery fee is added; rider cost by IST order hour and INR 7 packaging are subtracted. Night store cost is INR 2,300 per night-enabled store-night. For store-nights with orders, cost is allocated over that store-night's delivered night orders. Zero-order store-night cost is allocated over the same city's delivered night orders in that launch week; if the city-week has no night orders, the cost is allocated over that city's launch-period night orders. This makes the allocated cost reconcile to the full fixed cost while preserving a per-order dashboard view. No pre-launch store-night cost is charged. See [`margin_by_city_hour.csv`](margin_by_city_hour.csv) and [`store_nights.csv`](store_nights.csv).

## Experiment readout

Assignment counts and baseline checks are in [`experiment_balance.csv`](experiment_balance.csv); city-level counts are in [`experiment_balance_by_city.csv`](experiment_balance_by_city.csv). The treatment was compared with control on an intent-to-treat basis. Confidence intervals are 95% user-level bootstrap intervals (1,000 resamples); p-values use a two-sided permutation test preserving the observed group sizes (1,000 permutations). The AOV and CM/order statistics are ratios of user-level totals, resampled by customer. The minimum reported p-value is bounded by the finite permutation count.

| Outcome | Free delivery vs control | Difference (95% CI) | Permutation p |
|---|---:|---:|---:|
| Night conversion (share of assigned users) | 0.2153 vs 0.2118 | 0.0035 (-0.0048, 0.0110) | 0.375 |
| Night orders per assigned user | 0.7467 vs 0.6501 | 0.0966 (0.0665, 0.1253) | <0.001 |
| Night gross GMV per delivered night order | 475.5359 vs 474.5427 | 0.9932 (-4.4892, 5.8715) | 0.712 |
| Fully loaded night CM per assigned user | -26.6898 vs -7.2620 | -19.4278 (-20.7583, -18.0609) | <0.001 |
| Variable night CM per assigned user | 25.7081 vs 38.4422 | -12.7341 (-14.2065, -11.1074) | <0.001 |
| Fully loaded night CM per delivered night order | -35.7434 vs -11.1702 | -24.5733 (-26.2271, -22.9671) | <0.001 |
| Change in treatment-control night orders/user/week per launch week | -0.0029 vs 0.0005 | -0.0034 (-0.0043, -0.0025) | <0.001 |

The novelty slope is the linear trend in the weekly treatment-control difference over the eight complete launch weeks; the partial final day is excluded from that trend. Weekly treatment lift falls from 36.57% in week 1 to approximately zero in week 8. Weekly counts and treatment effects are in [`experiment_weekly.csv`](experiment_weekly.csv). A descriptive day-order comparison for night buyers is in [`bonus_day_behavior.csv`](bonus_day_behavior.csv).

## AI judgment

AI helped draft the repeatable cleaning, analysis, SQL answer table, and reporting code. Results were checked against raw-row and unique-ID counts, validated that all repeated IDs agree on transaction fields after IST/city normalization, checked that every refund base ID links to a delivered order, and reconciled allocated plus unallocated night-store costs to the full cost-sheet total.

One initial analysis pitfall was using pandas' inferred parser for mixed timestamp strings; that first comparison incorrectly made some repeated IDs appear to have different local times. Explicit mixed-format parsing and UTC-to-IST conversion showed the timestamps match. Repeated order IDs also are not all byte-for-byte copies: only 1,133 rows are exact duplicates, while the rest differ in source, timestamp representation, or city spelling. We report both counts and deduplicate only after comparing canonical transaction fields.

## Reproducibility

Run `python analysis.py` to regenerate the CSV outputs and this report. Install dependencies with `pip install -r requirements.txt`, then launch the interactive dashboard with `streamlit run app.py`.
