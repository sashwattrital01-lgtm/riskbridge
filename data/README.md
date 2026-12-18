# Data

RiskBridge runs on a public, loan-level benchmark: the U.S. Small Business
Administration's **7(a) FOIA extract**. The raw file is not committed. The
cleaned panel and generated reports are committed so the app and PDF can be
inspected without a 255 MB download.

## Source

| Field | Value |
|---|---|
| Publisher | U.S. Small Business Administration |
| Dataset page | <https://data.sba.gov/dataset/7a-504-foia> |
| Source file | `FOIA_7a_FY2010_FY2019_asof_260930.csv` |
| Local filename | `data/raw/sba_7a_fy2010_2019.csv` |
| As-of date | 2026-09-30 |
| Raw size | 255,300,948 bytes |
| Raw SHA-256 | `39AA32B71FB5DBB4BFB178C9B3D597C92BB6903622027C2F8360D13E57D0ABB2` |
| License | Public U.S. government data (FOIA release) |

The source page also publishes a data dictionary:
`7a_504_foia_data_dictionary.xlsx`.

## Download

1. Open the dataset page.
2. Download the 7(a) FOIA CSV whose filename ends in `asof_260930.csv`.
3. Save it as `data/raw/sba_7a_fy2010_2019.csv`.
4. Run the build:

```powershell
$env:PYTHONPATH='src'
python -m riskbridge.data.load --config configs/base.yaml --force
```

Verify the SHA-256 before building if you need byte-level provenance:

```powershell
Get-FileHash data/raw/sba_7a_fy2010_2019.csv -Algorithm SHA256
```

## What the build keeps

Only application-time fields and the resolved outcome are retained. Borrower
names, street addresses, cities, ZIP codes, bank names, bank addresses, bank
ZIPs, location IDs, FDIC numbers, and credit-union numbers are dropped before
the modelling panel is written. The panel keeps a Census region, not the
borrower's state.

| Column | Role |
|---|---|
| `loan_id` | Synthetic row identifier (`RB-0000001`), not an SBA identifier |
| `approval_year` | Fiscal year of approval |
| `split` | `train`, `validation`, or `test` |
| `target` | 1 if `CHGOFF`, 0 if `PIF` |
| `gross_approval` | Approved loan amount |
| `term_months` | Loan term in months |
| `initial_rate` | Initial interest rate (%) |
| `guarantee_ratio` | SBA guaranteed amount / gross approval, clipped to [0, 1] |
| `log_amount` | `log1p(gross_approval)` |
| `jobs_per_100k` | Jobs supported per $100,000 approved, clipped to [0, 100] |
| `fixed_rate` | 1 if fixed-rate, else 0 |
| `collateral` | 1 if collateral indicated, else 0 |
| `revolver` | 1 if revolving, else 0 |
| `franchise` | 1 if a franchise code is present, else 0 |
| `business_age` | Coarse business-age band |
| `business_type` | Corporation, individual, partnership, or unknown |
| `processing_method` | SBA processing channel |
| `sector` | NAICS 2-digit sector name |
| `region` | Census region derived from borrower state |
| `lgd_observed` | Charge-off amount / gross approval for defaults only |

## Selection and exclusions

- Keep only resolved loans: `PIF` or `CHGOFF`.
- Keep approvals in FY2010-2016.
- Keep gross approval in [$1,000, $5,000,000].
- Keep term in [1, 300] months and initial rate in [0, 20]%.
- Drop rows with an unparseable approval date.

Processed panel: **305,972 rows**, SHA-256
`B4CBCCFB9BBDDE9FF53148498CD35A91C49B0EDF45BB6A646238465501D84E4A`.

## Known limitations

- **Resolved-loan selection.** Active `EXEMPT` loans are excluded. Later
  vintages are less resolved, which can bias the observed default rate.
- **No reject inference.** Only approved loans are observed, so the model
  inherits the SBA lenders' prior selection.
- **Charge-off, not delinquency.** `CHGOFF` is a terminal workout outcome, not
  a 90+ days-past-due definition.
- **No borrower financials.** The file has no revenue, cash flow, bureau score,
  or balance sheet. The model is a public-benchmark demonstration, not a
  substitute for a lender's own application data.
- **U.S. program, not China.** The method transfers to Chinese SME lending; the
  coefficients and thresholds do not.
