# Data Card: RiskBridge

**Dataset:** U.S. Small Business Administration 7(a) FOIA extract  
**Version:** 0.1.0  
**As-of date:** 2026-09-30  
**Panel:** 305,972 resolved loans, FY2010-2016

---

## 1. Provenance

| Item | Value |
|---|---|
| Publisher | U.S. Small Business Administration |
| Dataset page | <https://data.sba.gov/dataset/7a-504-foia> |
| Source file | `FOIA_7a_FY2010_FY2019_asof_260930.csv` |
| Local filename | `data/raw/sba_7a_fy2010_2019.csv` |
| Raw size | 255,300,948 bytes |
| Raw SHA-256 | `39AA32B71FB5DBB4BFB178C9B3D597C92BB6903622027C2F8360D13E57D0ABB2` |
| Data dictionary | `7a_504_foia_data_dictionary.xlsx` (same SBA page) |
| License | Public U.S. government data (FOIA release) |

The SBA publishes quarterly FOIA extracts of its 7(a) and 504 loan programs. The extract contains loan-level approval, borrower, lender, and outcome fields. RiskBridge uses only the columns needed for application-time credit risk and a resolved outcome.

The raw file is **not committed** to the repository. The cleaned panel is committed so the app and reports can be inspected without a 255 MB download.

---

## 2. What was removed

The following fields are dropped before the modelling panel is written:

| Field | Why removed |
|---|---|
| `BorrName` | Borrower identity |
| `BorrStreet` | Borrower address |
| `BorrCity` | Borrower address |
| `BorrZip` | Borrower address |
| `BankName` | Lender identity |
| `BankStreet` | Lender address |
| `BankCity` | Lender address |
| `BankZip` | Lender address |
| `LocationID` | SBA location identifier |
| `BankFDICNumber` | Lender identifier |
| `BankNCUANumber` | Lender identifier |

`BorrState` is used only to derive a five-level Census region; the state itself is not retained in the panel. `loan_id` is a synthetic row identifier (`RB-0000001`), not an SBA loan number. The panel therefore contains no direct borrower or lender identifiers.

**Residual re-identification risk:** loan amount, term, rate, approval year, sector, and region could, in combination, identify a unusual loan. The data is public at the loan level, so this is a transparency choice, not a confidentiality guarantee. Do not join the panel to other public files to attempt re-identification.

---

## 3. Selection

Starting from the raw FOIA extract, the build keeps a loan only if:

- `LoanStatus` is `PIF` or `CHGOFF` (resolved outcome).
- `ApprovalFY` is between 2010 and 2016.
- `GrossApproval` is between $1,000 and $5,000,000.
- `TermInMonths` is between 1 and 300.
- `InitialInterestRate` is between 0 and 20%.
- `ApprovalDate` parses successfully.

This yields **305,972 rows**:

| Split | Fiscal years | Rows | Defaults | Default rate |
|---|---|---:|---:|---:|
| Train | 2010-2013 | 159,184 | 11,604 | 7.29% |
| Validation | 2014 | 43,517 | 2,932 | 6.74% |
| Test | 2015-2016 | 103,271 | 7,880 | 7.63% |
| **Total** | **2010-2016** | **305,972** | **22,416** | **7.33%** |

The validation split is further divided 50/50, stratified on the target:

| Validation half | Rows | Defaults |
|---|---:|---:|
| Calibration | 21,758 | 1,466 |
| Policy | 21,759 | 1,466 |

Processed panel SHA-256: `B4CBCCFB9BBDDE9FF53148498CD35A91C49B0EDF45BB6A646238465501D84E4A`.

---

## 4. Schema

| Column | Type | Description | Source |
|---|---|---|---|
| `loan_id` | string | Synthetic row ID | Generated |
| `approval_year` | int16 | Fiscal year of approval | `ApprovalFY` |
| `split` | string | `train`, `validation`, `test` | Generated |
| `target` | int8 | 1 = `CHGOFF`, 0 = `PIF` | `LoanStatus` |
| `gross_approval` | float64 | Approved amount | `GrossApproval` |
| `term_months` | float64 | Term in months | `TermInMonths` |
| `initial_rate` | float64 | Initial rate (%) | `InitialInterestRate` |
| `guarantee_ratio` | float64 | SBA guaranteed / gross approval, clipped [0,1] | `SBAGuaranteedApproval` |
| `log_amount` | float64 | `log1p(gross_approval)` | Derived |
| `jobs_per_100k` | float64 | Jobs supported per $100k, clipped [0,100] | `JobsSupported` |
| `fixed_rate` | int8 | 1 if fixed rate | `FixedorVariableInterestInd` |
| `collateral` | int8 | 1 if collateral indicated | `CollateralInd` |
| `revolver` | int8 | 1 if revolving | `RevolverStatus` |
| `franchise` | int8 | 1 if franchise code present | `FranchiseCode` |
| `business_age` | category | Coarse age band | `BusinessAge` |
| `business_type` | category | Corporation/individual/partnership | `BusinessType` |
| `processing_method` | category | SBA processing channel | `ProcessingMethod` |
| `sector` | category | NAICS 2-digit sector | `NaicsCode` |
| `region` | category | Census region | `BorrState` |
| `lgd_observed` | float64 | Charge-off / gross approval for defaults only, clipped [0,1.5] | `GrossChargeOffAmount` |

### 4.1 Target definition

`target = 1` when `LoanStatus` is `CHGOFF`; `target = 0` when `PIF`.

This is a **resolved charge-off** definition, not a 90+ days-past-due definition. A loan that is currently delinquent but not charged off is not in the panel. A loan that was charged off and later recovered remains `CHGOFF`; `lgd_observed` captures the gross charge-off amount, not net recovery.

### 4.2 Observed LGD

`lgd_observed` is the gross charge-off amount divided by gross approval, clipped to [0, 1.5], for defaulted loans only. Performing loans have `NaN`.

The observed clipped mean is approximately **69.6%**, which is why the base-case LGD is **70% gross**. This is a gross program view; the SBA guarantee is a separate lender-view sensitivity. Realized workout recoveries are not fully observed in the file.

---

## 5. Quality checks

`riskbridge.data.validate` enforces:

- Required columns and a non-empty panel.
- Unique `loan_id`.
- Binary `target`.
- Split labels in `{train, validation, test}`.
- Each split has at least 1,000 rows.
- Approval year falls inside the configured split bounds.
- Positive gross approval.
- Term and rate inside configured bounds.
- Guarantee ratio in [0, 1].
- No missing feature values.
- No empty category labels.
- Global default rate in [2%, 25%].
- Defaulted loans have an observed LGD; performing loans do not.
- No PII columns in the panel.

The build also checks that `LoanStatus` values are normalized (spaces removed, uppercased) before the `PIF`/`CHGOFF` filter.

---

## 6. Known biases and limitations

### 6.1 Resolved-loan selection

Only `PIF` and `CHGOFF` loans enter the panel. Active `EXEMPT` loans are excluded. Later vintages are less resolved, so the observed default rate can be biased. This is a right-censoring problem: a 2016 loan that is still performing may charge off after the file's as-of date. The test years (2015-2016) are the most exposed.

### 6.2 Approval selection

Only approved loans are observed. The model inherits the SBA lenders' prior underwriting and cannot learn from rejected applications. There is no reject inference. A production model must account for the lender's selection mechanism.

### 6.3 Program and product mix

SBA 7(a) includes several products and processing channels with different risk profiles. `processing_method` and `term_months` partly capture this, but the file does not contain loan purpose, covenant structure, or pricing rationale. The term coefficient is a **product/purpose proxy**, not a causal effect.

### 6.4 Self-reported and coarse fields

`JobsSupported` is lender-reported and may be inconsistent. `BusinessAge` is a coarse categorical band, not a continuous firm age. `BusinessType` is a legal form, not an industry or size measure.

### 6.5 No financial statements

The file has no revenue, cash flow, leverage, liquidity, bureau score, or collateral value. The model is a public-benchmark demonstration, not a substitute for a lender's application data.

### 6.6 U.S. program context

SBA guarantee rules, lender channels, and loan products differ from Chinese SME lending. The method transfers; the coefficients, calibration, and 70% cutoff do not.

### 6.7 No protected attributes

The file has no applicant race, sex, age, or other protected attribute. The access audit by business segment is not a disparate-impact test and cannot support a fair-lending claim.

---

## 7. Reproducibility

```powershell
$env:PYTHONPATH='src'
python -m riskbridge.data.load --config configs/base.yaml --force
```

This reads `data/raw/sba_7a_fy2010_2019.csv`, applies the selection and transformations, writes `data/processed/loans.parquet`, and prints the split sizes and default rates.

To verify the raw file:

```powershell
Get-FileHash data/raw/sba_7a_fy2010_2019.csv -Algorithm SHA256
```

Expected: `39AA32B71FB5DBB4BFB178C9B3D597C92BB6903622027C2F8360D13E57D0ABB2`.

---

## 8. Licensing and attribution

The source data is a public U.S. government FOIA release. Cite the SBA dataset if you reuse it. The RiskBridge code is MIT-licensed; the derived panel inherits the source data's public status.

---

*This data card is part of a portfolio case study. It documents a public benchmark, not a proprietary lender portfolio.*
