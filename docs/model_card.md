# Model Card: RiskBridge

**Version:** 0.2.0
**Date:** 2026-12-18
**Models:** WOE logistic scorecard; histogram gradient boosting with isotonic calibration  
**Target:** `CHGOFF` versus `PIF` on resolved U.S. SBA 7(a) loans

---

## 1. Model details

| Item | Value |
|---|---|
| Developed by | RiskBridge Project |
| Model type | Binary credit-risk classifier with a separate cutoff policy |
| Scorecard | Weight-of-evidence bins + L2 logistic regression |
| Champion | `HistGradientBoostingClassifier` + isotonic calibration |
| Calibration | Isotonic regression on the FY2014 calibration half |
| Champion selection | Validation policy-half AUC |
| Primary policy | 70% approval target |
| Input | 14 application-time features |
| Output | Calibrated PD, expected loss, expected profit, reason codes |
| Version | 0.2.0 (portfolio build) |

The model is a **public-benchmark demonstration**, not a production credit score. It was trained on U.S. SBA 7(a) data and has not been validated on a Chinese lender's portfolio, a live application flow, or a rejected-applicant population.

### 1.1 Scorecard

The scorecard bins each feature and encodes it as weight of evidence (WOE). Features with information value (IV) below 0.02 or above 5.0 are dropped. Eleven of fourteen features were selected:

| Feature | IV | Selected |
|---|---:|---|
| `term_months` | 2.252 | Yes |
| `processing_method` | 0.133 | Yes |
| `initial_rate` | 0.111 | Yes |
| `guarantee_ratio` | 0.070 | Yes |
| `sector` | 0.041 | Yes |
| `business_age` | 0.032 | Yes |
| `jobs_per_100k` | 0.029 | Yes |
| `collateral` | 0.028 | Yes |
| `log_amount` | 0.025 | Yes |
| `region` | 0.023 | Yes |
| `fixed_rate` | 0.023 | Yes |
| `revolver` | 0.009 | No (low IV) |
| `business_type` | 0.008 | No (low IV) |
| `franchise` | 0.000 | No (low IV) |

Term dominates the scorecard's IV. That is a real product signal: short-term SBA Express loans default far more often than long-term real-estate loans. Term is known at approval, so it is not target leakage, but it proxies for loan purpose and lender process, which the file does not contain.

WOE coefficients are on the WOE scale, not the raw feature scale. A positive coefficient means the bin's WOE is associated with higher odds of default after controlling for the other selected features. Reason codes report the largest positive log-odds contributions for an applicant.

### 1.2 Gradient boosting

A scikit-learn `HistGradientBoostingClassifier`:

| Hyperparameter | Value |
|---|---:|
| `max_iter` | 350 |
| `learning_rate` | 0.06 |
| `max_leaf_nodes` | 31 |
| `min_samples_leaf` | 40 |
| `l2_regularization` | 1.0 |
| `early_stopping` | True |
| `validation_fraction` | 0.1 |
| `n_iter_no_change` | 20 |
| `random_state` | 42 |

Categorical features are one-hot encoded with `handle_unknown="ignore"` and `min_frequency=0.01`. The model is calibrated with isotonic regression on the validation calibration half.

---

## 2. Intended use

### 2.1 Primary use

- Demonstrate a complete SME credit-risk workflow: data cleaning, feature construction, PD modelling, calibration, cutoff policy, expected loss, profit, reason codes, access audit, and monitoring.
- Support a **shadow-mode pilot** in which recommendations are logged but do not change credit decisions.
- Provide a reproducible benchmark for comparing a simple scorecard against a nonlinear challenger on the same temporal split.

### 2.2 Out-of-scope use

- **Production credit decisions.** The model has no borrower financials, no bureau data, no reject inference, and no live validation.
- **China lending decisions.** The coefficients and cutoff are U.S.-specific. A China pilot requires local data and local validation.
- **Protected-class fair-lending certification.** The SBA file has no race, sex, age, or other protected attributes. The access audit is a business-segment analysis, not a disparate-impact compliance test.
- **Pricing or capital allocation.** The profit model is a planning tool with explicit assumptions, not an audited unit-economics model.
- **Collections or fraud.** The target is charge-off, not delinquency, fraud, or recovery.

---

## 3. Training data

| Split | Fiscal years | Rows | Default rate |
|---|---|---:|---:|
| Train | 2010-2013 | 159,184 | 7.29% |
| Validation (calibration) | 2014 (50%) | 21,758 | 6.74% |
| Validation (policy) | 2014 (50%) | 21,759 | 6.74% |
| Test | 2015-2016 | 103,271 | 7.63% |

- **Target:** 1 if `LoanStatus = CHGOFF`, 0 if `PIF`.
- **Exclusions:** active `EXEMPT` loans, cancelled commitments, loans outside $1,000-$5,000,000, terms outside 1-300 months, rates outside 0-20%, and unparseable approval dates.
- **Privacy:** borrower names, street addresses, cities, ZIPs, bank names/addresses/ZIPs, location IDs, FDIC numbers, and credit-union numbers are dropped before the panel is written. The panel keeps a Census region, not the borrower's state.

See the [data card](data_card.md) for provenance and checksums.

### 3.1 Features

| Feature | Type | Source | Note |
|---|---|---|---|
| `log_amount` | Continuous | `GrossApproval` | `log1p` transform |
| `term_months` | Continuous | `TermInMonths` | Known at approval; product/purpose proxy |
| `initial_rate` | Continuous | `InitialInterestRate` | Percent |
| `guarantee_ratio` | Continuous | `SBAGuaranteedApproval / GrossApproval` | Clipped to [0, 1] |
| `jobs_per_100k` | Continuous | `JobsSupported` | Clipped to [0, 100]; self-reported |
| `fixed_rate` | Binary | `FixedorVariableInterestInd` | 1 if fixed |
| `collateral` | Binary | `CollateralInd` | 1 if collateral indicated |
| `revolver` | Binary | `RevolverStatus` | 1 if revolving |
| `franchise` | Binary | `FranchiseCode` | 1 if a franchise code is present |
| `business_age` | Categorical | `BusinessAge` | Coarse bands; "Unknown" retained |
| `business_type` | Categorical | `BusinessType` | Corporation/individual/partnership |
| `processing_method` | Categorical | `ProcessingMethod` | SBA channel; shifted over time |
| `sector` | Categorical | `NaicsCode` | NAICS 2-digit sector |
| `region` | Categorical | `BorrState` | Census region |

### 3.2 Known data biases

- **Resolved-loan selection.** Later vintages are less resolved, which can bias the observed default rate.
- **Approval selection.** Only approved loans are observed; no reject inference.
- **Self-reported jobs.** `JobsSupported` may be inconsistent across lenders.
- **Coarse business age.** The SBA categories are not a continuous firm age.
- **No financial statements.** Revenue, cash flow, leverage, and bureau score are absent.
- **U.S. program context.** SBA guarantee rules, lender channels, and loan products differ from Chinese SME lending.

---

## 4. Calibration and performance

### 4.1 Out-of-time test (calibrated)

| Model | AUC | Gini | KS | Brier | Log loss | ECE | Mean PD | Observed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scorecard | 0.9168 | 0.8337 | 0.7278 | 0.0497 | 0.1662 | 0.0118 | 6.54% | 7.63% |
| **Gradient boosting** | **0.9624** | **0.9248** | **0.8264** | **0.0346** | **0.1191** | **0.0057** | 7.06% | 7.63% |

Bootstrap 95% AUC interval for the champion: **0.9609 to 0.9643** (100 resamples).

Both models under-predict the level slightly (mean PD below 7.63%). That is expected: the calibration was fit on FY2014, and the FY2015-16 cohort defaults more often. A production system would re-anchor the calibration and the cutoff each vintage.

### 4.2 Validation versus test

| Model | Validation AUC | Test AUC |
|---|---:|---:|
| Scorecard | 0.9072 | 0.9168 |
| Gradient boosting | 0.9670 | 0.9624 |

The champion was selected on the validation policy half, not test. The test AUC is close to validation, which is reassuring for ranking; the level drift is the more important production issue.

### 4.3 Policy performance

At the primary 70% approval target:

| Metric | Gradient boosting | Scorecard |
|---|---:|---:|
| Test approval | 73.4% | 71.9% |
| Test bad rate | 0.33% | 0.86% |
| Test EL rate | 18 bps | 81 bps |
| Profit / loan | $10,268.96 | $10,737.76 |
| Total profit | $778.71M | $797.41M |

At the profit-maximizing cutoff:

| Metric | Gradient boosting | Scorecard |
|---|---:|---:|
| Test approval | 85.4% | 78.5% |
| Test bad rate | 0.81% | 1.10% |
| Test EL rate | 53 bps | 90 bps |
| Profit / loan | $10,601.64 | $11,072.93 |
| Total profit | $934.53M | $898.03M |

The ranking reverses depending on the objective. This is documented, not smoothed over.

---

## 5. Decision policy

The primary policy sets the cutoff at the **70th percentile of validation PD**. Applying it to whole groups of tied scores approves 71.54% of the gradient boosting validation cohort and **73.43%** of the test cohort. A shift in this share alone does not establish a calibration problem.

| Policy | Rule | Test outcome (champion) |
|---|---|---|
| Approval target: 70% | 70th percentile PD | 73.4% approval, 0.33% bad |
| Risk appetite: 5% bad | Highest cutoff with validation realized bad ≤5% | 95.9% approval, 4.67% bad |
| EL budget: 4% | Highest cutoff with validation EL ≤4% | 100% approval, 7.63% bad |
| Profit max | Max total modeled profit | 85.4% approval, 0.81% bad |

The 5% rule remains within its limit for gradient boosting. The scorecard reaches 5.76% on test. The separate 4% expected loss rule admits both full validation books. Gradient boosting reaches 4.006% on test.

The [review simulation](validation_protocol.md#53-manual-review) puts a second boundary above the automatic approval cutoff. In the default example, scores above 0.9852% through 2.2500% enter review for gradient boosting. The app compares unrounded probabilities. Scorecard factors describe only the logistic model and cannot explain a gradient boosting prediction.

---

## 6. Segment behavior

At the 70% cutoff, the champion's approval ratios are:

| Segment | Lowest group | Highest group | Ratio |
|---|---|---|---:|
| Amount | Q4 largest | Q1 smallest | 0.92 |
| Business age | Startup | 5+ years | 0.92 |
| Region | Territories | West | 0.80 |
| Sector | Agriculture | Finance and insurance | 0.63 |
| Term | <=3 years | 5-7 years | 0.05 |

The term gap is the dominant access issue: **4.3%** approval for loans of 3 years or less versus **87.9%** for 5-7 year loans. The model is effectively exiting short-duration SBA Express lending at this cutoff.

The audit describes access by business segment. The file lacks protected attributes, so these results cannot establish fair-lending compliance.

---

## 7. Limitations and risks

### 7.1 Statistical

- **No reject inference.** The model learns from approved loans only. It may not generalize to the rejected population.
- **Resolved-loan selection.** Active loans are excluded; later vintages are less resolved.
- **Calibration drift.** The test vintage defaults more often than the calibration vintage. Re-anchor each vintage.
- **Feature drift.** `processing_method` PSI 0.709 and `guarantee_ratio` PSI 0.495 between train and test. Score PSI is 0.015. Monitor both features and scores.
- **Constant LGD.** The model uses 70% gross LGD. Realized recoveries vary by loan, vintage, and workout.
- **Simplified profit.** Funding, servicing, fee, fixed-cost, and average-balance assumptions are planning inputs, not audited economics.

### 7.2 Operational

- **No live integration.** The app reads batch artifacts; there is no loan-origination-system integration.
- **No automated retraining.** The pipeline is reproducible but not scheduled.
- **No model-risk sign-off.** The LGD and profit assumptions need finance and model-risk review before capital use.
- **No adverse-action process.** Reason codes are illustrative; a regulated adverse-action notice requires legal and compliance review.

### 7.3 Fairness

- **No protected attributes.** The SBA file cannot support a disparate-impact test for race, sex, age, or other protected classes.
- **Proxy risk.** Term, sector, region, and business age can correlate with protected attributes. The access audit is a screening tool, not a defense.
- **China transfer.** A China pilot needs a lawful basis for protected-attribute analysis and a separate fair-lending review.

---

## 8. Monitoring

A production pilot should monitor:

| Metric | Green | Amber | Red |
|---|---|---|---|
| Score PSI | < 0.10 | 0.10-0.25 | > 0.25 |
| Calibration ECE | < 0.01 | 0.01-0.02 | > 0.02 |
| Approval vs target | within 2 pp | 2-5 pp | > 5 pp |
| Bad rate vs appetite | within 0.5 pp | 0.5-1.0 pp | > 1.0 pp |
| Top-feature PSI | < 0.10 | 0.10-0.25 | > 0.25 |

These are proposed triggers, not performance claims. They should be agreed with credit risk and model risk before the pilot starts.

---

## 9. Reproducibility

```powershell
$env:PYTHONPATH='src'
python -m riskbridge.data.load --config configs/base.yaml --force
python -m riskbridge.pipeline --config configs/base.yaml
python -m riskbridge.reporting --config configs/base.yaml
```

The pipeline writes all metrics, predictions, figures, the policy brief, and the model bundle. Tests cover config, data validation, WOE/scorecard, economics, metrics, briefing determinism, and a sampled end-to-end pipeline.

---

## 10. Citation

If you reference this model, cite the project via [CITATION.cff](../CITATION.cff). The underlying data is the U.S. SBA 7(a) FOIA extract, as of 2026-09-30.

---

*This model card is part of a portfolio case study. It is not a regulatory model documentation package.*
