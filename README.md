<div align="center">

# RiskBridge

### SME credit policy and manual review

**A reproducible decision system built on 305,972 resolved SBA 7(a) loans.**

[![CI](https://github.com/sashwattrital01-lgtm/riskbridge/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sashwattrital01-lgtm/riskbridge/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.2.0-0F766E.svg)](CHANGELOG.md)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-0F766E.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/model-scorecard%20%2B%20GBM-0F766E.svg)](docs/model_card.md)
[![Streamlit](https://img.shields.io/badge/app-Streamlit-0F766E.svg)](src/riskbridge/app.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-0F766E.svg)](LICENSE)

[Case study](docs/case_study.md) · [Executive report](reports/executive_report.pdf) · [Policy brief](reports/policy_brief.md) · [Business case](docs/business_case.md) · [Model card](docs/model_card.md)

</div>

**How many loans would need a second look?** On 103,271 previously funded U.S. SBA loans, the gradient boosting model routes **5,588 to manual review** when the approval and review cutoffs use the 70th and 75th percentiles of FY2014 risk scores. The replay keeps **75,831 automatic approvals** and places **21,852 loans** above the review ceiling.

![Simulated automatic approvals, referrals and declines by loan term](reports/figures/review_mix.png)

For loans of three years or less, 4.3% pass automatically and 5.1% reach review. Even if reviewers approved every referral, most short-term loans would still fall outside this rule. The data contains no reviewer decisions or originally rejected applications.

[Try the policy lab](#quickstart) · [Check the two models' routing totals](reports/review_metrics.csv) · [Read how the cutoffs work](docs/validation_protocol.md#53-manual-review)

## At a glance

| Dimension | RiskBridge | Context |
|---|---:|---|
| Resolved loans modelled | **305,972** | SBA 7(a), FY2010-2016 |
| Out-of-time test book | **103,271** | FY2015-2016, never used for fitting |
| Champion AUC | **0.962** | GBM, calibrated on FY2014 |
| KS / Gini | **0.826 / 0.925** | Ranking separation |
| Calibration error (ECE) | **0.57%** | Decile calibration, test |
| Approval at 70% target | **73.4%** | Validation cutoff applied unchanged |
| Realized bad rate | **0.33%** | At that operating point |
| Expected loss | **18 bps** | Of approved dollars, 70% gross LGD |
| Modeled profit | **$10.3K / loan** | $778.7M across the test book |
| Access ratio, short vs long term | **0.05** | 4.3% vs 87.9% approval |

**Scope:** 305,972 resolved loans · 14 application-time features · 2 models · 4 policy objectives · 5 segment audits. The dollar figures are **modeled**, not audited savings.

The [policy lab](src/riskbridge/policy_lab.py) lets you change both thresholds, compare the resulting workload and modeled costs, and inspect an individual case before revealing its outcome.

---

## The problem

A small-business lender has to answer four questions at once:

- **Who is likely to default?** A ranking, not just a label.
- **What does that risk cost?** Probability × loss given default × exposure.
- **Where is the cutoff?** The score is useless without an operating point.
- **Who gets excluded?** A cutoff has distributional consequences that AUC does not show.

Most portfolio projects answer the first question and stop. RiskBridge answers all four, then reports the result that argues against its own champion: the higher-AUC model is **not** the higher-profit model at every objective.

## The data

The benchmark is the U.S. Small Business Administration's **7(a) FOIA extract**, as of 2026-09-30.

- **305,972** resolved loans (`PIF` or `CHGOFF`) approved FY2010-2016.
- **103,271** out-of-time test loans approved FY2015-2016; 7.63% charged off.
- Application-time features only: amount, term, initial rate, SBA guarantee ratio, jobs supported, fixed/collateral/revolver/franchise flags, business age/type, processing method, NAICS sector, and Census region.
- Borrower names, addresses, ZIPs, bank identifiers, and location IDs are removed before modelling.

The data is a **U.S. program benchmark**, not Chinese SME data. The method transfers; the coefficients and the 70% cutoff do not. A China pilot needs tax invoices, marketplace GMV, payment flows, logistics activity, and a lawful protected-attribute review. See the [data card](docs/data_card.md) and [ADR-0001](docs/adr/0001-public-sba-benchmark.md).

## The method

Two models, one decision layer:

1. **WOE logistic scorecard.** Quantile/category weight-of-evidence bins, IV filtering, logistic regression, and per-applicant reason codes. This is the interpretable benchmark.
2. **Histogram gradient boosting.** One-hot categorical encoding, early stopping, and isotonic calibration on half of the FY2014 validation cohort. This is the champion on validation AUC.
3. **Policy layer.** Four objectives are evaluated: 70% approval, 5% realized bad rate, 4% expected-loss budget, and profit maximization. The primary policy is **70% approval**.
4. **Access audit.** Approval, bad rate, average PD, and observed/expected default are reported for term, business age, sector, region, and amount band.

The test set is never used for fitting, calibration, model selection, or cutoff selection. See the [validation protocol](docs/validation_protocol.md).

### Model evidence

Out-of-time test, calibrated scores:

| Model | AUC | Gini | KS | Brier | ECE | Mean PD | Observed default |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scorecard (WOE logistic) | 0.917 | 0.834 | 0.728 | 0.0497 | 1.18% | 6.5% | 7.6% |
| **Gradient boosting** | **0.962** | **0.925** | **0.826** | **0.0346** | **0.57%** | 7.1% | 7.6% |

The champion's bootstrap 95% AUC interval is **0.961 to 0.964** (100 resamples). The observed test default rate is 7.63%. The scorecard is not a straw man: it is a real challenger with a better profit per loan at the primary cutoff.

![Discrimination and calibration](reports/figures/discrimination.png)

*Ranking and calibration on the out-of-time test. A high AUC with poor calibration would be useless for a PD cutoff.*

## The decision is not the AUC

At the **70% approval target**, cutoffs are set on FY2014 validation and applied unchanged to FY2015-16 test.

| Policy | Model | Approval | Bad rate | EL rate | Profit / loan | Profit total |
|---|---|---:|---:|---:|---:|---:|
| **Approval target: 70%** | **Gradient boosting** | **73.4%** | **0.33%** | **18 bps** | **$10.3K** | **$778.71M** |
| Approval target: 70% | Scorecard | 71.9% | 0.86% | 81 bps | $10.7K | $797.41M |
| Risk appetite: 5% bad rate | Gradient boosting | 95.9% | 4.67% | 271 bps | $3.4K | $331.83M |
| Risk appetite: 5% bad rate | Scorecard | 96.4% | 5.76% | 262 bps | $3.8K | $382.31M |
| EL budget: 4% | Gradient boosting | 100.0% | 7.63% | 401 bps | -$1.2K | -$118.79M |
| EL budget: 4% | Scorecard | 100.0% | 7.63% | 329 bps | $1.4K | $149.48M |
| Profit max | Gradient boosting | 85.4% | 0.81% | 53 bps | $10.6K | $934.53M |
| Profit max | Scorecard | 78.5% | 1.10% | 90 bps | $11.1K | $898.03M |

- At the **70% target**, gradient boosting approves 1,569 more loans, with a 0.53 percentage point lower charge-off rate and 63 basis points less expected loss. It selects $23.78B of principal versus $27.30B for the scorecard and earns $469 less per loan in the model.
- At the **profit-maximizing cutoff**, modeled total profit favors gradient boosting at $934.53M versus $898.03M. The scorecard still earns more per approved loan.
- With a **5% charge-off limit**, gradient boosting moves from 4.04% on validation to 4.67% on test. The scorecard moves from 4.94% to 5.76%, exceeding the limit.
- Under the **4% expected loss budget**, both models select the full validation book. On test, gradient boosting reaches 4.006% expected loss and the scorecard reaches 3.293%.

Version 0.2.0 corrects a cutoff error. Earlier sweeps could stop halfway through a group of equal probabilities, even though applying the resulting cutoff selected the entire group. See the [validation protocol](docs/validation_protocol.md#5-policy-evaluation) and [policy table](reports/policy_metrics.csv).

![Policy frontier](reports/figures/policy_frontier.png)

*Risk grows at the margin; profit is not monotone in volume. The star is the primary 70% policy.*

## The access audit

The SBA file has **no applicant race, sex, or age**. This is an **access and outcome audit across business segments**, not a protected-class disparate-impact test.

| Segment | Lowest-approval group | Highest-approval group | Ratio |
|---|---|---|---:|
| Amount | Q4 largest | Q1 smallest | 0.92 |
| Business age | Startup | 5+ years | 0.92 |
| Region | Territories | West | 0.80 |
| Sector | Agriculture | Finance and insurance | 0.63 |
| **Term** | **<=3 years** | **5-7 years** | **0.05** |

The dominant gap is **term**, not business age:

| Term band | Applications | Approval | Bad rate | EL rate |
|---|---:|---:|---:|---:|
| <=3 years | 6,603 | 4.3% | 0.35% | 44 bps |
| 3-5 years | 14,913 | 56.9% | 0.31% | 29 bps |
| 5-7 years | 41,160 | 87.9% | 0.22% | 12 bps |
| 7-10 years | 23,175 | 81.5% | 0.39% | 10 bps |
| 10+ years | 17,420 | 68.8% | 0.58% | 24 bps |

The 70% target leaves most short-term loans outside the automatic approval group. In the illustrative 70/75 scenario, 282 of the 6,603 shortest-term loans pass automatically and another 334 go to review. A lender would need actual review outcomes to assess any change in access.

![Segment gaps](reports/figures/segment_gaps.png)

## Stability

Feature drift is material even though the score distribution is stable:

| Feature | PSI (train vs test) | Status |
|---|---:|---|
| `processing_method` | 0.709 | Shift |
| `guarantee_ratio` | 0.495 | Shift |
| `initial_rate` | 0.113 | Monitor |
| `model_score` | 0.015 | Stable |

Score stability is not feature stability. A production system should monitor both and re-anchor the cutoff each vintage.

## What is measured vs modeled

| Layer | Status | Evidence |
|---|---|---|
| Default ranking | **Measured** | Out-of-time AUC, KS, Gini on 103,271 loans |
| Probability calibration | **Measured** | Brier, log loss, ECE, calibration slope |
| Cutoff policy | **Measured** | Approval and bad rate on held-out vintages |
| Expected loss | **Modeled** | PD × 70% gross LGD × exposure |
| Profit | **Modeled** | 4% funding, 1% servicing, 1% fee, $500 fixed cost, 55% average balance |
| Access audit | **Measured** | Segment approval and outcome rates at the cutoff |
| China impact | **Not claimed** | Requires a local pilot and local data |

## Limitations

- **U.S. SBA, not Chinese SME data.** The method transfers; the coefficients do not. A China pilot needs tax invoices, marketplace GMV, payment flows, logistics activity, and a lawful protected-attribute audit.
- **Resolved-loan selection.** Only `PIF` and `CHGOFF` loans enter the panel. Active `EXEMPT` loans are excluded, which can bias the default rate, especially for later vintages.
- **No reject inference.** Only approved loans are observed; the model inherits the lenders' prior selection.
- **Term is a product variable.** Short-term SBA Express loans default far more often. Term is known at approval, but it proxies for loan purpose and lender process, which the file does not contain.
- **LGD is a constant.** The modeled LGD is 70% gross. Realized workout recoveries and the SBA guarantee are reported separately, not silently netted into PD.
- **Profit is a model.** The assumptions are explicit, but they are not audited unit economics. Use the approval/bad-rate frontier if finance disagrees.
- **No protected attributes.** The fairness section cannot support a disparate-impact claim about race, sex, age, or other protected classes.

## Repository map

```
riskbridge/
├── configs/base.yaml                 # splits, model, LGD, policy settings
├── data/
│   ├── README.md                     # source, checksum, field contract
│   └── processed/loans.parquet       # 305,972-row modelling panel
├── docs/
│   ├── case_study.md                 # narrative case study
│   ├── data_card.md                  # provenance, selection, bias
│   ├── model_card.md                 # intended use, metrics, limits
│   ├── validation_protocol.md        # split, calibration, policy, metrics
│   ├── business_case.md              # user, value levers, pilot
│   └── adr/0001-public-sba-benchmark.md
├── reports/                          # generated artifacts, figures, PDF, brief
├── src/riskbridge/
│   ├── data/                         # load, clean, validate
│   ├── features/woe.py               # WOE binning and IV
│   ├── models/                       # scorecard, metrics
│   ├── decision/                      # economics, cutoffs, referral rules and exports
│   ├── policy_lab.py                  # scenario controls, segment mix and case review
│   ├── explain/briefing.py           # deterministic policy brief
│   ├── pipeline.py                   # end-to-end training and evaluation
│   ├── reporting.py                  # charts + executive PDF
│   └── app.py                        # Streamlit cockpit
└── tests/                            # contract, model, policy, pipeline smoke
```

## Quickstart

### 1. Install

```powershell
git clone https://github.com/sashwattrital01-lgtm/riskbridge.git
cd riskbridge
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,report]"
$env:PYTHONPATH='src'
```

On macOS/Linux, use `source .venv/bin/activate` and `export PYTHONPATH=src`.

### 2. Explore the saved results

```powershell
python -m streamlit run src/riskbridge/app.py
```

Open **Policy lab**. The app uses the committed predictions, model and loan panel. No CSV download or training is required.

1. Start with the 70/75 example. Move the right handle to 70 to close the review band. The automatic approval count stays fixed.
2. Set the cost per review under **Loss, funding and review costs**. The baseline assumes zero because the SBA file has no review costs.
3. Compare term bands or fiscal years in **Segment access**. In **Case review**, filter by route, term or synthetic loan ID. Select a row to see the scorecard factors and optionally reveal the historical outcome.
4. Download a filtered case CSV without outcome labels or a Markdown brief for the full scenario. **Reset** restores the default model, targets and costs.

### 3. Rebuild and verify

```powershell
python -m riskbridge.pipeline --config configs/base.yaml
python -m riskbridge.reporting --config configs/base.yaml
python -m pytest -q
python -m ruff check src tests
```

The pipeline reads the included [processed loan panel](data/processed/loans.parquet). To recreate that panel from the original SBA extract, follow the [data instructions](data/README.md) and run `python -m riskbridge.data.load --config configs/base.yaml --force` before the pipeline.

PowerShell shortcuts include `.\run.ps1 app`, `.\run.ps1 all`, `.\run.ps1 test` and `.\run.ps1 lint`.

## Documentation

| Document | What it answers |
|---|---|
| [Case study](docs/case_study.md) | Why this problem, how the system works, what the evidence says |
| [Model card](docs/model_card.md) | What the model is for, how it was trained, where it fails |
| [Data card](docs/data_card.md) | Where the data came from, what was removed, what biases remain |
| [Validation protocol](docs/validation_protocol.md) | Splits, calibration, policy selection, metrics, economics |
| [Business case](docs/business_case.md) | Who pays, what changes, how a pilot would run |
| [ADR-0001](docs/adr/0001-public-sba-benchmark.md) | Why SBA, why temporal splits, why 70% approval |
| [Policy brief](reports/policy_brief.md) | The decision memo, generated deterministically |
| [Executive report](reports/executive_report.pdf) | Five-page PDF with figures and caveats |

## Status

**v0.2.0 · Local portfolio build.** The replay uses resolved, previously approved loans. A live pilot, reject inference and measured reviewer performance remain open. No realized savings are claimed.

Next for a real deployment: a shadow-mode pilot, champion-challenger at the same target, monthly cutoff re-anchoring, reject inference, and a lawful protected-attribute review for the target market. See the [business case](docs/business_case.md).

## Data and citation

Data: U.S. Small Business Administration, [7(a) and 504 FOIA data](https://data.sba.gov/dataset/7a-504-foia), as of 2026-09-30.

If you reference this project, cite it via [CITATION.cff](CITATION.cff). Code is released under the [MIT License](LICENSE).

---

<div align="center">

**A credit model is not a decision. The cutoff, the loss, and the excluded segment are the decision.**

</div>
