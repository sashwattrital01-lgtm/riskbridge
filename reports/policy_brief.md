# RiskBridge - Credit Policy Brief

**Run:** 2026-12-18T13:14:00+00:00 · **Portfolio:** 305,972 resolved SBA 7(a) loans · **Out-of-time test:** FY2015-2016 (103,271 loans)
**Champion:** Gradient boosting · **Primary policy:** Approval target: 70% · **Target definition:** CHGOFF vs PIF

> Decision support only. Metrics are measured out of time on resolved loans. Dollar outcomes are modeled under the assumptions in `docs/validation_protocol.md`; they are not audited savings.

## 1 - The decision

At a **70% approval target**, the champion approves **73.4%** of the out-of-time test book. The realized bad rate is **0.33%**, expected loss is **18 bps** of approved dollars, and modeled lifetime profit is **$10.3K per approved loan** (**$778.71M** across the test book).

The FY2014 policy sample approves 71.54% at the champion's 70th percentile because equal scores move together. The same PD cutoff can approve a different share as the score distribution changes.

Relative to the challenger, the champion changes approval by **+1.52 pp**, the charge-off rate by **-0.53 pp** and the expected loss rate by **-63 bps**. Modeled profit changes by **-$469 per approved loan** and **-$18.70M** in total.

**Approved dollars.** The champion selects $23.78B versus $27.30B for the challenger. Loan sizes vary, so a gain in approval count need not increase originated dollars.

## 2 - Model evidence (out-of-time test)

| Model | AUC | Gini | KS | Brier | ECE | Mean PD | Observed default |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scorecard (WOE logistic) | 0.917 | 0.834 | 0.728 | 0.0497 | 0.0118 | 6.5% | 7.6% |
| **Gradient boosting** | 0.962 | 0.925 | 0.826 | 0.0346 | 0.0057 | 7.1% | 7.6% |

Bootstrap 95% AUC interval for the champion: **0.961 to 0.964** (100 resamples). AUC is a ranking metric; the policy section uses calibrated PD and dollars.

## 3 - Policy comparison on test

| Policy | Model | Approval | Bad rate | EL rate | Profit / loan | Profit total |
|---|---|---:|---:|---:|---:|---:|
| Approval target: 70% | **Gradient boosting** | 73.4% | 0.33% | 18 bps | $10.3K | $778.71M |
| Approval target: 70% | Scorecard (WOE logistic) | 71.9% | 0.86% | 81 bps | $10.7K | $797.41M |
| Risk appetite: 5% bad rate | **Gradient boosting** | 95.9% | 4.67% | 271 bps | $3.4K | $331.83M |
| Risk appetite: 5% bad rate | Scorecard (WOE logistic) | 96.4% | 5.76% | 262 bps | $3.8K | $382.31M |
| EL budget: 4% | **Gradient boosting** | 100.0% | 7.63% | 401 bps | -$1.2K | -$118.79M |
| EL budget: 4% | Scorecard (WOE logistic) | 100.0% | 7.63% | 329 bps | $1.4K | $149.48M |
| Profit max | **Gradient boosting** | 85.4% | 0.81% | 53 bps | $10.6K | $934.53M |
| Profit max | Scorecard (WOE logistic) | 78.5% | 1.10% | 90 bps | $11.1K | $898.03M |

The **70% approval target is the primary policy**. The 5% bad-rate rule evaluates complete groups of tied scores on validation. The following rates show whether each frozen cutoff held up out of time.

- **Gradient boosting** — 4.04% on validation, 4.67% on test.
- **Scorecard (WOE logistic)** — 4.94% on validation, 5.76% on test.

Under the **4% EL budget**, the champion's expected loss rate moves from 3.903% on validation to 4.006% on test. At **profit max**, the champion's total profit is $934.53M versus $898.03M for the scorecard, while the scorecard still earns more per loan ($11.1K versus $10.6K). Model ranking depends on whether the objective is volume, profit per loan, or total profit.

### Manual review scenario

With FY2014 percentiles 70 and 75, the champion automatically approves **75,831** loans through 0.9852% PD, refers **5,588** more through 2.2500% PD and declines **21,852**. The review queue represents $2.22B of historical principal. The replay assumes no reviewer outcomes. Only automatic approvals contribute to modeled loan profit and loss.

## 4 - Access audit at the operating point

The SBA file has no applicant race, sex, or age. This is therefore an **access and outcome audit across business segments**, not a protected-class disparate-impact test.

| Segment | Lowest-approval group | Highest-approval group | Approval ratio |
|---|---|---|---:|
| Amount band | Q4 largest | Q1 smallest | 0.92 |
| Business age | Startup | 5+ years | 0.92 |
| Region | Territories | West | 0.80 |
| Sector | Agriculture | Finance and insurance | 0.63 |
| Term band | <=3 years | 5-7 years | 0.05 |

Business-age approval rates at the champion threshold:

| Group | Applications | Approval | Bad rate | Observed / expected |
|---|---:|---:|---:|---:|
| Startup | 30,290 | 69.9% | 0.3% | 1.72 |
| 2-3 years | 6,932 | 71.2% | 0.3% | 2.10 |
| Unknown | 7,428 | 71.4% | 0.3% | 1.97 |
| 3-4 years | 5,400 | 74.1% | 0.4% | 2.64 |
| 4-5 years | 5,101 | 74.7% | 0.2% | 0.94 |
| 5+ years | 48,109 | 76.1% | 0.3% | 1.77 |

The largest access gap is by **term**, not business age: loans of **<=3 years** are approved at **4.3%**, versus **87.9%** for **5-7 years** loans (21x). The cutoff is effectively exiting short-duration lending. A lender would need to assess product terms and segment-level targets before treating a wider review band as evidence of better access.

## 5 - Stability

- **processing_method**: PSI 0.709 (shift). Investigate before relying on the score in a live portfolio.
- **guarantee_ratio**: PSI 0.495 (shift). Investigate before relying on the score in a live portfolio.
- **initial_rate**: PSI 0.113 (monitor). Investigate before relying on the score in a live portfolio.
- The champion score PSI is **0.015** (validation policy half vs test). Score stability is not the same as feature stability: `processing_method` and `guarantee_ratio` shifted materially even though the score distribution did not.

## 6 - Risks and caveats

- **US SBA, not Chinese SME data.** The pipeline demonstrates method and decision logic. China transfer requires tax invoices, marketplace GMV, payment flows, and a lawful protected-attribute audit.
- **Resolved-loan selection.** Only PIF and CHGOFF loans enter the panel. Active EXEMPT loans are excluded, which can bias the default rate, especially for later vintages.
- **Term is a product variable.** Short-term SBA Express loans default far more often than long-term real-estate loans. Term is known at approval, but it proxies for loan purpose and lender process, which the file does not contain.
- **No reject inference.** Only approved loans are observed. A production model must account for the lender's prior selection.
- **LGD is a constant.** The modeled LGD is 70% gross; realized workout recoveries and the SBA guarantee are reported separately, not netted into PD.
- **Profit is a model.** Funding, servicing, fee, and average-balance assumptions are explicit but not audited. Use the approval/bad-rate frontier if finance disagrees.

## 7 - Reproduce

```powershell
$env:PYTHONPATH='src'
python -m riskbridge.data.load --config configs/base.yaml --force
python -m riskbridge.pipeline --config configs/base.yaml
python -m riskbridge.reporting --config configs/base.yaml
```

Generated deterministically from `reports/*.csv` and `reports/run_metadata.json`. No number in this brief is written by hand.
