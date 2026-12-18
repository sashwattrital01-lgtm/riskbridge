# Changelog

All notable changes to RiskBridge are documented here.

## [0.2.0] - 2026-12-18

- Added a Policy lab with an editable referral band, review costs, six group breakdowns, filtered case exports and downloadable scenario briefs. Historical outcomes are hidden until requested.
- The illustrative gradient boosting rule routes 75,831 loans to automatic approval, 5,588 to manual review and 21,852 to decline. The book contains only previously funded, resolved loans. No reviewer decisions are assumed.
- The simulator and frontier now take their cutoffs from the FY2014 policy half. The risk, loss and profit sweeps evaluate complete groups of equal PDs.
- Corrected the v0.1.0 interpretation of the 5% rule. The old thresholds exceeded the cap on validation. The corrected test charge-off rates are 4.67% for gradient boosting and 5.76% for the scorecard. The 70% benchmark is unchanged.
- The gradient boosting profit-max rule now selects 85.4% of the test book for $934.53M in modeled profit. Under the separate 4% loss budget it reaches 4.006% on test.
- Corrected KS and cumulative gains for tied scores, expanded the calibration charts and fixed open-ended scorecard labels. Saved model settings now use a portable dictionary without local paths.

The notes below describe the historical v0.1.0 results. Use the [current policy brief](reports/policy_brief.md) for revised figures.

## [0.1.0] - 2026-12-02

### Added

- Public SBA 7(a) data build: 305,972 resolved loans, FY2010-2016.
- Temporal split: train FY2010-2013, validation FY2014 (50/50 calibration/policy), test FY2015-2016.
- WOE logistic scorecard with IV selection and per-applicant reason codes.
- Histogram gradient boosting with one-hot categorical encoding and isotonic calibration.
- Four policy objectives: 70% approval (primary), 5% bad rate, 4% EL budget, and profit max.
- Expected loss and expected profit under explicit assumptions (70% gross LGD, 4% funding, 1% servicing, 1% fee, $500 fixed cost, 55% average balance).
- Approval/bad-rate/EL/profit frontier and segment audit by term, business age, sector, region, and amount band.
- PSI monitoring for 14 features plus the champion score.
- Deterministic policy brief generated from saved artifacts.
- Executive PDF with discrimination, calibration, policy frontier, segment gaps, drift, and cumulative gains.
- Streamlit cockpit: Executive, Decision simulator, Model quality, Fairness & policy, Method & data.
- Tests for config, data validation, WOE/scorecard, economics, metrics, briefing determinism, and an end-to-end sampled pipeline.
- Packaging: `pyproject.toml`, requirements, Dockerfile, CI, Makefile, `run.ps1`, MIT license, CITATION.
- Documentation: case study, model card, data card, validation protocol, business case, two ADRs.

### Results

Out-of-time test (calibrated):

| Model | AUC | Gini | KS | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Scorecard | 0.9168 | 0.8337 | 0.7282 | 0.0497 | 0.0118 |
| Gradient boosting | 0.9624 | 0.9248 | 0.8268 | 0.0346 | 0.0057 |

Primary policy (70% approval target):

| Model | Approval | Bad rate | EL rate | Profit / loan | Total profit |
|---|---:|---:|---:|---:|---:|
| Scorecard | 71.9% | 0.86% | 81 bps | $10,737.76 | $797.41M |
| Gradient boosting | 73.4% | 0.33% | 18 bps | $10,268.96 | $778.71M |

### Known limitations

- U.S. SBA benchmark, not Chinese SME data; coefficients and cutoff do not transfer.
- Resolved-loan selection excludes active `EXEMPT` loans.
- No reject inference; only approved loans are observed.
- No protected attributes; the fairness section is an access audit, not a disparate-impact test.
- Profit is modeled, not audited.

### Notes

- The 5% bad-rate policy realizes 6.0-6.3% on test because the cutoff is set on FY2014.
- The 4% EL budget is non-binding; the full book's EL rate is 3.3-4.0%.
- At profit max, the champion's total profit is $932.42M versus $898.03M for the scorecard, while the scorecard earns more per loan.
