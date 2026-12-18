# RiskBridge Documentation

This folder contains the evidence pack for RiskBridge. The README is the tour; these documents are the audit trail.

## Reading order

| # | Document | What it answers |
|---|---|---|
| 1 | [Case study](case_study.md) | Why this problem, how the system works, what the evidence says |
| 2 | [Model card](model_card.md) | What the model is for, how it was trained, where it fails |
| 3 | [Data card](data_card.md) | Where the data came from, what was removed, what biases remain |
| 4 | [Validation protocol](validation_protocol.md) | Splits, calibration, policy selection, metrics, economics |
| 5 | [Business case](business_case.md) | Who pays, what changes, how a pilot would run |
| 6 | [ADR-0001](adr/0001-public-sba-benchmark.md) | Why the SBA benchmark, why temporal validation |
| 7 | [ADR-0002](adr/0002-primary-policy.md) | Why 70% approval is primary and the other policies are sensitivities |

## Generated artifacts

| Artifact | Contents |
|---|---|
| [Policy brief](../reports/policy_brief.md) | Deterministic credit-policy memo |
| [Executive report](../reports/executive_report.pdf) | Five-page PDF with figures and caveats |
| [Model metrics](../reports/model_metrics.csv) | Validation/test metrics, raw and calibrated |
| [Policy metrics](../reports/policy_metrics.csv) | Four policies × two models |
| [Manual review](../reports/review_metrics.csv) | Automatic approvals, referrals, declines and pending principal |
| [Review by term](../reports/figures/review_mix.png) | Share of each term band routed to review |
| [Validation scores](../reports/validation_scores.parquet) | Calibrated FY2014 policy scores used for interactive cutoffs |
| [Frontier](../reports/frontier.csv) | Approval/bad-rate/EL/profit frontier |
| [Segment metrics](../reports/segment_metrics.csv) | Segment approval and outcomes |
| [Fairness summary](../reports/fairness_summary.csv) | Min/max approval ratios |
| [PSI](../reports/psi.csv) | Feature and score stability |
| [Run metadata](../reports/run_metadata.json) | Configuration and summary |

## Evidence map

| Claim | Where the evidence lives |
|---|---|
| Ranking quality | `reports/model_metrics.csv`; [model card](model_card.md) |
| Calibration | `reports/model_metrics.csv`; [validation protocol](validation_protocol.md) |
| 70% policy outcomes | `reports/policy_metrics.csv`; [policy brief](../reports/policy_brief.md) |
| Profit reversal | `reports/policy_metrics.csv`; [case study](case_study.md) |
| Access gap | `reports/segment_metrics.csv`; `reports/fairness_summary.csv` |
| Drift | `reports/psi.csv`; [model card](model_card.md) |
| Data provenance | [data card](data_card.md); `data/README.md` |

## What this documentation does not claim

- No realized savings; profit is modeled.
- No China pilot; the benchmark is U.S. SBA data.
- No protected-class fairness certification; the file has no race, sex, or age.
- No production readiness; there is no live pilot, reject inference, or model-risk sign-off.

## Reproduce

```powershell
$env:PYTHONPATH='src'
python -m riskbridge.data.load --config configs/base.yaml --force
python -m riskbridge.pipeline --config configs/base.yaml
python -m riskbridge.reporting --config configs/base.yaml
```

Every number in these documents is generated from the pipeline artifacts or explicitly labeled as an assumption.
