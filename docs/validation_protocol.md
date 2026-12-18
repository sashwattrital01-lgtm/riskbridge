# Validation Protocol: RiskBridge

**Purpose:** Define how the credit-risk models, calibration, cutoff policies, and economic claims are evaluated, and what the evidence can and cannot support.

---

## 1. Design principles

1. **Temporal validation, not random split.** The model must survive a future vintage.
2. **No test peeking.** The test set is never used for fitting, calibration, model selection, or cutoff selection.
3. **Calibration is separate from ranking.** AUC and KS measure ranking; Brier, log loss, ECE, and calibration slope measure probability quality.
4. **Policy is a decision layer.** A model is evaluated at a cutoff, in dollars, and by segment—not only by AUC.
5. **Every dollar assumption is explicit.** Expected loss and profit are modeled; they are not audited savings.
6. **Report each objective separately.** The scorecard breaches the 5% charge-off limit on test. Gradient boosting stays below that limit but slightly exceeds the separate 4% expected loss budget.

---

## 2. Splits

| Split | Fiscal years | Rows | Use |
|---|---|---:|---|
| Train | 2010-2013 | 159,184 | Fit both models |
| Validation calibration | 2014 (50%) | 21,758 | Fit isotonic calibrators |
| Validation policy | 2014 (50%) | 21,759 | Select champion and cutoffs |
| Test | 2015-2016 | 103,271 | Final evaluation only |

The validation split is stratified 50/50 on the target with `random_state=42`. The split is assigned by fiscal year in `data/load.py`; no row is randomly moved across years.

### 2.1 Leakage controls

- Features are application-time only. `LoanStatus`, `GrossChargeOffAmount`, and `lgd_observed` are never model inputs.
- The target is derived only after the resolved-loan filter.
- WOE bins, IV selection, logistic coefficients, GBM trees, and isotonic calibrators are fit on training or calibration data only.
- The test set is loaded only after all model and policy choices are fixed.
- `loan_id` is synthetic and is not a feature.
- No borrower or lender identifiers enter the panel.

### 2.2 Why not a random split?

A random split would let the model see loans from the same vintage, lender, and economic conditions as the test rows. That overstates performance and hides calibration drift. The temporal split is stricter and closer to deployment.

---

## 3. Models

### 3.1 Scorecard

- Quantile bins for continuous features (10 bins by default), category groups for categorical features, minimum category count 100.
- WOE encoding with Laplace-style smoothing (0.5) to avoid infinite values in pure bins.
- IV filter: keep features with `0.02 <= IV <= 5.0`.
- L2 logistic regression with `C=1.0`, `max_iter=2000`.
- Reason codes: the largest positive log-odds contributions for an applicant.

### 3.2 Gradient boosting

- `HistGradientBoostingClassifier` with 350 max iterations, learning rate 0.06, 31 leaves, minimum 40 samples per leaf, L2 1.0.
- Early stopping on a 10% internal validation split, 20 rounds without improvement.
- One-hot encoding with `handle_unknown="ignore"` and `min_frequency=0.01`.
- Isotonic calibration on the validation calibration half.

### 3.3 Champion selection

The champion is the model with the higher **validation policy-half AUC**, with a tie-break toward the GBM if it is within 0.002 AUC of the scorecard. The test set is not consulted.

Validation AUC:

| Model | AUC |
|---|---:|
| Scorecard | 0.9072 |
| Gradient boosting | 0.9670 |

Champion: **Gradient boosting**.

---

## 4. Calibration

Isotonic regression is fit separately for each model on the validation calibration half:

```
calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
calibrator.fit(raw_validation_pd, validation_target)
calibrated_pd = clip(calibrator.predict(raw_pd), 0, 1)
```

Isotonic regression is flexible but can produce coarse steps. It is appropriate here because the policy applies a PD cutoff, not a rank. The calibration is not refit on test.

### 4.1 Calibration metrics

| Metric | Definition | Desired |
|---|---|---|
| Brier score | Mean squared error of PD | Lower |
| Log loss | Negative log likelihood | Lower |
| ECE | Weighted mean absolute difference between predicted and observed, decile bins | Lower |
| Calibration slope | Slope of observed ~ logit(PD) | Near 1 |
| Calibration intercept | Intercept of the same regression | Near 0 |
| Mean PD | Average predicted PD | Close to observed |

A model can have a high AUC and poor calibration. The cutoff is applied to PD, so calibration is a first-class requirement.

---

## 5. Policy evaluation

Four cutoffs are selected on the validation policy half:

| Policy | Selection rule | Intent |
|---|---|---|
| Approval target: 70% | 70th percentile of validation PD | Volume/access |
| Risk appetite: 5% bad rate | Highest cutoff with validation realized bad rate ≤5% | Strict risk |
| EL budget: 4% | Highest cutoff with validation EL rate ≤4% | Capital budget |
| Profit max | Cutoff maximizing total modeled profit | Pure economics |

Each cutoff is applied **unchanged** to FY2015–16. Isotonic calibration can give many loans exactly the same probability of default (PD). With the rule `PD <= cutoff`, a threshold must admit or exclude the whole tied group. The risk and loss sweeps compare the cumulative result at each distinct PD. The profit sweep compares total modeled profit at those same boundaries, including the option to approve no loans. A cutoff of `-1` represents no approvals, even for loans scored at zero.

The frontier also uses FY2014 percentiles. It samples 40 targets between 1% and 99% and removes duplicate cutoffs. The KS statistic uses complete ties. The cumulative gains chart interpolates proportionally within each tied group.

**Correction in v0.2.0.** Earlier sweeps evaluated some partial ties. Applying the returned thresholds to all equal scores made the 5% rule exceed its limit on validation itself. The corrected gradient boosting rule has a 4.04% validation charge-off rate and a 4.67% test rate. The scorecard moves from 4.94% to 5.76%. Both rules meet their validation limit.

### 5.1 Why 70% is primary

The 70th percentile gives both models the same volume objective without relying on dollar assumptions. For gradient boosting, including the whole boundary group produces 71.54% approval on validation. The same cutoff approves 73.43% of the later book. A change in approval share can reflect the score distribution alone. Check calibration separately against observed outcomes.

### 5.2 Policy metrics

For an approved subset:

```
approval_rate = n_approved / n
bad_rate = mean(target | approved)
avg_pd = mean(PD | approved)
el_total = sum(PD × LGD × gross_approval | approved)
el_rate = el_total / sum(gross_approval | approved)
profit_total = sum(expected_profit | approved)
profit_per_loan = mean(expected_profit | approved)
```

Approval is defined as `PD <= threshold`.

### 5.3 Manual review

The optional review band uses two percentiles from the FY2014 policy half. The default 70/75 example keeps the original automatic approval cutoff. The 75th percentile is an illustrative review ceiling. Neither threshold uses test outcomes or test quantiles.

| Route | Rule | Gradient boosting | Scorecard |
|---|---|---:|---:|
| Auto-approve | PD at or below the lower cutoff | 75,831 | 74,262 |
| Refer | PD above the lower cutoff and at or below the upper one | 5,588 | 6,527 |
| Decline | PD above the upper cutoff | 21,852 | 22,482 |

The 70/75 rule yields a 5.41% review share on the gradient boosting test book. It does not guarantee a 5% queue. Two percentiles can map to the same PD, in which case the queue is empty. The [review table](../reports/review_metrics.csv) contains the exact cutoffs and principal awaiting review.

Only automatic approvals enter the measured charge-off rate and modeled loan economics. A group with no automatic approvals has an undefined charge-off rate. Review expense equals the referral count times the entered cost per case, initially zero. The lab subtracts this expense from modeled loan profit. It assigns no loan revenue, loss or final decision to a pending referral.

Changing thresholds after viewing outcomes is exploratory. Any policy chosen through the lab needs evaluation on a fresh vintage. Historical outcomes are available only for previously funded loans, and the data has no actual review decisions, reviewer times or reviewer costs.

---

## 6. Economics

### 6.1 Expected loss

```
EL = PD × LGD × exposure
```

Base-case LGD is **70% gross**, matching the observed clipped mean charge-off severity. The SBA guarantee is a separate lender-view sensitivity:

```
EL_lender = PD × LGD × exposure × (1 - guarantee_ratio)
```

The base case does not net the guarantee out of PD or LGD. That would mix a program transfer with a credit-risk estimate.

### 6.2 Expected profit

```
years = term_months / 12
avg_balance = gross_approval × 0.55
interest = initial_rate / 100 × years × avg_balance
funding = 0.04 × years × avg_balance
servicing = 0.01 × years × avg_balance
fee = 0.01 × gross_approval
performing = interest - funding - servicing + fee - 500
profit = (1 - PD) × performing - EL
```

| Assumption | Value | Rationale |
|---|---:|---|
| Gross LGD | 70% | Observed clipped mean |
| Funding cost | 4% / year | Planning assumption |
| Servicing cost | 1% / year | Collections and administration |
| Origination fee | 1% of approval | Up-front revenue |
| Fixed cost | $500 / loan | Underwriting and onboarding |
| Average balance | 55% of approval | Amortizing loan |
| Term | Loan term | From the file |
| Rate | Initial rate | From the file |

These are planning assumptions, not audited unit economics. The profit number is a model; the approval/bad-rate frontier is the robust decision surface if finance disagrees.

---

## 7. Statistical uncertainty

- **Bootstrap AUC:** 100 resamples with replacement, 2.5th and 97.5th percentiles. Champion test interval: 0.9609-0.9643.
- **No multiple-comparison correction.** The four policies are pre-specified sensitivities, not a search over hundreds of cutoffs.
- **No confidence intervals for profit.** Profit is a deterministic function of the assumptions; a full probabilistic sensitivity analysis is future work.
- **No formal tests of segment differences.** The access audit is descriptive. A production review should test whether gaps exceed sampling noise and whether they persist across vintages.

---

## 8. Stability

Population Stability Index (PSI):

```
PSI = sum((actual_share - expected_share) × ln(actual_share / expected_share))
```

Thresholds: `< 0.10` stable, `0.10-0.25` monitor, `> 0.25` shift.

Train (FY2010-13) versus test (FY2015-16):

| Feature | PSI | Status |
|---|---:|---|
| `processing_method` | 0.709 | Shift |
| `guarantee_ratio` | 0.495 | Shift |
| `initial_rate` | 0.113 | Monitor |
| `model_score` | 0.015 | Stable |

The score distribution is stable, but two features shifted materially. Monitoring must cover both. A production system should also monitor approval rate, bad rate, and segment mix against the target.

---

## 9. Reproducibility

```powershell
$env:PYTHONPATH='src'
python -m riskbridge.data.load --config configs/base.yaml --force
python -m riskbridge.pipeline --config configs/base.yaml
python -m riskbridge.reporting --config configs/base.yaml
```

Artifacts:

| File | Contents |
|---|---|
| `reports/model_metrics.csv` | Validation/test metrics, raw and calibrated |
| `reports/policy_metrics.csv` | Four policies × two models |
| `reports/validation_scores.parquet` | Full-precision calibrated scores for the FY2014 policy half |
| `reports/review_metrics.csv` | Review thresholds, route counts and pending principal for both models |
| `reports/frontier.csv` | Approval/bad-rate/EL/profit frontier |
| `reports/segment_metrics.csv` | Segment approval and outcomes |
| `reports/fairness_summary.csv` | Min/max approval ratios |
| `reports/psi.csv` | Feature and score PSI |
| `reports/test_predictions.parquet` | Row-level test predictions |
| `reports/run_metadata.json` | Run configuration and summary |
| `reports/model.joblib` | Models, calibrators, thresholds and portable settings. Use `Config.from_dict(bundle["config"])` to reconstruct the configuration. |
| `reports/policy_brief.md` | Deterministic policy memo |
| `reports/executive_report.pdf` | Five-page executive report |

Tests cover the data contract, WOE/scorecard, economics, metrics, briefing determinism, and a sampled end-to-end pipeline on synthetic data. The synthetic test panel has the same schema and split contract as the real panel, so CI does not need the 255 MB raw file.

---

## 10. What this protocol does not establish

- **Causal impact.** The model predicts association, not the causal effect of approving or declining a loan.
- **Realized savings.** Profit is modeled, not audited.
- **China validity.** No Chinese data is used.
- **Fair-lending compliance.** No protected attributes are available.
- **Production readiness.** There is no live pilot, no reject inference, no integration, and no model-risk sign-off.

---

## 11. Approval checklist for a pilot

Before a shadow-mode pilot:

- [ ] Finance signs off on LGD, funding, servicing, fee, fixed-cost, and average-balance assumptions.
- [ ] Credit risk agrees the 70% target and the segment-level review process.
- [ ] Model risk reviews the temporal split, calibration, and drift monitoring.
- [ ] Legal/compliance reviews reason codes and adverse-action requirements.
- [ ] Data engineering confirms application-time availability of every feature.
- [ ] A monitoring dashboard is live for score PSI, feature PSI, ECE, approval, bad rate, and segment mix.
- [ ] A rollback plan exists if calibration or segment performance breaches the red thresholds.

---

*This protocol is part of a portfolio case study. It is designed to make the evidence auditable, not to certify a production model.*
