# Case Study: RiskBridge

**A calibrated SME credit-risk and decision system on 305,972 public SBA 7(a) loans.**

---

## Executive summary

How many small-business loans would qualify automatically, how many would need human review, and what would the policy cost? Probability of default (PD) estimates how often a charge-off occurs. Expected loss also depends on how much principal is exposed and the fraction lost after default.

RiskBridge addresses both. It builds two models on a public loan-level benchmark—a WOE logistic scorecard and a histogram gradient-boosted model—calibrates both on a held-out validation cohort, and evaluates four cutoffs on a later, out-of-time test book. It then reports expected loss, modeled profit, reason codes, and an access audit by business segment.

On 103,271 FY2015–16 loans, gradient boosting reaches **AUC 0.962**, **KS 0.826** and **ECE 0.57%**. At a **70% approval target**, it selects **73.4%** of the test book with a **0.33% charge-off rate**, **18 bps expected loss** and **$10,268.96 modeled profit per approved loan** ($778.71M total). The simpler scorecard selects **71.9%** at a **0.86% charge-off rate** and earns **$10,737.76 per loan** ($797.41M total). At each model's profit-maximizing cutoff, gradient boosting leads with **$934.53M** versus **$898.03M** for the scorecard.

That reversal is the point. The higher-AUC model is not automatically the higher-profit model, and neither is automatically the more inclusive one. RiskBridge reports the frontier, the access gap, and the assumptions instead of collapsing them into a single leaderboard.

The system is a **portfolio demonstration**, not a production credit engine. It uses U.S. SBA data, has no borrower financials, no reject inference, and no protected-class attributes. The method transfers to Chinese SME lending; the coefficients and the 70% cutoff do not.

---

## 1. The problem

A lender considering an SME loan needs four answers:

1. **How risky is this borrower?** A calibrated probability, not just a rank.
2. **What does the risk cost?** Expected loss and expected profit under explicit assumptions.
3. **Where should the cutoff be?** An operating point tied to a risk appetite.
4. **Who does the cutoff exclude?** Segment-level approval and outcome rates.

A model that only answers (1) can win a data-science contest and lose money in a credit committee. A model that answers (1)-(3) but not (4) can optimize profit while silently exiting a customer segment. RiskBridge treats all four as part of the deliverable.

The public benchmark is the U.S. Small Business Administration's 7(a) program. It is attractive because it has real loan-level outcomes, a long vintage history, and a documented program context. It is limited because it is a U.S. program file, not a Chinese lender's application book. That limitation is stated up front and carried through the documentation.

---

## 2. Data

### Source and panel

| Item | Value |
|---|---|
| Source | U.S. SBA, 7(a) and 504 FOIA data |
| File | `FOIA_7a_FY2010_FY2019_asof_260930.csv` |
| Raw size | 255.3 MB |
| Panel | 305,972 resolved loans |
| Target | `CHGOFF` vs `PIF` |
| Train | FY2010-2013, 159,184 loans, 7.29% default |
| Validation | FY2014, 43,517 loans, 6.74% default |
| Test | FY2015-2016, 103,271 loans, 7.63% default |

Only loans with a resolved outcome (`PIF` or `CHGOFF`) enter the panel. Active `EXEMPT` loans are excluded. Borrower names, addresses, ZIPs, bank identifiers, and location IDs are removed before modelling; the panel keeps a Census region, not the borrower's state.

### Features

The model uses 14 application-time features:

- **Continuous:** log loan amount, term in months, initial interest rate, SBA guarantee ratio, jobs supported per $100k.
- **Binary:** fixed rate, collateral, revolver, franchise.
- **Categorical:** business age, business type, processing method, NAICS sector, Census region.

The feature set is deliberately narrow. It contains no revenue, cash flow, bureau score, or balance sheet, because the public file does not have them. That makes the benchmark a test of method and decision logic, not a substitute for a lender's own application data.

### Selection bias

Three biases matter:

- **Resolved-loan selection.** Later vintages are less resolved, so the observed default rate can be biased. The test years are the most affected.
- **Approval selection.** Only approved loans are observed. The model inherits the lenders' prior underwriting; there is no reject inference.
- **Charge-off definition.** `CHGOFF` is a terminal workout outcome, not 90+ days past due. It is a real credit event, but a different one from a delinquency-based PD definition.

These are documented in the [data card](data_card.md), not hidden in a footnote.

---

## 3. Method

### 3.1 Temporal split and calibration

The split is temporal, not random:

- **Train:** FY2010-2013.
- **Validation:** FY2014, split 50/50 into a calibration half and a policy half.
- **Test:** FY2015-2016.

The calibration half fits isotonic calibrators for both models. The policy half selects cutoffs and the champion. The test set is never used for fitting, calibration, model selection, or cutoff selection. This is stricter than a random split and closer to how a model is deployed: it must survive a future vintage.

Isotonic calibration is fit on the validation calibration half, not on test. That means the test PDs are genuinely out of sample, but it also means the calibration can drift when the next vintage defaults more often.

### 3.2 Models

**Scorecard (WOE logistic).** Each feature is binned—quantile bins for continuous features, category groups for categorical features—and encoded as weight of evidence. Features with IV below 0.02 or above 5.0 are dropped. A logistic regression maps the WOE vector to PD. The model is interpretable at the feature-bin level and supports per-applicant reason codes from the log-odds contributions.

**Gradient boosting.** A scikit-learn `HistGradientBoostingClassifier` with one-hot categorical encoding, early stopping, and 350 maximum iterations. It is calibrated with isotonic regression on the same calibration half. It is the champion on validation AUC (0.967 versus 0.907), but the scorecard remains a real challenger on profit per loan.

### 3.3 Policy layer

Four objectives are evaluated:

| Policy | Cutoff rule | What it represents |
|---|---|---|
| Approval target: 70% | 70th percentile of validation PD | Volume/access mandate |
| Risk appetite: 5% bad rate | Highest cutoff with validation realized bad rate ≤5% | Strict risk control |
| EL budget: 4% | Highest cutoff with validation EL rate ≤4% | Capital/risk-budget mandate |
| Profit max | Cutoff maximizing total modeled profit | Pure economics |

The primary policy is **70% approval**. The others are sensitivities, not alternative headlines. Thresholds are set on the validation policy half and applied unchanged to test.

### 3.4 Economics

Expected loss is:

```
EL = PD × LGD × exposure
```

The base case uses a **70% gross LGD**, matching the observed clipped mean charge-off severity. The SBA guarantee is treated as a separate lender-view sensitivity, not silently netted out of PD.

Expected profit is a simplified lifetime calculation:

```
interest = rate × years × (amount × 55%)
funding  = 4% × years × (amount × 55%)
servicing = 1% × years × (amount × 55%)
fee      = 1% × amount
performing = interest - funding - servicing + fee - $500
profit   = (1 - PD) × performing - EL
```

The assumptions are explicit because the profit number is a model, not an audited saving. The approval/bad-rate frontier is the robust decision surface if finance disagrees with the profit model.

---

## 4. Results

### 4.1 Discrimination and calibration

Out-of-time test, calibrated:

| Model | AUC | Gini | KS | Brier | Log loss | ECE | Mean PD | Observed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scorecard | 0.917 | 0.834 | 0.728 | 0.0497 | 0.1662 | 1.18% | 6.5% | 7.6% |
| **Gradient boosting** | **0.962** | **0.925** | **0.826** | **0.0346** | **0.1191** | **0.57%** | 7.1% | 7.6% |

The champion's bootstrap 95% AUC interval is **0.961 to 0.964**. The observed default rate is 7.63%. Both models underestimate the level slightly, which is expected: the FY2015-16 cohort defaults more often than FY2014.

### 4.2 The 70% operating point

| Metric | Gradient boosting | Scorecard |
|---|---:|---:|
| Approval rate | 73.4% | 71.9% |
| Approved loans | 75,831 | 74,262 |
| Approved dollars | $23.78B | $27.30B |
| Realized bad rate | 0.33% | 0.86% |
| Expected loss rate | 18 bps | 81 bps |
| Profit per loan | $10,268.96 | $10,737.76 |
| Total profit | $778.71M | $797.41M |

Gradient boosting approves **1,569 more loans** and selects **$3.51B less principal**. The two models select different loan sizes and terms. Multiplying a change in approval count by total portfolio dollars would misstate the change in lending.

The [manual review scenario](../reports/review_metrics.csv) retains those 75,831 automatic approvals. Raising only the review ceiling to the 75th percentile routes another 5,588 cases to a reviewer. Their historical principal totals $2.22B. This amount measures the size of the queue, with no assumption that a reviewer would approve those cases.

### 4.3 The profit-max reversal

| Policy | Model | Approval | Bad rate | EL rate | Profit / loan | Total profit |
|---|---|---:|---:|---:|---:|---:|
| 70% approval | GBM | 73.4% | 0.33% | 18 bps | $10.3K | $778.71M |
| 70% approval | Scorecard | 71.9% | 0.86% | 81 bps | $10.7K | $797.41M |
| Profit max | GBM | 85.4% | 0.81% | 53 bps | $10.6K | $934.53M |
| Profit max | Scorecard | 78.5% | 1.10% | 90 bps | $11.1K | $898.03M |
| 5% bad rate | GBM | 95.9% | 4.67% | 271 bps | $3.4K | $331.83M |
| 5% bad rate | Scorecard | 96.4% | 5.76% | 262 bps | $3.8K | $382.31M |
| 4% EL budget | GBM | 100.0% | 7.63% | 401 bps | -$1.2K | -$118.79M |
| 4% EL budget | Scorecard | 100.0% | 7.63% | 329 bps | $1.4K | $149.48M |

For the **5% charge-off rule**, all loans with an identical calibrated PD must receive the same decision. The corrected cutoffs select validation groups with charge-off rates of 4.04% for gradient boosting and 4.94% for the scorecard. On the later book the rates rise to 4.67% and 5.76%, respectively.

The **4% expected loss budget** allows the full validation book for both models. On test, gradient boosting reaches 4.006% and loses a modeled $118.79M across the book. The scorecard reaches 3.293% and earns a modeled $149.48M. The loss constraint alone does not ensure a profitable portfolio.

### 4.4 Access audit

The SBA file has no applicant race, sex, or age. The audit is therefore about **business segments**, not protected classes.

| Segment | Lowest-approval group | Highest-approval group | Ratio |
|---|---|---|---:|
| Amount | Q4 largest | Q1 smallest | 0.92 |
| Business age | Startup | 5+ years | 0.92 |
| Region | Territories | West | 0.80 |
| Sector | Agriculture | Finance and insurance | 0.63 |
| **Term** | **<=3 years** | **5-7 years** | **0.05** |

The term gap dominates. At the 70% cutoff:

| Term band | Applications | Approval | Bad rate | EL rate |
|---|---:|---:|---:|---:|
| <=3 years | 6,603 | 4.3% | 0.35% | 44 bps |
| 3-5 years | 14,913 | 56.9% | 0.31% | 29 bps |
| 5-7 years | 41,160 | 87.9% | 0.22% | 12 bps |
| 7-10 years | 23,175 | 81.5% | 0.39% | 10 bps |
| 10+ years | 17,420 | 68.8% | 0.58% | 24 bps |

In the 70/75 example, **282** of the 6,603 shortest-term loans pass automatically and **334** go to review. Even if every referral passed review, access in that segment would reach only **9.3%**. This is an upper bound. The data has no reviewer decisions. The [term breakdown](../reports/figures/review_mix.png) shows which products the band reaches.

### 4.5 Stability

| Feature | PSI (train vs test) | Status |
|---|---:|---|
| `processing_method` | 0.709 | Shift |
| `guarantee_ratio` | 0.495 | Shift |
| `initial_rate` | 0.113 | Monitor |
| `model_score` | 0.015 | Stable |

The score distribution is stable, but two features shifted materially. Score stability is not feature stability. A production monitoring plan should track both, plus approval and bad-rate drift against the target.

---

## 5. What the decision actually is

The model comparison does not end with "gradient boosting wins." It ends with a choice:

- If the mandate is **access and volume**, the 70% policy with the champion approves more applications (73.4% vs 71.9%), at a lower bad rate and lower EL, but with lower profit per loan and lower total profit than the scorecard.
- If the mandate is **total profit**, the profit-max cutoff with the champion produces $934.53M, ahead of the scorecard's $898.03M. The scorecard still earns more per loan.
- For **charge-off control**, only gradient boosting stays inside the 5% cap on the later book.
- For **loss budgeting**, the gradient boosting policy exceeds the 4% limit on test by less than one basis point.

The right answer depends on the lender's objective, risk appetite, and inclusion mandate. RiskBridge makes those tradeoffs visible instead of hiding them in a single metric.

---

## 6. What would change the decision

1. **A China pilot.** Rebuild the features on tax invoices, marketplace GMV, payment flows, logistics activity, and firmographics. Validate on a lender's own vintages. Do not transfer the SBA coefficients.
2. **Reject inference.** The current model only sees approved loans. A production model must account for the lender's prior selection.
3. **Vintage re-anchoring.** Recalculate the cutoff each quarter or year. The 70% target selected on FY2014 produced 73.4% on FY2015-16; that drift is normal and manageable, but it must be managed.
4. **Short-term lending.** Compare the cost and disposition of actual referrals by term. The simulated band alone cannot demonstrate better access.
5. **A model-risk review.** Agree the LGD, funding, servicing, and average-balance assumptions with finance before using the profit model for capital decisions.
6. **A lawful protected-attribute audit.** The SBA file cannot support one. A China pilot needs the relevant legal basis and a separate fair-lending review.

---

## 7. Reproduce

```powershell
$env:PYTHONPATH='src'
python -m riskbridge.data.load --config configs/base.yaml --force
python -m riskbridge.pipeline --config configs/base.yaml
python -m riskbridge.reporting --config configs/base.yaml
python -m streamlit run src/riskbridge/app.py
```

The pipeline writes [model metrics](../reports/model_metrics.csv), [policy results](../reports/policy_metrics.csv) and [review counts](../reports/review_metrics.csv), alongside full-precision validation scores and test predictions. See the [artifact index](README.md).

---

## 8. Conclusion

RiskBridge is a complete credit-risk decision stack on a real public loan book: two models, out-of-time calibration, four cutoffs, expected loss, profit, reason codes, an access audit, drift monitoring, a deterministic policy brief, and an executive PDF.

Its most useful result is not the AUC. It is the demonstration that **model ranking, profit, and inclusion are different objectives**, and that a serious credit project has to report all three. The system is ready for a shadow-mode pilot and a China data partnership—not for a production rollout on U.S. coefficients.

---

*Prepared as a portfolio case study for Tsinghua University's IMIS program. The benchmark is public; the economics are modeled; the reasoning is the deliverable.*
