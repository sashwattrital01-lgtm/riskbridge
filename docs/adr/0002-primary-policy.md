# ADR-0002: Make 70% Approval the Primary Policy and Keep the Other Objectives as Sensitivities

- **Status:** Accepted
- **Date:** 2026-12-02. Evidence corrected 2026-12-18 in v0.2.0.
- **Deciders:** RiskBridge project
- **Related:** [Validation protocol](../validation_protocol.md), [Model card](../model_card.md)

---

## Context

The pipeline can select a cutoff in four ways:

1. **70% approval target** — the 70th percentile of validation PD.
2. **5% realized bad rate** — the highest cutoff whose validation approved book has a bad rate ≤5%.
3. **4% expected-loss budget** — the highest cutoff whose validation EL rate ≤4%.
4. **Profit max** — the cutoff that maximizes total modeled profit.

Each answers a different question. A portfolio project that reports only the most flattering objective is not a decision system; it is a leaderboard.

The first evaluation of the 5% charge-off rule could stop partway through a group of loans with equal calibrated scores. The applied cutoff included the whole group, so the portfolio already exceeded the limit on validation. The v0.2.0 correction evaluates only complete groups. This changes the evidence for the sensitivities and leaves the primary rule intact.

---

## Decision

Make **70% approval** the primary policy, and keep the other three as explicit sensitivities.

### Why 70% approval

- **Transparent.** It is a share of applications, not a dollar assumption or a model-specific PD level.
- **Auditable.** A reviewer can reproduce the cutoff from the validation PD distribution.
- **Comparable.** The same target can be applied to the scorecard and the GBM.
- **Operational.** It maps to a volume/access mandate that a credit committee can set.
- **Honest about drift.** The validation cutoff produces 73.4% test approval; the gap is reported rather than hidden.

### Why keep the other policies

- **5% bad rate** tests a charge-off limit. Gradient boosting reaches 4.67% on test, while the scorecard reaches 5.76%.
- **4% EL budget** admits the whole validation book. The champion's expected loss rate moves from 3.903% on validation to 4.006% on test.
- **Profit max** shows the economic objective and the model-ranking reversal. It is essential to the "AUC is not the decision" argument.

### Why not profit max as primary

Profit max depends on the LGD, funding, servicing, fee, fixed-cost, and average-balance assumptions. Those are planning inputs, not audited economics. A primary policy that moves when finance changes the funding assumption is not a stable decision anchor. The 70% target is assumption-light; the profit frontier is the sensitivity.

### Why not 5% bad rate as primary

The observed charge-off limit depends on which loans have resolved. The SBA extract excludes active loans. A 70th-percentile volume objective gives a common benchmark for both models without implying that a charge-off limit will hold across vintages.

---

## Consequences

### Positive

- The primary decision is easy to explain and reproduce.
- The policy comparison shows the cost of different objectives in dollars and access terms.
- The champion-challenger comparison is fair: both models use the same target.
- The brief can say "the AUC winner is not automatically the profit winner" and prove it.

### Negative

- The 70% target is a benchmark choice, not a universal optimum.
- Tied scores produce 71.54% validation approval at the 70th percentile. Applying that cutoff to FY2015–16 produces 73.43% approval.
- The profit-max result may be more attractive to a purely economic buyer; the brief must explain why it is not the headline.
- A lender with a different mandate would choose a different primary policy.

### Mitigations

- Report all four policies in the policy brief, PDF, app, and README.
- Keep the [70/75 review band](../validation_protocol.md#53-manual-review) as a separate scenario. It routes cases without attributing outcomes to human reviewers.
- State the validation-to-test drift explicitly.
- Provide the approval/bad-rate frontier so a lender can choose its own point.
- Re-anchor the cutoff each vintage in production.

---

## Economic assumptions

The base case uses:

| Assumption | Value | Reason |
|---|---:|---|
| Gross LGD | 70% | Observed clipped mean charge-off severity |
| Funding cost | 4% / year | Planning assumption |
| Servicing cost | 1% / year | Collections and administration |
| Origination fee | 1% of approval | Up-front revenue |
| Fixed cost | $500 / loan | Underwriting and onboarding |
| Average balance | 55% of approval | Amortizing loan |

The SBA guarantee is treated as a **separate lender-view sensitivity**, not netted into PD or LGD. This keeps the credit-risk estimate and the program transfer separate.

---

## Alternatives rejected

- **Headline 5% bad rate.** The scorecard misses the target on the later cohort.
- **Headline 4% EL budget.** Neither model restricts volume on the validation cohort.
- **Headline profit max:** rejected as the primary because it is assumption-dependent; retained as a sensitivity.
- **Report only the champion:** rejected because the scorecard wins on profit per loan at 70% and the comparison is the point.

---

## Review

Revisit this decision if:

- A lender partner specifies a different risk appetite.
- The profit assumptions are audited and stable enough to serve as the primary anchor.
- A China pilot produces a local calibration and a local policy target.
- The 70% target causes unacceptable segment outcomes in a live pilot.

---

*This ADR records a portfolio design choice, not a regulatory or investment recommendation.*
