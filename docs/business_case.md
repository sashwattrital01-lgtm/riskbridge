# Business Case: RiskBridge

**A decision layer for SME credit—not another score.**

---

## 1. The customer

RiskBridge is designed for three related buyers:

1. **SME lenders and challenger banks** that underwrite small business loans and need a consistent, explainable PD policy.
2. **Supply-chain finance and cross-border commerce platforms** that have merchant cash-flow data but lack a credit-risk decision layer.
3. **Guarantee programs and development finance institutions** that need to balance access, losses, and inclusion across segments.

The initial user is a **credit risk lead** at an SME lender. The economic buyer is the **chief risk officer or head of lending**. The operational users are underwriters, portfolio managers, and model risk reviewers.

The public SBA benchmark is a stand-in for a lender's own application book. It is not a client portfolio. The business case below describes what the system would change and how a pilot would test it.

---

## 2. The pain

SME lending teams typically face five problems:

### 2.1 A score without a decision

A model produces a rank or a PD. Underwriters still need a cutoff, a risk appetite, and a pricing view. When those are set by intuition, the model's value is invisible and the policy is hard to defend.

### 2.2 A decision without a dollar

Credit committees think in expected loss and profit, not AUC. A 1% PD means something different on a $50,000 working-capital loan than on a $2M real-estate loan. Without exposure and LGD, the risk number is incomplete.

### 2.3 An explanation gap

Declined applicants and regulators need reasons. A black-box score with no reason codes creates operational and compliance friction. A scorecard with WOE contributions is easier to explain, but it may leave performance on the table.

### 2.4 An inclusion blind spot

A global cutoff can quietly exit a product segment. In the SBA benchmark, the 70% policy approves **4.3%** of loans of 3 years or less versus **87.9%** of 5-7 year loans. That is a product-mix decision with real access consequences. Most model reports do not show it.

### 2.5 A monitoring gap

Models drift. In the SBA benchmark, `processing_method` PSI is **0.709** and `guarantee_ratio` PSI is **0.495** between train and test, even though score PSI is only **0.015**. A team that monitors only the score will miss the feature shift.

---

## 3. The product

RiskBridge is a **credit decision layer** with five components:

| Component | What it does | Business output |
|---|---|---|
| PD models | Scorecard + GBM, calibrated on a holdout | A probability, not just a rank |
| Policy engine | Four cutoff objectives, frontier, segment tables | An operating point tied to appetite |
| Economics | Expected loss, expected profit, lender-view guarantee | A dollar view of the decision |
| Explainability | WOE reason codes, segment audit | Defensible declines and inclusion review |
| Monitoring | PSI, calibration, approval/bad-rate drift | Early warning before losses emerge |

The Streamlit app has five views. **Executive** compares four policy objectives. **Policy lab** lets an analyst change the referral band, inspect a case and export the scenario. **Model quality**, **Segment access** and **Method & data** document the evidence and limitations.

---

## 4. Value levers

### 4.1 Better risk selection

On the out-of-time test book, the champion at the 70% target approves **73.4%** of applications with a **0.33%** realized bad rate and **18 bps** expected loss. The scorecard approves **71.9%** at **0.86%** bad rate and **81 bps** EL. The champion's extra approvals come with lower credit losses, but lower profit per loan.

The business value is not "the champion is better." It is that the lender can **see the tradeoff** and choose an operating point that matches its mandate.

### 4.2 The cost of loosening

Moving from the 70% target to the full book (100% approval) raises the champion's EL rate from **18 bps** to **401 bps** and turns modeled profit from **+$10.3K per loan** to **-$1.2K per loan**. The exact numbers depend on the assumptions, but the direction is the point: a cutoff is an economic decision, not a formatting choice.

This is a useful board-level framing: "What does it cost to approve the next 26.6% of applications?" The model answers with a frontier, not a single number.

### 4.3 Faster, more consistent underwriting

The 70/75 example sends 5,588 cases to review. At an illustrative $100 per case, the review bill would be $558,800. The cost is a scenario input. A pilot would need to measure handling time, decisions and subsequent losses before claiming any benefit.

The pilot should measure **time-to-decision** and **override rate**, not just AUC. A model that improves neither is a science project.

### 4.4 Auditability and model risk

The scorecard is a transparent benchmark; the GBM is a performance challenger; the policy is pre-registered; the brief is generated from artifacts. This is the shape of a model-risk package: documented data, documented splits, documented assumptions, documented limitations.

The system does not replace a model-risk function. It gives that function something concrete to review.

### 4.5 Inclusion as a first-class output

The segment audit makes the access consequences of a cutoff visible. In the SBA benchmark, the term gap is 21x. A lender that wants to serve short-term borrowers can see that the global cutoff effectively exits that product. The response is a product or segment decision, not a cosmetic threshold change.

---

## 5. Who pays, and for what

| Buyer | Budget line | What they buy |
|---|---|---|
| SME lender | Credit risk / underwriting tech | A PD + policy layer integrated with origination |
| Supply-chain platform | Merchant risk / working capital | A credit decision API on top of GMV and payment data |
| Guarantee program | Portfolio risk / inclusion | A segment-level policy and monitoring toolkit |
| Consultancy | Delivery engagement | A reproducible diagnostic and pilot framework |

A realistic engagement is not "buy a model." It is:

1. **Diagnostic** (2-4 weeks): map the lender's data, define the target, reproduce a baseline, and quantify the decision gap.
2. **Pilot** (8-12 weeks): shadow mode, champion-challenger, segment review, and a go/no-go readout.
3. **Production** (3-6 months): integration, monitoring, model-risk sign-off, and retraining cadence.

The SBA benchmark is the diagnostic accelerator: it proves the method and provides a reference point before the lender's data is ready.

---

## 6. Pilot design

### 6.1 Objective

Test whether the decision layer improves **risk-adjusted approval** without causing unacceptable segment deterioration—not whether the GBM has a higher AUC.

### 6.2 Scope

- One product line (e.g., working-capital loans up to $500,000).
- One or two vintages.
- Applications scored in shadow mode; no decision changes in weeks 1-4.
- Champion-challenger in weeks 5-8 at the same target.
- Controlled rollout in weeks 9-12 if the gates are met.

### 6.3 Timeline

| Phase | Weeks | Activities | Exit criterion |
|---|---|---|---|
| Data and legal | 1-2 | Feature availability, privacy review, target definition, baseline | Data contract signed |
| Shadow | 3-6 | Score applications, log recommendations, capture overrides | No decision change; data quality verified |
| Champion-challenger | 7-10 | Same-target comparison, segment review, calibration check | No material segment deterioration |
| Readout | 11-12 | Economics, monitoring, go/no-go | Approval and bad rate inside appetite |

### 6.4 KPIs

| KPI | Why it matters | Target |
|---|---|---|
| Approval rate | Access and volume | Within 2 pp of the target |
| Realized bad rate | Risk appetite | Within 0.5 pp of the target |
| Expected loss rate | Capital efficiency | Within the agreed budget |
| Profit per loan | Unit economics | Positive and stable |
| Override rate | Model-usability signal | Declining over the pilot |
| Time-to-decision | Operational value | Measurable reduction |
| Segment approval ratio | Inclusion | No unexplained deterioration |
| Score PSI / ECE | Stability | Green or amber, with an action plan |

### 6.5 What the pilot must not do

- Test product terms and pricing before raising a global PD cutoff to expand access.
- Do not treat the validation threshold as permanent; re-anchor each vintage.
- Do not use the profit model for capital decisions before finance signs off on the assumptions.
- Do not claim fair-lending compliance without protected-attribute data and legal review.

---

## 7. Economics of the pilot

The SBA benchmark gives a reference range, not a client P&L:

| Scenario (champion, test) | Approval | Bad rate | EL rate | Profit / loan | Total profit |
|---|---:|---:|---:|---:|---:|
| 70% target | 73.4% | 0.33% | 18 bps | $10.3K | $778.71M |
| Profit max | 85.4% | 0.81% | 53 bps | $10.6K | $934.53M |
| Full book | 100.0% | 7.63% | 401 bps | -$1.2K | -$118.79M |

The full-book row is not a recommendation. It shows the cost of removing the cutoff. The profit-max row shows what a purely economic objective would choose; it may conflict with an access mandate.

A pilot should replace these benchmark numbers with the lender's own approved dollars, rates, terms, and losses. The model's job is to make the tradeoff explicit, not to import the SBA economics.

---

## 8. China transfer

### 8.1 Why China

China's SME and cross-border e-commerce segments are large, data-rich, and underserved by traditional credit models. Platforms and banks have alternative data—tax invoices, marketplace GMV, payment flows, logistics activity—that can support a better PD model than a thin bureau file.

### 8.2 What transfers

- The **method**: temporal validation, calibration, cutoff policy, expected loss, segment audit, monitoring.
- The **decision architecture**: scorecard benchmark + nonlinear challenger + policy layer + reason codes.
- The **discipline**: no test peeking, explicit assumptions, documented limitations.

### 8.3 What does not transfer

- The **coefficients**. SBA term, guarantee, and processing-channel effects are U.S.-specific.
- The **70% cutoff**. It is a benchmark operating point, not a China policy.
- The **LGD and profit assumptions**. Funding, servicing, fee, and recovery economics differ.
- The **fairness conclusion**. The SBA file has no protected attributes; China requires a lawful local review.

### 8.4 China data requirements

| Data | Use | Owner |
|---|---|---|
| Tax invoices | Revenue stability, seasonality, counterparty concentration | Lender / tax authority |
| Marketplace GMV | Demand, refunds, chargebacks, seller tenure | Platform |
| Payment flows | Cash-flow volatility, settlement timing | Payment provider / bank |
| Logistics activity | Order fulfillment, returns, inventory turns | Logistics provider |
| Firmographics | Age, sector, region, legal form | Registry / lender |
| Repayment history | Prior loans, delinquency, guarantees | Lender / credit bureau |

### 8.5 Regulatory considerations

- **Personal Information Protection Law (PIPL):** lawful basis, minimum necessary data, purpose limitation, and cross-border transfer rules.
- **Data Security Law:** classification, access control, and security assessment for important data.
- **Fair-lending and consumer protection:** protected-attribute review, adverse-action reasons, and complaint handling.
- **Credit reporting rules:** use of credit data and bureau interfaces.
- **Model risk:** explainability, validation, and ongoing monitoring for regulated lending.

This is a design checklist, not legal advice. A China pilot needs local counsel and a data partner.

---

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Model overfits the SBA program | Treat the benchmark as a method demo; rebuild on local data |
| Calibration drift | Re-anchor the cutoff each vintage; monitor ECE |
| Feature drift | Monitor PSI for top features, not just score |
| Segment exclusion | Report approval ratios; set segment targets or redesign the product |
| Profit assumptions wrong | Use the approval/bad-rate frontier as the robust surface |
| No reject inference | Add a reject-inference study before production |
| Regulatory challenge | Document reason codes, data provenance, and model limitations |
| Vendor/data dependency | Keep the pipeline reproducible; avoid proprietary black boxes |

---

## 10. What success looks like

A successful pilot would show:

1. **Ranking and calibration hold** on the lender's out-of-time vintage.
2. **The cutoff is defensible** to credit risk and finance, in dollars and in segment terms.
3. **Override rates fall** or become better targeted.
4. **Decision time falls** without a rise in bad rate.
5. **No unexplained segment deterioration** at the chosen operating point.
6. **Monitoring is live** and the team knows what would trigger a rollback.

A successful product would show that the decision layer pays for itself through better risk selection, faster decisions, or improved access—measured on the lender's book, not on the SBA benchmark.

---

## 11. Conclusion

RiskBridge is not a promise of savings. It is a way to make the credit decision explicit: the PD, the cutoff, the expected loss, the profit, the reason, and the excluded segment.

The SBA benchmark proves the method and exposes the tradeoffs. The next step is a lender's own data, a shadow-mode pilot, and a model-risk review. That is the path from a portfolio project to a business.

---

*Prepared as a portfolio business case for Tsinghua University's IMIS program. The benchmark is public; the pilot economics must be local.*
