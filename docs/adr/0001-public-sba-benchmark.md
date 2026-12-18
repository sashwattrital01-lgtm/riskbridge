# ADR-0001: Use the U.S. SBA 7(a) FOIA File as the Public Credit Benchmark

- **Status:** Accepted
- **Date:** 2026-12-02
- **Deciders:** RiskBridge project
- **Related:** [Data card](../data_card.md), [Validation protocol](../validation_protocol.md)

---

## Context

The portfolio needs a flagship FinTech / SME credit project with:

- Real loan-level outcomes, not a toy dataset.
- Enough rows and vintages for a temporal validation.
- A defensible target definition.
- Public provenance and a reproducible download.
- A credible bridge to Chinese SME lending without fabricating a China pilot.

The ideal dataset would be a Chinese bank's SME loan book or a Chinese platform's merchant credit panel. That data is not publicly accessible at loan level without a commercial or research agreement. The IEEE ChinaZJB dataset requires an IEEE DataPort account and does not cover the specific cross-border/SME question. A synthetic dataset would demonstrate code but not credit-risk judgment.

Options considered:

| Option | Real outcomes | Loan-level | Public | Temporal depth | China relevance | Verdict |
|---|---|---|---|---|---|---|
| Chinese bank loan book | Yes | Yes | No | Unknown | High | Not accessible |
| IEEE ChinaZJB | Yes | Yes | Account | Limited | High | Access blocked |
| Lending Club | Yes | Yes | Yes | 2007-2018 | Low (U.S. consumer) | Wrong segment |
| SBA 7(a) FOIA | Yes | Yes | Yes | 2010-2016 used | Medium (SME proxy) | **Chosen** |
| Synthetic SME panel | No | Yes | Yes | Controlled | Low | Rejected |

---

## Decision

Use the **U.S. SBA 7(a) FOIA extract** as the public benchmark, with the following constraints:

1. **Real resolved outcomes only.** Keep `PIF` and `CHGOFF`; exclude active `EXEMPT` loans.
2. **Temporal split.** Train FY2010-2013, validate FY2014, test FY2015-2016.
3. **Application-time features only.** No outcome fields, no LGD, no post-approval information.
4. **Document the transfer gap.** The README, data card, model card, and business case state that this is a U.S. program benchmark, not Chinese SME data.
5. **No fabricated China pilot.** The China section describes data requirements and regulatory considerations, not results.
6. **Publish the checksum and selection rules.** The raw file is public; the build is reproducible.

---

## Why this dataset

- **Real credit events.** `CHGOFF` is a terminal workout outcome, not a synthetic label.
- **Scale.** 305,972 resolved loans; 103,271 out-of-time test loans.
- **Temporal depth.** Four training vintages, one validation vintage, two test vintages.
- **Application-time features.** Amount, term, rate, guarantee, jobs, collateral, business age/type, processing channel, sector, and region.
- **Public provenance.** The SBA publishes the file and a data dictionary under FOIA.
- **SME relevance.** 7(a) is a small-business loan program; the features and decision problem are closer to SME lending than consumer credit.

---

## Consequences

### Positive

- The project can report real out-of-time AUC, calibration, approval, bad rate, and segment outcomes.
- The temporal split exposes calibration drift and feature drift, which a random split would hide.
- The policy layer can be evaluated in dollars and by segment on a credible book.
- The China transfer section is honest: method and decision architecture transfer; coefficients and thresholds do not.

### Negative

- **Resolved-loan selection.** Active loans are excluded; later vintages are less resolved.
- **No reject inference.** Only approved loans are observed.
- **No borrower financials.** Revenue, cash flow, leverage, and bureau score are absent.
- **No protected attributes.** The fairness section is an access audit, not a disparate-impact test.
- **U.S. program context.** SBA guarantee rules and processing channels differ from Chinese lending.
- **Large raw file.** The 255 MB CSV is not committed; the cleaned 5.3 MB panel is.

### Mitigations

- Document the biases in the data card and model card.
- Report the unresolved-loan limitation next to every default-rate claim.
- Use the approval/bad-rate frontier, not just profit, as the robust decision surface.
- Frame China as a pilot design, not a result.
- Keep the raw checksum and selection rules reproducible.

---

## Alternatives rejected

- **Synthetic data:** rejected because it cannot support a credible credit-risk narrative.
- **Lending Club:** rejected because it is consumer credit, not SME lending.
- **ChinaZJB:** rejected because access was blocked and the scope did not match the cross-border/SME question.
- **No benchmark / theory only:** rejected because the portfolio requires a real, inspectable decision system.

---

## Review

This decision should be revisited if:

- A lawful, loan-level Chinese SME dataset becomes available.
- A lender partner provides a pilot vintage.
- The SBA file changes its schema or as-of cadence.
- The portfolio's China focus requires a dedicated China dataset rather than a transferable method.

---

*This ADR records a portfolio design choice, not a regulatory or investment recommendation.*
