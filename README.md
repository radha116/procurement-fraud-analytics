# Procurement Fraud Analytics

An end to end fraud detection pipeline for procurement and vendor billing data. The project combines deterministic red flag rules (control tests), Benford's Law corroboration, and unsupervised machine learning (Isolation Forest) into a single composite risk score, then produces a triaged, auditable case list ready for investigative review.

Because real procurement data is confidential, the pipeline runs on a synthetic ledger of 6,000+ invoices across 120+ vendors with five documented fraud schemes injected as ground truth. This makes detection performance measurable: the current pipeline surfaces 6 of 7 scheme vendors in the top 10 of 123, with the seventh caught by a direct escalation rule.

## Fraud schemes modeled

| Scheme | Description | Primary red flag |
|---|---|---|
| Invoice splitting | Purchases split just under the $25,000 approval threshold | Clusters of near threshold invoices from one vendor and approver within days |
| Shell vendor | Vendor address matches an employee address | Vendor to employee entity match (conflict of interest) |
| Duplicate payments | Same vendor and amount billed twice under altered invoice numbers | Cent precise amount collisions within a short window |
| Round number billing | Fabricated invoices clustered on round amounts | Benford's Law first digit deviation, high round number rate |
| Dormant vendor spike | Long inactive vendor suddenly billing large amounts | Reactivation after dormancy at amounts above the vendor's own history |

## Detection layers

**1. Rules based control tests (`src/red_flag_rules.py`).** Five deterministic rules, each mapped to a documented procurement fraud red flag. Rules are auditable and repeatable: the same ledger always produces the same findings, which matters when results feed investigations.

**2. Benford's Law (`src/benford.py`).** Per vendor chi square test of first digit distributions against the Benford expectation. Used as corroboration, never as standalone proof.

**3. Behavioral anomaly detection (`src/anomaly_model.py`).** Invoices are aggregated into vendor level behavioral features (spend, amount variability, near threshold rate, round number rate, approver concentration, monthly burst ratio) and scored with an Isolation Forest. The unsupervised approach matters because emerging fraud schemes have no historical labels to train on.

**4. Composite scoring and triage (`src/run_pipeline.py`).** Signals combine into a 0 to 100 risk score weighted toward rule findings (documented control violations) with model and Benford corroboration. Exact duplicate payments bypass ranking entirely and route to direct escalation, since they represent recoverable overpayments regardless of overall vendor risk.

## Results

![Risk scores](output/risk_scores.png)

![Benford violation](output/benford_v1998.png)

Evaluation against injected ground truth (labels are never visible to detection logic):

```
6/7 injected schemes appear in the top 10 of 123 vendors
S4_round_number_billing   rank 1
S1_invoice_splitting      ranks 2, 6, 9
S5_dormant_vendor_spike   rank 4
S2_shell_vendor           rank 5
S3_duplicate_payments     rank 14, direct escalation flag
```

## Design principles

- **Auditable.** Every flag traces to a named rule with evidence counts, or a documented feature and model configuration with fixed random seeds. Findings can be reproduced exactly.
- **Layered.** Rules catch known scheme signatures; the unsupervised model catches behavioral deviation that no rule anticipated. Neither layer alone covers both.
- **Triage oriented.** Output is a ranked case list sized for analyst capacity, not an unbounded alert feed. False positive cost is treated as a first class design constraint.

## Run it

```
pip install pandas numpy scikit-learn matplotlib
python src/generate_data.py
python src/run_pipeline.py
```

Outputs: `output/case_list.csv` (triaged vendor risk scores), `output/rule_findings.csv` (rule level evidence), and the two charts above.

## Roadmap

- LLM extraction module: convert free text fraud tips and scanned invoice text into structured, analysis ready records
- Entity link analysis: shared bank accounts and phone numbers across vendors and employees via graph analysis
- Supervised scoring layer trained on confirmed case outcomes once labels accumulate
