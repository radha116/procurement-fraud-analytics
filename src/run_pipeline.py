"""
End-to-end pipeline:

  1. Load vendor master, employee master, invoice ledger
  2. Run deterministic red-flag rules (control tests)
  3. Run Benford's Law corroboration
  4. Run Isolation Forest behavioral anomaly scoring
  5. Combine signals into a composite vendor risk score
  6. Write a triaged case list, evaluate against ground truth,
     and produce charts for the summary report

Outputs land in output/. Ground truth is used ONLY for evaluation.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

from red_flag_rules import run_all
from benford import benford_scores, BENFORD_P, first_digit
from anomaly_model import score_vendors

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "output"


def composite_score(rules, benford, anomaly):
    rule_w = (rules.groupby("vendor_id")
              .agg(rules_hit=("rule", "nunique"),
                   rule_evidence=("evidence_count", "sum"),
                   rules_list=("rule", lambda s: "; ".join(sorted(set(s)))))
              .reset_index())
    df = (anomaly[["vendor_id", "anomaly_score", "anomaly_flag"]]
          .merge(rule_w, on="vendor_id", how="left")
          .merge(benford[["vendor_id", "benford_chi2", "benford_flag"]],
                 on="vendor_id", how="left"))
    df[["rules_hit", "rule_evidence"]] = df[["rules_hit", "rule_evidence"]].fillna(0)
    df["benford_flag"] = df.benford_flag.fillna(False)
    df["rules_list"] = df.rules_list.fillna("")

    # Normalize anomaly score to 0-1, then weight: rules are the
    # strongest signal (documented control violations), model and
    # Benford corroborate.
    a = df.anomaly_score
    df["anomaly_norm"] = (a - a.min()) / (a.max() - a.min())
    # Exact duplicate payments are cent-precise control violations:
    # route straight to AP recovery regardless of composite rank.
    df["direct_escalation"] = df.rules_list.str.contains("R3_duplicate_payments")
    df["risk_score"] = (
        50 * np.minimum(df.rules_hit, 2) / 2
        + 35 * df.anomaly_norm
        + 15 * df.benford_flag.astype(int)
        + 10 * df.direct_escalation.astype(int)
    ).round(1).clip(upper=100)
    return df.sort_values("risk_score", ascending=False).reset_index(drop=True)


def evaluate(cases, truth, top_n=10):
    flagged = set(cases.head(top_n).vendor_id)
    hits = truth[truth.vendor_id.isin(flagged)]
    print(f"\nEvaluation: {len(hits)}/{len(truth)} injected schemes appear "
          f"in the top {top_n} of {len(cases)} vendors")
    for _, r in truth.iterrows():
        rank = cases.index[cases.vendor_id == r.vendor_id]
        rank = int(rank[0]) + 1 if len(rank) else None
        print(f"  {r.scheme:28s} {r.vendor_id}  rank={rank}")


def charts(cases, invoices, truth):
    OUT.mkdir(exist_ok=True)

    top = cases.head(12).iloc[::-1]
    colors = ["#c0392b" if v in set(truth.vendor_id) else "#7f8c8d"
              for v in top.vendor_id]
    plt.figure(figsize=(9, 5))
    plt.barh(top.vendor_id, top.risk_score, color=colors)
    plt.xlabel("Composite risk score (0-100)")
    plt.title("Top vendors by fraud risk score\n(red = injected scheme, grey = clean)")
    plt.tight_layout()
    plt.savefig(OUT / "risk_scores.png", dpi=150)
    plt.close()

    s4 = invoices[invoices.vendor_id == "V1998"]
    obs = (first_digit(s4.amount).value_counts(normalize=True)
           .reindex(range(1, 10), fill_value=0))
    plt.figure(figsize=(8, 4.5))
    x = np.arange(1, 10)
    plt.bar(x - 0.2, BENFORD_P, width=0.4, label="Benford expected", color="#2c3e50")
    plt.bar(x + 0.2, obs.values, width=0.4, label="V1998 observed", color="#c0392b")
    plt.xticks(x)
    plt.xlabel("First digit")
    plt.ylabel("Proportion")
    plt.title("Benford's Law violation - fabricated round-number billing")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "benford_v1998.png", dpi=150)
    plt.close()


def main():
    vendors = pd.read_csv(DATA / "vendor_master.csv", parse_dates=["onboard_date"])
    employees = pd.read_csv(DATA / "employee_master.csv")
    invoices = pd.read_csv(DATA / "invoices.csv", parse_dates=["invoice_date"])
    truth = pd.read_csv(DATA / "ground_truth.csv")

    print(f"Loaded {len(invoices):,} invoices across {len(vendors)} vendors")

    rules = run_all(invoices, vendors, employees)
    print(f"Red-flag rules produced {len(rules)} vendor-rule findings")

    benford = benford_scores(invoices)
    anomaly = score_vendors(invoices)
    cases = composite_score(rules, benford, anomaly)

    OUT.mkdir(exist_ok=True)
    cases.to_csv(OUT / "case_list.csv", index=False)
    rules.to_csv(OUT / "rule_findings.csv", index=False)

    print("\nTop 10 triaged cases:")
    cols = ["vendor_id", "risk_score", "rules_hit", "benford_flag", "direct_escalation", "rules_list"]
    print(cases[cols].head(10).to_string(index=False))

    evaluate(cases, truth)
    charts(cases, invoices, truth)
    print(f"\nOutputs written to {OUT}")


if __name__ == "__main__":
    main()
