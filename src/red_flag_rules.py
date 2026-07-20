"""
Rules-based detective analytics (control tests).

Each rule maps to a documented procurement fraud red flag and returns
vendor-level findings with evidence counts. Rules are deterministic and
auditable: given the same ledger they always produce the same output.

  R1  Threshold splitting   - clusters of invoices within 10% below the
                              approval threshold from one vendor/approver
                              within a 7-day window
  R2  Vendor-employee match - vendor address identical or near-identical
                              to an employee address
  R3  Duplicate payments    - same vendor + amount within 10 days
  R4  Round-number rate     - share of invoices on round amounts far
                              above the population baseline
  R5  Dormancy spike        - >= 6 months inactive followed by billing
                              above the vendor's own historical p95
"""

import pandas as pd
from difflib import SequenceMatcher

APPROVAL_THRESHOLD = 25_000


def r1_threshold_splitting(inv):
    band = inv[(inv.amount >= APPROVAL_THRESHOLD * 0.90) &
               (inv.amount < APPROVAL_THRESHOLD)].copy()
    if band.empty:
        return pd.DataFrame()
    band = band.sort_values(["vendor_id", "approver_id", "invoice_date"])
    band["gap_days"] = (band.groupby(["vendor_id", "approver_id"])["invoice_date"]
                        .diff().dt.days)
    clustered = band[band.gap_days <= 7]
    hits = (clustered.groupby("vendor_id")
            .agg(evidence_count=("invoice_id", "count"),
                 total_amount=("amount", "sum"))
            .reset_index())
    hits["rule"] = "R1_threshold_splitting"
    return hits[hits.evidence_count >= 2]


def r2_vendor_employee_match(vendors, employees, min_ratio=0.92):
    hits = []
    for _, v in vendors.iterrows():
        for _, e in employees.iterrows():
            ratio = SequenceMatcher(None, v.vendor_address.lower(),
                                    e.employee_address.lower()).ratio()
            if ratio >= min_ratio:
                hits.append({"vendor_id": v.vendor_id, "evidence_count": 1,
                             "total_amount": 0.0,
                             "rule": "R2_vendor_employee_address_match",
                             "detail": f"matches {e.employee_id} ({ratio:.2f})"})
    return pd.DataFrame(hits)


def r3_duplicate_payments(inv):
    inv = inv.sort_values(["vendor_id", "amount", "invoice_date"])
    inv["prev_date"] = inv.groupby(["vendor_id", "amount"])["invoice_date"].shift()
    dupes = inv[(inv.invoice_date - inv.prev_date).dt.days.between(0, 10)]
    hits = (dupes.groupby("vendor_id")
            .agg(evidence_count=("invoice_id", "count"),
                 total_amount=("amount", "sum"))
            .reset_index())
    hits["rule"] = "R3_duplicate_payments"
    return hits


def r4_round_numbers(inv, multiple=500, min_invoices=10):
    inv = inv.copy()
    inv["is_round"] = (inv.amount % multiple == 0)
    baseline = inv.is_round.mean()
    stats = (inv.groupby("vendor_id")
             .agg(n=("invoice_id", "count"), round_rate=("is_round", "mean"),
                  total_amount=("amount", "sum"))
             .reset_index())
    hits = stats[(stats.n >= min_invoices) &
                 (stats.round_rate >= max(0.5, baseline * 5))].copy()
    hits["evidence_count"] = (hits.n * hits.round_rate).astype(int)
    hits["rule"] = "R4_round_number_billing"
    return hits[["vendor_id", "evidence_count", "total_amount", "rule"]]


def r5_dormancy_spike(inv, vendors, dormant_days=180):
    inv = inv.sort_values(["vendor_id", "invoice_date"]).copy()
    # Case A: gap between invoices followed by billing at the vendor's own p95
    inv["gap"] = inv.groupby("vendor_id")["invoice_date"].diff().dt.days
    p95 = inv.groupby("vendor_id")["amount"].transform(lambda s: s.quantile(0.95))
    spikes = inv[(inv.gap >= dormant_days) & (inv.amount >= p95)]

    # Case B: long-onboarded vendor whose FIRST invoice arrives after a
    # long silence and lands above the population p90 (reactivated shell)
    first = inv.groupby("vendor_id").agg(first_date=("invoice_date", "min"),
                                         first_total=("amount", "sum"),
                                         n=("invoice_id", "count")).reset_index()
    first = first.merge(vendors[["vendor_id", "onboard_date"]], on="vendor_id")
    first["onboard_gap"] = (first.first_date - first.onboard_date).dt.days
    pop_p90 = inv.amount.quantile(0.90)
    per_inv = first.first_total / first.n
    reactivated = first[(first.onboard_gap >= 365 * 2) & (per_inv >= pop_p90)]

    frames = []
    if not spikes.empty:
        frames.append(spikes.groupby("vendor_id")
                      .agg(evidence_count=("invoice_id", "count"),
                           total_amount=("amount", "sum")).reset_index())
    if not reactivated.empty:
        frames.append(reactivated.rename(
            columns={"n": "evidence_count", "first_total": "total_amount"}
        )[["vendor_id", "evidence_count", "total_amount"]])
    if not frames:
        return pd.DataFrame()
    hits = pd.concat(frames, ignore_index=True).groupby("vendor_id").agg(
        evidence_count=("evidence_count", "sum"),
        total_amount=("total_amount", "sum")).reset_index()
    hits["rule"] = "R5_dormant_vendor_spike"
    return hits


def run_all(invoices, vendors, employees):
    frames = [
        r1_threshold_splitting(invoices),
        r2_vendor_employee_match(vendors, employees),
        r3_duplicate_payments(invoices),
        r4_round_numbers(invoices),
        r5_dormancy_spike(invoices, vendors),
    ]
    out = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    return out
