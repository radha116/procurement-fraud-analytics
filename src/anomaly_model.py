"""
Unsupervised anomaly detection over vendor behavior profiles.

Raw invoices are aggregated into vendor-level behavioral features
(the "meaningful features ready to be consumed in predictive models"
step), then scored with an Isolation Forest. Because fraud labels do
not exist for emerging schemes, an unsupervised model is the right
tool: it surfaces vendors whose overall behavior deviates from the
population, complementing the deterministic rules.

Features per vendor:
  total_spend, invoice_count, avg_amount, max_amount,
  amount_cv           - coefficient of variation (fabricated billing is
                        often unnaturally uniform)
  near_threshold_rate - share of invoices within 10% below the approval
                        threshold
  round_rate          - share of round-number amounts
  approver_concentration - share of invoices tied to the single most
                        frequent approver (segregation-of-duties signal)
  burst_ratio         - max monthly spend / median monthly spend
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

APPROVAL_THRESHOLD = 25_000


def build_features(invoices):
    inv = invoices.copy()
    inv["month"] = inv.invoice_date.dt.to_period("M")
    inv["near_threshold"] = ((inv.amount >= APPROVAL_THRESHOLD * 0.9) &
                             (inv.amount < APPROVAL_THRESHOLD))
    inv["is_round"] = inv.amount % 500 == 0

    monthly = inv.groupby(["vendor_id", "month"])["amount"].sum()
    burst = (monthly.groupby("vendor_id").max() /
             monthly.groupby("vendor_id").median().clip(lower=1)).rename("burst_ratio")

    top_approver = (inv.groupby(["vendor_id", "approver_id"]).size()
                    .groupby("vendor_id").max())
    n_inv = inv.groupby("vendor_id").size()
    approver_conc = (top_approver / n_inv).rename("approver_concentration")

    feats = inv.groupby("vendor_id").agg(
        total_spend=("amount", "sum"),
        invoice_count=("invoice_id", "count"),
        avg_amount=("amount", "mean"),
        max_amount=("amount", "max"),
        amount_std=("amount", "std"),
        near_threshold_rate=("near_threshold", "mean"),
        round_rate=("is_round", "mean"),
    )
    feats["amount_cv"] = (feats.amount_std / feats.avg_amount).fillna(0)
    feats = feats.drop(columns="amount_std").join(burst).join(approver_conc)
    return feats.fillna(0)


def score_vendors(invoices, contamination=0.05, random_state=42):
    feats = build_features(invoices)
    X = RobustScaler().fit_transform(feats)
    model = IsolationForest(n_estimators=300, contamination=contamination,
                            random_state=random_state)
    model.fit(X)
    feats = feats.copy()
    # Higher = more anomalous (sign flipped from sklearn convention)
    feats["anomaly_score"] = -model.score_samples(X)
    feats["anomaly_flag"] = model.predict(X) == -1
    return feats.sort_values("anomaly_score", ascending=False).reset_index()
