"""
Benford's Law first-digit analysis.

Naturally occurring financial amounts follow Benford's expected
first-digit distribution (digit 1 leads ~30.1% of the time). Fabricated
invoice amounts often deviate. Each vendor with enough volume is scored
with a chi-square statistic against the Benford expectation; high
scores are treated as a corroborating signal, never proof on their own.
"""

import numpy as np
import pandas as pd

BENFORD_P = np.log10(1 + 1 / np.arange(1, 10))


def first_digit(amounts):
    return amounts.astype(str).str.replace(r"[^1-9]", "", regex=True).str[0].astype(int)


def benford_scores(invoices, min_invoices=15):
    inv = invoices.copy()
    inv["fd"] = first_digit(inv.amount)
    rows = []
    for vid, grp in inv.groupby("vendor_id"):
        n = len(grp)
        if n < min_invoices:
            continue
        observed = grp.fd.value_counts().reindex(range(1, 10), fill_value=0).values
        expected = BENFORD_P * n
        chi2 = float(((observed - expected) ** 2 / expected).sum())
        rows.append({"vendor_id": vid, "n_invoices": n, "benford_chi2": chi2})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["benford_flag"] = out.benford_chi2 > out.benford_chi2.quantile(0.98)
    return out.sort_values("benford_chi2", ascending=False)
