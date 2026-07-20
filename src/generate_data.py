"""
Synthetic procurement data generator.

Creates a realistic vendor master, employee master, and invoice ledger,
then injects five documented fraud schemes so detection logic can be
validated against known ground truth:

  S1  Invoice splitting     - purchases split just under the $25,000
                              approval threshold (control circumvention)
  S2  Shell vendor          - vendor address matches an employee address
                              (conflict of interest / billing scheme)
  S3  Duplicate payments    - same vendor, amount, and near-identical
                              invoice numbers paid twice
  S4  Round-number billing  - fabricated invoices clustered on round
                              amounts, violating Benford's Law
  S5  Dormant vendor spike  - long-inactive vendor suddenly billing
                              large amounts

Ground-truth labels are written to data/ground_truth.csv for evaluation
only; detection modules never read them.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
APPROVAL_THRESHOLD = 25_000

N_VENDORS = 120
N_EMPLOYEES = 60
N_MONTHS = 24
START = pd.Timestamp("2024-07-01")

STREETS = ["Union Station Dr", "Market St", "Rail Yard Rd", "Constitution Ave",
           "Liberty Blvd", "Depot Ln", "Harbor Way", "Summit Ave"]
CITIES = ["Washington", "Philadelphia", "Wilmington", "Baltimore", "New York"]
CATEGORIES = ["Track Materials", "IT Services", "Facilities", "Consulting",
              "Rolling Stock Parts", "Safety Equipment", "Janitorial", "Catering"]


def _address():
    return f"{RNG.integers(100, 9999)} {RNG.choice(STREETS)}, {RNG.choice(CITIES)}"


def build_masters():
    vendors = pd.DataFrame({
        "vendor_id": [f"V{1000+i}" for i in range(N_VENDORS)],
        "vendor_name": [f"Vendor {1000+i} LLC" for i in range(N_VENDORS)],
        "vendor_address": [_address() for _ in range(N_VENDORS)],
        "category": RNG.choice(CATEGORIES, N_VENDORS),
        "onboard_date": [START - pd.Timedelta(days=int(d))
                         for d in RNG.integers(200, 2000, N_VENDORS)],
    })
    employees = pd.DataFrame({
        "employee_id": [f"E{200+i}" for i in range(N_EMPLOYEES)],
        "employee_name": [f"Employee {200+i}" for i in range(N_EMPLOYEES)],
        "employee_address": [_address() for _ in range(N_EMPLOYEES)],
        "department": RNG.choice(["Procurement", "Engineering", "Finance",
                                  "Operations", "IT"], N_EMPLOYEES),
    })
    return vendors, employees


def normal_invoices(vendors, employees):
    """Legitimate baseline activity: amounts follow a log-normal
    distribution, which naturally satisfies Benford's Law."""
    rows = []
    inv_no = 50_000
    for _, v in vendors.iterrows():
        monthly_rate = RNG.uniform(0.5, 4.0)
        scale = RNG.uniform(800, 20_000)
        for m in range(N_MONTHS):
            for _ in range(RNG.poisson(monthly_rate)):
                inv_no += RNG.integers(1, 40)
                amount = float(np.round(RNG.lognormal(np.log(scale), 0.9), 2))
                rows.append({
                    "invoice_id": f"INV-{inv_no}",
                    "vendor_id": v.vendor_id,
                    "approver_id": RNG.choice(employees.employee_id),
                    "invoice_date": START + pd.Timedelta(days=int(m * 30 + RNG.integers(0, 29))),
                    "amount": max(amount, 50.0),
                    "description": f"{v.category} services",
                })
    return pd.DataFrame(rows)


def inject_schemes(invoices, vendors, employees):
    labels = []
    inv = invoices.copy()

    # S1: invoice splitting under the approval threshold
    s1_vendors = RNG.choice(vendors.vendor_id, 3, replace=False)
    rows = []
    for vid in s1_vendors:
        approver = RNG.choice(employees.employee_id)
        for k in range(6):
            base_date = START + pd.Timedelta(days=int(RNG.integers(60, 660)))
            for j in range(RNG.integers(2, 4)):
                rows.append({
                    "invoice_id": f"INV-S1-{vid}-{k}-{j}",
                    "vendor_id": vid, "approver_id": approver,
                    "invoice_date": base_date + pd.Timedelta(days=int(j)),
                    "amount": float(np.round(RNG.uniform(23_000, 24_950), 2)),
                    "description": "Consulting services",
                })
        labels.append((vid, "S1_invoice_splitting"))
    inv = pd.concat([inv, pd.DataFrame(rows)], ignore_index=True)

    # S2: shell vendor sharing an employee's address
    shell_vid = "V1997"
    insider = employees.sample(1, random_state=7).iloc[0]
    vendors.loc[len(vendors)] = {
        "vendor_id": shell_vid, "vendor_name": "Keystone Rail Solutions LLC",
        "vendor_address": insider.employee_address, "category": "Consulting",
        "onboard_date": START + pd.Timedelta(days=90),
    }
    rows = [{
        "invoice_id": f"INV-S2-{k}", "vendor_id": shell_vid,
        "approver_id": insider.employee_id,
        "invoice_date": START + pd.Timedelta(days=int(120 + k * 45)),
        "amount": float(np.round(RNG.uniform(8_000, 22_000), 2)),
        "description": "Advisory services",
    } for k in range(10)]
    labels.append((shell_vid, "S2_shell_vendor"))
    inv = pd.concat([inv, pd.DataFrame(rows)], ignore_index=True)

    # S3: duplicate payments
    s3_vendor = RNG.choice(invoices.vendor_id.unique())
    dupes = inv[inv.vendor_id == s3_vendor].head(4).copy()
    dupes["invoice_id"] = dupes["invoice_id"] + "A"
    dupes["invoice_date"] = dupes["invoice_date"] + pd.Timedelta(days=3)
    labels.append((s3_vendor, "S3_duplicate_payments"))
    inv = pd.concat([inv, dupes], ignore_index=True)

    # S4: round-number billing (Benford violation)
    s4_vid = "V1998"
    vendors.loc[len(vendors)] = {
        "vendor_id": s4_vid, "vendor_name": "Meridian Facility Group",
        "vendor_address": _address(), "category": "Facilities",
        "onboard_date": START - pd.Timedelta(days=400),
    }
    rows = [{
        "invoice_id": f"INV-S4-{k}", "vendor_id": s4_vid,
        "approver_id": RNG.choice(employees.employee_id),
        "invoice_date": START + pd.Timedelta(days=int(RNG.integers(0, 700))),
        "amount": float(RNG.choice([5000, 7500, 9000, 6000, 8000, 9500])),
        "description": "Facility maintenance",
    } for k in range(30)]
    labels.append((s4_vid, "S4_round_number_billing"))
    inv = pd.concat([inv, pd.DataFrame(rows)], ignore_index=True)

    # S5: dormant vendor spike
    s5_vid = "V1999"
    vendors.loc[len(vendors)] = {
        "vendor_id": s5_vid, "vendor_name": "Atlantic Track Supply Co",
        "vendor_address": _address(), "category": "Track Materials",
        "onboard_date": START - pd.Timedelta(days=1500),
    }
    rows = [{
        "invoice_id": f"INV-S5-{k}", "vendor_id": s5_vid,
        "approver_id": RNG.choice(employees.employee_id),
        "invoice_date": START + pd.Timedelta(days=int(650 + RNG.integers(0, 40))),
        "amount": float(np.round(RNG.uniform(40_000, 90_000), 2)),
        "description": "Emergency track materials",
    } for k in range(6)]
    labels.append((s5_vid, "S5_dormant_vendor_spike"))
    inv = pd.concat([inv, pd.DataFrame(rows)], ignore_index=True)

    return inv.sort_values("invoice_date").reset_index(drop=True), vendors, labels


def main():
    DATA_DIR.mkdir(exist_ok=True)
    vendors, employees = build_masters()
    invoices = normal_invoices(vendors, employees)
    invoices, vendors, labels = inject_schemes(invoices, vendors, employees)

    vendors.to_csv(DATA_DIR / "vendor_master.csv", index=False)
    employees.to_csv(DATA_DIR / "employee_master.csv", index=False)
    invoices.to_csv(DATA_DIR / "invoices.csv", index=False)
    pd.DataFrame(labels, columns=["vendor_id", "scheme"]).to_csv(
        DATA_DIR / "ground_truth.csv", index=False)

    print(f"Vendors: {len(vendors)} | Employees: {len(employees)} | "
          f"Invoices: {len(invoices)} | Schemes injected: {len(labels)}")


if __name__ == "__main__":
    main()
