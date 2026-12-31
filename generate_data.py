import os
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

np.random.seed(42)
random.seed(42)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

STUDY_ID = "CT-2026-001"
SITES = ["SITE-101", "SITE-102", "SITE-103", "SITE-104", "SITE-105"]
ARMS = ["Drug_A_50mg", "Placebo"]
N_SUBJECTS = 200
START_BASE = datetime(2026, 1, 10)

# 1. DM (Demographics)
dm_rows = []
for i in range(1, N_SUBJECTS + 1):
    site = random.choice(SITES)
    usubjid = f"{STUDY_ID}-{site}-{i:03d}"
    rfstdtc = START_BASE + timedelta(days=random.randint(0, 60))
    dm_rows.append({
        "STUDYID": STUDY_ID,
        "DOMAIN": "DM",
        "USUBJID": usubjid,
        "SITEID": site,
        "AGE": random.randint(22, 72),
        "SEX": random.choice(["M", "F"]),
        "ARM": random.choice(ARMS),
        "RFSTDTC": rfstdtc.strftime("%Y-%m-%d"),
    })
dm_df = pd.DataFrame(dm_rows)

# 2. AE (Adverse Events)
AE_TERMS = [
    ("Headache", "Nervous system"),
    ("Nausea", "Gastrointestinal"),
    ("Fatigue", "General"),
    ("Dizziness", "Nervous system"),
    ("ALT Increased", "Investigations"),
    ("Rash", "Skin"),
]
ae_rows = []
ae_seq = 1
for _, sub in dm_df.iterrows():
    n_ae = np.random.poisson(2.2 if sub["SITEID"] == "SITE-103" else 0.7)
    rfstdtc = datetime.strptime(sub["RFSTDTC"], "%Y-%m-%d")
    for _ in range(n_ae):
        term, soc = random.choice(AE_TERMS)
        start = rfstdtc + timedelta(days=random.randint(1, 50))
        end = start + timedelta(days=random.randint(1, 14))
        sev = random.choices(["MILD", "MODERATE", "SEVERE"], weights=[0.6, 0.3, 0.1])[0]
        aeser = "Y" if sev == "SEVERE" and random.random() < 0.7 else "N"
        ae_rows.append({
            "STUDYID": STUDY_ID,
            "DOMAIN": "AE",
            "USUBJID": sub["USUBJID"],
            "AESEQ": ae_seq,
            "AETERM": term,
            "AEBODSYS": soc,
            "AESEV": sev,
            "AESER": aeser,
            "AESTDTC": start.strftime("%Y-%m-%d"),
            "AEENDTC": end.strftime("%Y-%m-%d"),
        })
        ae_seq += 1

ae_df = pd.DataFrame(ae_rows)

# Intentional anomalies in AE
inv_idx = ae_df.sample(6, random_state=1).index
ae_df.loc[inv_idx, "AEENDTC"] = (
    pd.to_datetime(ae_df.loc[inv_idx, "AESTDTC"]) - pd.to_timedelta(5, unit="D")
).dt.strftime("%Y-%m-%d")

ae_df.loc[ae_df.sample(8, random_state=2).index, "AESER"] = np.nan
ae_df.loc[ae_df.sample(5, random_state=3).index, "AESEV"] = np.nan

orphan_row = ae_df.iloc[0].copy()
orphan_row["USUBJID"] = f"{STUDY_ID}-SITE-999-999"
orphan_row["AESEQ"] = ae_seq + 1
ae_df = pd.concat([ae_df, pd.DataFrame([orphan_row])], ignore_index=True)

# 3. LB (Lab Results)
LAB_TESTS = {
    "ALT": (7, 56, "U/L"),
    "AST": (10, 40, "U/L"),
    "WBC": (4.0, 11.0, "10^9/L"),
    "HGB": (12.0, 17.5, "g/dL"),
}
lb_rows = []
for _, sub in dm_df.iterrows():
    rfstdtc = datetime.strptime(sub["RFSTDTC"], "%Y-%m-%d")
    for visit_num, day in [(1, 0), (2, 14), (3, 28)]:
        lbdtc = rfstdtc + timedelta(days=day + random.randint(-2, 2))
        for test, (lo, hi, unit) in LAB_TESTS.items():
            mean = (lo + hi) / 2
            std = (hi - lo) / 6
            val = round(float(np.random.normal(mean, std)), 2)
            lb_rows.append({
                "STUDYID": STUDY_ID,
                "DOMAIN": "LB",
                "USUBJID": sub["USUBJID"],
                "VISITNUM": visit_num,
                "LBTEST": test,
                "LBSTRESN": val,
                "LBSTRESU": unit,
                "LBSTNRLO": lo,
                "LBSTNRHI": hi,
                "LBDTC": lbdtc.strftime("%Y-%m-%d"),
            })
lb_df = pd.DataFrame(lb_rows)

out_idx = lb_df.sample(15, random_state=4).index
lb_df.loc[out_idx, "LBSTRESN"] = (
    lb_df.loc[out_idx, "LBSTNRHI"] * np.random.uniform(3.5, 6.0, size=len(out_idx))
).round(2)

# 4. VS (Vital Signs)
vs_rows = []
for _, sub in dm_df.iterrows():
    rfstdtc = datetime.strptime(sub["RFSTDTC"], "%Y-%m-%d")
    for visit_num, day in [(1, 0), (2, 14), (3, 28)]:
        shift = random.randint(10, 18) if (visit_num > 1 and random.random() < 0.05) else random.randint(-2, 2)
        vsdtc = rfstdtc + timedelta(days=day + shift)
        vs_rows.append({
            "STUDYID": STUDY_ID,
            "DOMAIN": "VS",
            "USUBJID": sub["USUBJID"],
            "VISITNUM": visit_num,
            "VSTEST": "SYSBP",
            "VSSTRESN": round(float(np.random.normal(122, 12)), 1),
            "VSDTC": vsdtc.strftime("%Y-%m-%d"),
        })
        vs_rows.append({
            "STUDYID": STUDY_ID,
            "DOMAIN": "VS",
            "USUBJID": sub["USUBJID"],
            "VISITNUM": visit_num,
            "VSTEST": "PULSE",
            "VSSTRESN": round(float(np.random.normal(74, 9)), 1),
            "VSDTC": vsdtc.strftime("%Y-%m-%d"),
        })
vs_df = pd.DataFrame(vs_rows)

dm_df.to_csv(os.path.join(DATA_DIR, "dm.csv"), index=False)
ae_df.to_csv(os.path.join(DATA_DIR, "ae.csv"), index=False)
lb_df.to_csv(os.path.join(DATA_DIR, "lb.csv"), index=False)
vs_df.to_csv(os.path.join(DATA_DIR, "vs.csv"), index=False)

print("Generated successfully in:", DATA_DIR)
print(f"  DM: {len(dm_df)} rows | AE: {len(ae_df)} rows | LB: {len(lb_df)} rows | VS: {len(vs_df)} rows")