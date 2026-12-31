import os
import sqlite3
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

dm = pd.read_csv(os.path.join(DATA_DIR, "dm.csv"))
ae = pd.read_csv(os.path.join(DATA_DIR, "ae.csv"))
lb = pd.read_csv(os.path.join(DATA_DIR, "lb.csv"))
vs = pd.read_csv(os.path.join(DATA_DIR, "vs.csv"))

# Load into in-memory SQLite for SQL edit checks
conn = sqlite3.connect(":memory:")
dm.to_sql("dm", conn, index=False, if_exists="replace")
ae.to_sql("ae", conn, index=False, if_exists="replace")
lb.to_sql("lb", conn, index=False, if_exists="replace")
vs.to_sql("vs", conn, index=False, if_exists="replace")

issues = []

# 1. Orphan AE subjects (not in DM)
orphan_ae = pd.read_sql_query("""
    SELECT a.USUBJID, a.AESEQ, a.AETERM
    FROM ae a
    LEFT JOIN dm d ON a.USUBJID = d.USUBJID
    WHERE d.USUBJID IS NULL
""", conn)
for _, r in orphan_ae.iterrows():
    issues.append({
        "USUBJID": r["USUBJID"],
        "SITEID": "UNKNOWN",
        "DOMAIN": "AE",
        "CHECK_TYPE": "Orphan Record",
        "SEVERITY": "Critical",
        "DETAIL": f"AESEQ {r['AESEQ']} ({r['AETERM']}) not found in DM",
    })

# 2. AE Date Inversion (AEENDTC < AESTDTC)
date_inv = pd.read_sql_query("""
    SELECT a.USUBJID, d.SITEID, a.AESEQ, a.AETERM, a.AESTDTC, a.AEENDTC
    FROM ae a
    LEFT JOIN dm d ON a.USUBJID = d.USUBJID
    WHERE a.AEENDTC IS NOT NULL AND a.AESTDTC IS NOT NULL AND a.AEENDTC < a.AESTDTC
""", conn)
for _, r in date_inv.iterrows():
    issues.append({
        "USUBJID": r["USUBJID"],
        "SITEID": r["SITEID"] or "UNKNOWN",
        "DOMAIN": "AE",
        "CHECK_TYPE": "Date Inversion",
        "SEVERITY": "Major",
        "DETAIL": f"AEENDTC ({r['AEENDTC']}) < AESTDTC ({r['AESTDTC']}) for {r['AETERM']}",
    })

# 3. Missing Critical Safety Fields (AESER / AESEV)
missing_ae = pd.read_sql_query("""
    SELECT a.USUBJID, d.SITEID, a.AESEQ, a.AETERM, a.AESER, a.AESEV
    FROM ae a
    LEFT JOIN dm d ON a.USUBJID = d.USUBJID
    WHERE a.AESER IS NULL OR TRIM(a.AESER) = '' OR a.AESEV IS NULL OR TRIM(a.AESEV) = ''
""", conn)
for _, r in missing_ae.iterrows():
    issues.append({
        "USUBJID": r["USUBJID"],
        "SITEID": r["SITEID"] or "UNKNOWN",
        "DOMAIN": "AE",
        "CHECK_TYPE": "Missing Safety Field",
        "SEVERITY": "Critical",
        "DETAIL": f"AESEQ {r['AESEQ']} ({r['AETERM']}): AESER={r['AESER']}, AESEV={r['AESEV']}",
    })

# 4. Lab Outliers (IQR per LBTEST)
lb_merged = lb.merge(dm[["USUBJID", "SITEID"]], on="USUBJID", how="left")
for test, grp in lb_merged.groupby("LBTEST"):
    q1, q3 = grp["LBSTRESN"].quantile([0.25, 0.75])
    iqr = q3 - q1
    hi_cut = q3 + 1.5 * iqr
    flagged = grp[grp["LBSTRESN"] > hi_cut]
    for _, r in flagged.iterrows():
        issues.append({
            "USUBJID": r["USUBJID"],
            "SITEID": r["SITEID"] or "UNKNOWN",
            "DOMAIN": "LB",
            "CHECK_TYPE": "Lab Outlier (IQR)",
            "SEVERITY": "Major",
            "DETAIL": f"{test}={r['LBSTRESN']} {r['LBSTRESU']} (Ref max {r['LBSTNRHI']}, Visit {r['VISITNUM']})",
        })

# 5. Vital Signs Visit-Window Deviation (expected Visit 1=0, 2=14, 3=28 +/- 5 days)
vs_merged = vs.merge(dm[["USUBJID", "SITEID", "RFSTDTC"]], on="USUBJID", how="left")
vs_merged["days_from_ref"] = (
    pd.to_datetime(vs_merged["VSDTC"]) - pd.to_datetime(vs_merged["RFSTDTC"])
).dt.days
expected_day = {1: 0, 2: 14, 3: 28}
vs_merged["expected"] = vs_merged["VISITNUM"].map(expected_day)
vs_dev = vs_merged[(vs_merged["days_from_ref"] - vs_merged["expected"]).abs() > 5]
for _, r in vs_dev.drop_duplicates(subset=["USUBJID", "VISITNUM"]).iterrows():
    issues.append({
        "USUBJID": r["USUBJID"],
        "SITEID": r["SITEID"] or "UNKNOWN",
        "DOMAIN": "VS",
        "CHECK_TYPE": "Visit Window Deviation",
        "SEVERITY": "Minor",
        "DETAIL": f"Visit {r['VISITNUM']} at Day {r['days_from_ref']} (expected ~Day {r['expected']})",
    })

# 6. Site-level AE Safety Signal (Z-score on AE per subject by site)
ae_site = ae.merge(dm[["USUBJID", "SITEID"]], on="USUBJID", how="inner")
site_counts = ae_site.groupby("SITEID").size().reindex(dm["SITEID"].unique(), fill_value=0)
site_subjects = dm.groupby("SITEID")["USUBJID"].nunique()
ae_rate = site_counts / site_subjects
mean_rate, std_rate = ae_rate.mean(), ae_rate.std()
if std_rate > 0:
    z_scores = (ae_rate - mean_rate) / std_rate
    for site_id, z in z_scores[z_scores > 1.5].items():
        issues.append({
            "USUBJID": "SITE-LEVEL",
            "SITEID": site_id,
            "DOMAIN": "AE",
            "CHECK_TYPE": "Site AE Signal",
            "SEVERITY": "Critical",
            "DETAIL": f"AE rate {ae_rate[site_id]:.2f}/subj vs mean {mean_rate:.2f} (Z={z:.2f})",
        })

log_df = pd.DataFrame(issues)
log_df.insert(0, "ISSUE_ID", [f"QC-{i+1:04d}" for i in range(len(log_df))])
log_df["STATUS"] = "Open"

out_path = os.path.join(DATA_DIR, "discrepancy_log.csv")
log_df.to_csv(out_path, index=False)

print("Saved:", out_path)
print("Total issues:", len(log_df))
print(log_df.groupby(["DOMAIN", "CHECK_TYPE", "SEVERITY"]).size())
conn.close()