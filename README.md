# Clinical Trial Data Anomaly & Signal Detection (Power BI + Python)

Portfolio-grade QC and signal detection workflow for SDTM clinical trial datasets (**DM, AE, LB, VS**), exporting flagged records to `discrepancy_log.csv` and visualizing them in Power BI.

## Overview
- **Total Flagged Issues:** 60 (`Open` status)
- **Severity Breakdown:** Critical (14), Major (25), Minor (21)
- **Validation Logic:**
  - SQL-style checks: Date Inversions, Missing Safety Fields, Orphan Records
  - Statistical checks: Lab Outliers (IQR)
  - Protocol checks: Visit Window Deviations

## Dashboard (`dashboard/clinical_qc_dashboard.pbix`)
- **KPI Cards:** Total Issues (60), Critical Issues (14), Major Issues (25), Open Queries (60)
- **Visuals:**
  - Stacked Bar Chart: Issues by `CHECK_TYPE` and `SEVERITY`
  - Column Chart: Issues by `SITEID`
  - Slicers: `SITEID`, `DOMAIN`, `SEVERITY`, `STATUS`
  - Detail Table: Row-level audit log (`ISSUE_ID`, `USUBJID`, `SITEID`, `DOMAIN`, `CHECK_TYPE`, `SEVERITY`, `DETAIL`, `STATUS`)

## Project Structure
```text
clinical-trial-qc/
├── data/
│   └── discrepancy_log.csv
├── dashboard/
│   └── clinical_qc_dashboard.pbix
└── README.md