# dojo_ops (Dojo Operations System)

Scripts + folder structure for attendance ingestion (manual + AI photo extraction), roster reconciliation, and reporting.

## What’s included
- `scripts/` core python scripts
- `data/*.example.csv` templates (NO private data)
- `imports/` folder structure (kept empty)

## What’s NOT included
Private operational data is intentionally excluded:
- `data/*.csv` (real roster/attendance/pending files)
- `imports/` images and extracted CSVs
- `.env` API keys

## Setup (Ubuntu)
### 1) Clone
```bash
git clone <YOUR_REPO_URL>
cd dojo_ops
