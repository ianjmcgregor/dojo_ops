#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path
from datetime import datetime

ROOT = Path(".")
DATA = ROOT / "data"
PRIVATE = ROOT / "private"

IN_FILE = DATA / "students.csv"

# Outputs
OUT_OPS = DATA / "students.csv"                  # overwrite with operational-only
OUT_PRIV = PRIVATE / "contacts_private.csv"      # create/update private file

# Backups
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
BACKUP_DIR = DATA / "_backups"
BACKUP_DIR.mkdir(parents=True, exist_ok=True)
BACKUP_ORIG = BACKUP_DIR / f"students_full_{ts}.csv"

# Columns to keep operational (DOB intentionally kept as requested)
OPS_COLS = [
    "student_id","first_name","last_name","preferred_name","dob",
    "home_dojo_id","active","status","group",
    "start_date","current_grade",
    "created_at","updated_at","notes"
]

# Columns to move to private
PRIVATE_COLS = [
    "student_id",
    "gender","email","phone_mobile","phone_alt",
    "address_line1","address_line2","suburb","state","postcode",
    "emergency_contact_name","emergency_contact_phone",
    "medical_notes","dietary_notes",
    "consents_photo","consents_medical",
    "guardian_name","guardian_contact"
]

def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return r.fieldnames or [], list(r)

def write_csv(path: Path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})

def main():
    if not IN_FILE.exists():
        raise FileNotFoundError(f"Missing {IN_FILE}")

    headers, rows = read_csv(IN_FILE)

    # Backup original full file
    write_csv(BACKUP_ORIG, headers, rows)

    # Validate column existence and warn if missing
    missing_ops = [c for c in OPS_COLS if c not in headers]
    missing_priv = [c for c in PRIVATE_COLS if c not in headers]
    if missing_ops:
        print(f"WARNING: operational columns missing from input and will be blank: {missing_ops}")
    if missing_priv:
        print(f"WARNING: private columns missing from input and will be blank: {missing_priv}")

    # Build operational + private row sets
    ops_rows = []
    priv_rows = []
    for r in rows:
        ops_rows.append({c: r.get(c, "") for c in OPS_COLS})
        priv_rows.append({c: r.get(c, "") for c in PRIVATE_COLS})

    # Write outputs
    write_csv(OUT_OPS, OPS_COLS, ops_rows)
    write_csv(OUT_PRIV, PRIVATE_COLS, priv_rows)

    print("Split complete ✅")
    print(f"Backup (full original): {BACKUP_ORIG}")
    print(f"Operational students.csv: {OUT_OPS}  ({len(ops_rows)} rows)")
    print(f"Private contacts file:   {OUT_PRIV} ({len(priv_rows)} rows)")
    print("")
    print("Next: encrypt dojo_ops/private/ when convenient (VeraCrypt/gocryptfs).")

if __name__ == "__main__":
    main()
