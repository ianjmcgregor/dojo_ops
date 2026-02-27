#!/usr/bin/env python3
"""
Dojo Ops - Attendance Ingestion Core (v1)

Run from dojo_ops root:
  python scripts/ingest_attendance_core.py --input imports/attendance_manual/extracted_names_template.csv

Input CSV columns:
  date, dojo_id, raw_name, class_type, source_import_id, source_ref

Core rules:
- Attendance stores IDs only (ST-### or PND-####).
- Unknown/ambiguous names create/reuse PND-#### entries in pending_students.csv.
- Aliases are applied before marking unknown (name_aliases.csv).
- No fuzzy matching yet (deterministic v1).
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(".")
DATA = ROOT / "data"

PATH_STUDENTS = DATA / "students.csv"
PATH_ALIASES = DATA / "name_aliases.csv"
PATH_ATTENDANCE = DATA / "attendance.csv"
PATH_PENDING = DATA / "pending_students.csv"
PATH_IMPORTS_LOG = DATA / "imports_log.csv"
PATH_EXCEPTIONS = DATA / "attendance_exceptions.csv"


# ----------------- CSV helpers -----------------

def read_csv(path: Path) -> Tuple[List[str], List[dict]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return (r.fieldnames or []), list(r)

def write_csv(path: Path, fieldnames: List[str], rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})

def append_csv(path: Path, fieldnames: List[str], rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    mode = "a" if exists else "w"
    with path.open(mode, newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})

def norm_name(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[\.\,\'\"\(\)\[\]\{\}]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s

def attendance_key(row: dict) -> tuple:
    return (
        (row.get("date") or "").strip(),
        (row.get("dojo_id") or "").strip(),
        (row.get("person_id") or "").strip(),
    )


def load_existing_attendance_keys() -> set[tuple]:
    if not PATH_ATTENDANCE.exists():
        return set()
    _, rows = read_csv(PATH_ATTENDANCE)
    return {attendance_key(r) for r in rows if (r.get("date") and r.get("dojo_id") and r.get("person_id"))}


# ----------------- Data loading -----------------

def load_students() -> Dict[str, str]:
    """
    Returns mapping: normalized "first last" -> student_id
    Also adds mapping for preferred_name + last_name (if present).
    """
    headers, rows = read_csv(PATH_STUDENTS)
    required = {"student_id", "first_name", "last_name"}
    missing = required - set(headers)
    if missing:
        raise ValueError(f"{PATH_STUDENTS} missing required columns: {sorted(missing)}")

    name_to_id: Dict[str, str] = {}

    for r in rows:
        sid = (r.get("student_id") or "").strip()
        first = (r.get("first_name") or "").strip()
        last = (r.get("last_name") or "").strip()
        pref = (r.get("preferred_name") or "").strip()

        if not sid:
            continue

        full = norm_name(f"{first} {last}".strip())
        if full:
            name_to_id[full] = sid

        # preferred name mapping (if present)
        if pref and last:
            alt = norm_name(f"{pref} {last}".strip())
            if alt and alt not in name_to_id:
                name_to_id[alt] = sid

    return name_to_id

def load_aliases() -> Dict[str, dict]:
    """
    name_aliases.csv columns:
      raw_name, normalized_name, student_id, confidence, notes
    Keys are normalized raw_name.
    """
    if not PATH_ALIASES.exists():
        return {}

    headers, rows = read_csv(PATH_ALIASES)
    if "raw_name" not in headers:
        return {}

    aliases: Dict[str, dict] = {}
    for r in rows:
        raw = norm_name(r.get("raw_name", ""))
        if not raw:
            continue
        aliases[raw] = {
            "student_id": (r.get("student_id") or "").strip(),
            "normalized_name": norm_name(r.get("normalized_name") or ""),
            "notes": (r.get("notes") or "").strip(),
        }
    return aliases

# ----------------- Pending handling -----------------

PENDING_FIELDS = [
    "pending_id","first_seen_date","last_seen_date","dojo_id",
    "raw_name","normalized_name","match_candidates","status",
    "resolved_student_id","notes"
]

def load_pending() -> List[dict]:
    if not PATH_PENDING.exists():
        return []
    _, rows = read_csv(PATH_PENDING)
    return rows

def next_pending_id(pending_rows: List[dict]) -> str:
    max_n = 0
    for r in pending_rows:
        pid = (r.get("pending_id") or "").strip()
        m = re.match(r"PND-(\d{4})$", pid)
        if m:
            max_n = max(max_n, int(m.group(1)))
    return f"PND-{max_n+1:04d}"

def find_pending(pending_rows: List[dict], dojo_id: str, normalized_name: str) -> Optional[dict]:
    dojo_id = (dojo_id or "").strip()
    normalized_name = norm_name(normalized_name)
    for r in pending_rows:
        if (r.get("dojo_id","").strip() == dojo_id) and (norm_name(r.get("normalized_name","")) == normalized_name):
            return r
    return None


# ----------------- Outputs -----------------

ATTENDANCE_FIELDS = ["date","dojo_id","class_type","person_type","person_id","duty","source_import_id","notes"]
EXCEPTION_FIELDS  = ["source_import_id","date","dojo_id","raw_name","normalized_name","reason","suggested_matches"]
IMPORT_LOG_FIELDS = [
    "source_import_id","import_timestamp","dojo_id","date",
    "input_type","input_path","records_added","exceptions_count","pending_created","notes"
]

def resolve_student_id(raw_name: str, name_to_id: Dict[str,str], aliases: Dict[str,dict]) -> Tuple[Optional[str], str, str]:
    """
    Returns: (student_id or None, normalized_name_used, reason)
    """
    raw_norm = norm_name(raw_name)

    # direct match
    if raw_norm in name_to_id:
        return name_to_id[raw_norm], raw_norm, "direct"

    # alias match
    if raw_norm in aliases:
        a = aliases[raw_norm]
        if a.get("student_id"):
            return a["student_id"], raw_norm, "alias_student_id"
        if a.get("normalized_name") and a["normalized_name"] in name_to_id:
            return name_to_id[a["normalized_name"]], a["normalized_name"], "alias_normalized_name"

    return None, raw_norm, "unresolved"


# ----------------- Main ingestion -----------------

def ingest(input_csv: Path) -> None:
    in_headers, in_rows = read_csv(input_csv)
    needed = {"date","dojo_id","raw_name","source_import_id"}
    missing = needed - set(in_headers)
    if missing:
        raise ValueError(f"{input_csv} missing required columns: {sorted(missing)}")

    name_to_id = load_students()
    aliases = load_aliases()
    pending = load_pending()
    
    existing_keys = load_existing_attendance_keys()
    skipped_duplicates_total = 0

    attendance_out: List[dict] = []
    exceptions_out: List[dict] = []

    # log grouped by (import_id, dojo, date)
    group_stats: Dict[Tuple[str,str,str], dict] = {}

    pending_created_total = 0

    for r in in_rows:
        date = (r.get("date") or "").strip()
        dojo_id = (r.get("dojo_id") or "").strip()
        raw_name = (r.get("raw_name") or "").strip()
        class_type = (r.get("class_type") or "").strip()
        source_import_id = (r.get("source_import_id") or "").strip()
        source_ref = (r.get("source_ref") or "").strip()

        if not (date and dojo_id and raw_name and source_import_id):
            continue

        gk = (source_import_id, dojo_id, date)
        group_stats.setdefault(gk, {"added":0, "exceptions":0, "pending":0})

        sid, normalized_used, reason = resolve_student_id(raw_name, name_to_id, aliases)

        if sid:
            candidate = {
                "date": date,
                "dojo_id": dojo_id,
                "class_type": class_type,
                "person_type": "student",
                "person_id": sid,
                "duty": "",
                "source_import_id": source_import_id,
                "notes": f"src={source_ref}" if source_ref else ""
            }

            k = attendance_key(candidate)

            if k in existing_keys:
                skipped_duplicates_total += 1
                continue  # skip duplicate completely

            existing_keys.add(k)
            attendance_out.append(candidate)
            group_stats[gk]["added"] += 1
            continue


        # unresolved -> pending
        existing = find_pending(pending, dojo_id, normalized_used)
        if existing:
            pid = (existing.get("pending_id") or "").strip()
            existing["last_seen_date"] = date
        else:
            pid = next_pending_id(pending)
            pending.append({
                "pending_id": pid,
                "first_seen_date": date,
                "last_seen_date": date,
                "dojo_id": dojo_id,
                "raw_name": raw_name,
                "normalized_name": normalized_used,
                "match_candidates": "",
                "status": "new",
                "resolved_student_id": "",
                "notes": ""
            })
            pending_created_total += 1
            group_stats[gk]["pending"] += 1

        candidate = {
            "date": date,
            "dojo_id": dojo_id,
            "class_type": class_type,
            "person_type": "pending",
            "person_id": pid,
            "duty": "",
            "source_import_id": source_import_id,
            "notes": f"raw={raw_name}" + (f";src={source_ref}" if source_ref else "")
        }

        k = attendance_key(candidate)
        if k in existing_keys:
            skipped_duplicates_total += 1
            continue  # Skip attendance + skip exception

        existing_keys.add(k)
        attendance_out.append(candidate)
        group_stats[gk]["added"] += 1

        exceptions_out.append({
            "source_import_id": source_import_id,
            "date": date,
            "dojo_id": dojo_id,
            "raw_name": raw_name,
            "normalized_name": normalized_used,
            "reason": "unresolved_name",
            "suggested_matches": ""
        })
        group_stats[gk]["exceptions"] += 1


    # write outputs
    append_csv(PATH_ATTENDANCE, ATTENDANCE_FIELDS, attendance_out)
    write_csv(PATH_PENDING, PENDING_FIELDS, pending)
    append_csv(PATH_EXCEPTIONS, EXCEPTION_FIELDS, exceptions_out)

    # import logs
    ts = datetime.now().isoformat(timespec="seconds")
    log_rows: List[dict] = []
    for (imp_id, dojo_id, date), st in group_stats.items():
        log_rows.append({
            "source_import_id": imp_id,
            "import_timestamp": ts,
            "dojo_id": dojo_id,
            "date": date,
            "input_type": "manual",
            "input_path": str(input_csv),
            "records_added": st["added"],
            "exceptions_count": st["exceptions"],
            "pending_created": st["pending"],
            "notes": ""
        })
    append_csv(PATH_IMPORTS_LOG, IMPORT_LOG_FIELDS, log_rows)

    print("✅ Ingestion complete")
    print(f"  appended attendance: {len(attendance_out)} rows -> {PATH_ATTENDANCE}")
    print(f"  appended exceptions: {len(exceptions_out)} rows -> {PATH_EXCEPTIONS}")
    print(f"  pending created:     {pending_created_total} (pending rewritten) -> {PATH_PENDING}")
    print(f"  imports log entries: {len(log_rows)} -> {PATH_IMPORTS_LOG}")
    print(f"  skipped duplicates:   {skipped_duplicates_total}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV of extracted names (manual or photo output)")
    args = ap.parse_args()
    ingest(Path(args.input))

if __name__ == "__main__":
    main()

