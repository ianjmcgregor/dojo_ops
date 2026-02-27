#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from datetime import datetime, date, timedelta
import pandas as pd

ROOT = Path(".")
DATA = ROOT / "data"
OUT = ROOT / "output" / "reports"

PATH_STUDENTS = DATA / "students.csv"
PATH_ATTENDANCE = DATA / "attendance.csv"

def parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=None, help="Report date YYYY-MM-DD (default: today)")
    ap.add_argument("--weeks", type=int, default=4, help="Rolling window weeks (default: 4)")
    ap.add_argument("--inactive", action="store_true", help="Include inactive students (default: exclude)")
    args = ap.parse_args()

    asof = parse_date(args.asof) if args.asof else date.today()
    rolling_days = args.weeks * 7

    students = pd.read_csv(PATH_STUDENTS, dtype=str).fillna("")
    att = pd.read_csv(PATH_ATTENDANCE, dtype=str).fillna("")

    # Parse attendance dates
    att["date_dt"] = pd.to_datetime(att.get("date", ""), errors="coerce")

    # Students only (pending excluded)
    att_students = att[att.get("person_type","").str.lower().eq("student")].copy()

    # ---- Weekly window (Mon..Sun of asof week)
    week_start = asof - timedelta(days=asof.weekday())  # Monday
    week_end_excl = week_start + timedelta(days=7)

    week_mask = (att_students["date_dt"] >= pd.Timestamp(week_start)) & (att_students["date_dt"] < pd.Timestamp(week_end_excl))
    att_week = att_students.loc[week_mask].copy()

    if len(att_week) == 0:
        weekly_summary = pd.DataFrame(columns=["week_start","week_end","dojo_id","class_type","attendance_count","unique_students"])
    else:
        grp = att_week.groupby(["dojo_id","class_type"], dropna=False)
        weekly_summary = grp.agg(
            attendance_count=("person_id","count"),
            unique_students=("person_id","nunique")
        ).reset_index()
        weekly_summary.insert(0, "week_end", str(week_end_excl - timedelta(days=1)))
        weekly_summary.insert(0, "week_start", str(week_start))

    # ---- Rolling window
    rolling_start = asof - timedelta(days=rolling_days)
    roll_mask = (att_students["date_dt"] >= pd.Timestamp(rolling_start)) & (att_students["date_dt"] <= pd.Timestamp(asof))
    att_roll = att_students.loc[roll_mask].copy()

    # Rolling counts per student
    roll_counts = (
        att_roll.groupby("person_id")["date_dt"]
        .count()
        .reset_index()
        .rename(columns={"person_id":"student_id", "date_dt":"attendances_last_window"})
    )

    # Last attended (all time)
    last_att = (
        att_students.groupby("person_id")["date_dt"]
        .max()
        .reset_index()
        .rename(columns={"person_id":"student_id"})
    )
    last_att["last_attended_date"] = last_att["date_dt"].dt.strftime("%Y-%m-%d")
    last_att = last_att.drop(columns=["date_dt"])

    # Roster display name
    roster = students.copy()
    roster["display_name"] = (roster.get("preferred_name","") + " " + roster.get("last_name","")).str.strip()
    roster.loc[roster["display_name"].eq(""), "display_name"] = (roster.get("first_name","") + " " + roster.get("last_name","")).str.strip()

    # Filter active unless requested
    if not args.inactive and "active" in roster.columns:
        roster = roster[roster["active"].astype(str).str.upper().isin(["Y","YES","TRUE","1"])].copy()

    out_students = roster[["student_id","display_name","home_dojo_id","active","status"]].copy()

    out_students = out_students.merge(roll_counts, on="student_id", how="left")
    out_students["attendances_last_window"] = out_students["attendances_last_window"].fillna(0).astype(int)

    out_students = out_students.merge(last_att, on="student_id", how="left")

    # Flags
    def flag_row(r):
        lad = r.get("last_attended_date","")
        if not isinstance(lad, str) or not lad.strip():
            return "never_attended"
        try:
            d = parse_date(lad)
        except Exception:
            return "bad_date"
        if (asof - d).days >= 14:
            return "no_attendance_14d"
        return ""

    out_students["flag"] = out_students.apply(flag_row, axis=1)
    out_students.insert(0, "asof", str(asof))
    out_students.insert(1, "window_start", str(rolling_start))
    out_students.insert(2, "window_days", rolling_days)

    # ---- Write outputs
    out_dir = OUT / str(asof.year) / "weekly"
    ensure_dir(out_dir)

    stamp = asof.strftime("%Y%m%d")
    weekly_path = out_dir / f"weekly_dojo_summary_{stamp}.csv"
    rolling_path = out_dir / f"student_rolling_{args.weeks}w_summary_{stamp}.csv"

    weekly_summary.to_csv(weekly_path, index=False)
    out_students.to_csv(rolling_path, index=False)

    print("✅ Reports generated")
    print(f"  Weekly dojo summary:      {weekly_path}")
    print(f"  Rolling student summary:  {rolling_path}")

if __name__ == "__main__":
    main()

