#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DEFAULT_STUDENTS = DATA / "students.csv"


def norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[\.\,\'\"\(\)\[\]\{\}]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def read_csv(path: Path) -> List[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return list(r)


def load_roster(students_csv: Path) -> List[str]:
    rows = read_csv(students_csv)
    roster = []
    for r in rows:
        first = (r.get("first_name") or "").strip()
        last = (r.get("last_name") or "").strip()
        pref = (r.get("preferred_name") or "").strip()

        if pref and last:
            roster.append(f"{pref} {last}".strip())
        elif first and last:
            roster.append(f"{first} {last}".strip())
        elif first:
            roster.append(first)
        elif last:
            roster.append(last)

    # exact dedupe by normalized
    seen = set()
    uniq = []
    for name in roster:
        n = norm(name)
        if n and n not in seen:
            seen.add(n)
            uniq.append(name)
    return uniq


def best_match(name: str, roster: List[str]) -> Optional[Tuple[str, int]]:
    if not roster:
        return None
    hit = process.extractOne(name, roster, scorer=fuzz.WRatio)
    if not hit:
        return None
    cand, score, _ = hit
    return cand, int(score)


def cluster_extracted(names: List[str], threshold: int) -> List[List[str]]:
    """
    Greedy clustering by similarity against first element of each cluster.
    Helps identify duplicates/variants in extraction output.
    """
    clusters: List[List[str]] = []
    for n in names:
        placed = False
        for c in clusters:
            rep = c[0]
            if fuzz.WRatio(n, rep) >= threshold:
                c.append(n)
                placed = True
                break
        if not placed:
            clusters.append([n])

    # sort: biggest clusters first, then alphabetic
    clusters.sort(key=lambda c: (-len(c), c[0].lower()))
    return clusters


def main():
    ap = argparse.ArgumentParser(description="Compare extracted_names.csv to students.csv roster")
    ap.add_argument("--input", required=True, help="Path to extracted_names.csv (from photo pipeline)")
    ap.add_argument("--students", default=str(DEFAULT_STUDENTS), help="Path to data/students.csv")
    ap.add_argument("--expected", type=int, default=0, help="Expected names on image (optional)")
    ap.add_argument("--match_threshold", type=int, default=90, help="Roster match threshold (WRatio)")
    ap.add_argument("--dup_threshold", type=int, default=88, help="Duplicate/variant clustering threshold (WRatio)")
    args = ap.parse_args()

    input_csv = Path(args.input)
    students_csv = Path(args.students)

    if not input_csv.exists():
        raise FileNotFoundError(f"Missing input: {input_csv}")
    if not students_csv.exists():
        raise FileNotFoundError(f"Missing students file: {students_csv}")

    roster = load_roster(students_csv)

    rows = read_csv(input_csv)
    extracted_raw = [(r.get("raw_name") or "").strip() for r in rows]
    extracted = []
    seen = set()
    for n in extracted_raw:
        nn = norm(n)
        if nn and nn not in seen:
            seen.add(nn)
            extracted.append(n)

    # Roster matches
    matched: Dict[str, Tuple[str, int]] = {}   # extracted_name -> (roster_name, score)
    unmatched: List[str] = []
    roster_hits: Dict[str, List[str]] = {}     # roster_name -> [extracted variants]

    for n in extracted:
        bm = best_match(n, roster)
        if bm and bm[1] >= args.match_threshold:
            roster_name, score = bm
            matched[n] = (roster_name, score)
            roster_hits.setdefault(roster_name, []).append(n)
        else:
            unmatched.append(n)

    # Missing from roster (within this extracted set)
    roster_matched_set = set(roster_hits.keys())
    roster_missing = [r for r in roster if r not in roster_matched_set]

    # Duplicate/variant clusters among extracted
    clusters = cluster_extracted(extracted, threshold=args.dup_threshold)
    dup_clusters = [c for c in clusters if len(c) >= 2]

    # Report
    print("\n🧾 Extraction vs Roster Report")
    print(f"Input:     {input_csv}")
    print(f"Roster:    {students_csv}")
    print(f"Roster size: {len(roster)}")
    print(f"Extracted unique names: {len(extracted)}")
    if args.expected:
        diff = args.expected - len(extracted)
        print(f"Expected (you entered): {args.expected}  (diff vs extracted: {diff:+d})")

    print("\n✅ Roster matches")
    print(f"Matched extracted → roster (threshold {args.match_threshold}): {len(matched)}")
    print(f"Unique roster people matched: {len(roster_hits)}")

    # Show roster people with multiple extracted variants (good “duplicate detector”)
    multi = [(r, v) for r, v in roster_hits.items() if len(v) >= 2]
    if multi:
        print("\n⚠️  Multiple extracted variants mapped to the same roster person:")
        for roster_name, vars_ in sorted(multi, key=lambda x: (-len(x[1]), x[0].lower())):
            print(f"  - {roster_name}: {', '.join(vars_)}")

    print("\n❓ Unmatched extracted names (likely misspellings/junk/new students)")
    if unmatched:
        for n in unmatched:
            bm = best_match(n, roster)
            if bm:
                print(f"  - {n}  (best roster: {bm[0]} {bm[1]})")
            else:
                print(f"  - {n}")
    else:
        print("  (none)")

    print("\n🕳️  Roster names missing from this extraction")
    if roster_missing:
        # only show first 60 to keep readable
        for r in roster_missing[:60]:
            print(f"  - {r}")
        if len(roster_missing) > 60:
            print(f"  ... +{len(roster_missing)-60} more")
    else:
        print("  (none)")

    print("\n🧩 Likely duplicate / variant clusters within extracted")
    if dup_clusters:
        for c in dup_clusters[:25]:
            print(f"  - {c[0]}  ⇢  {', '.join(c[1:])}")
        if len(dup_clusters) > 25:
            print(f"  ... +{len(dup_clusters)-25} more clusters")
    else:
        print("  (none)")

    # True recall estimate vs expected
    if args.expected:
        # Use roster_hits count as “true people captured”
        captured_people = len(roster_hits)
        missed_people_est = max(0, args.expected - captured_people)
        print("\n📈 Recall estimate (using roster matches as truth)")
        print(f"Captured roster people: {captured_people}")
        print(f"Expected people:        {args.expected}")
        print(f"Estimated missed:       {missed_people_est} (plus any non-roster attendees)")

    print("\nDone.\n")


if __name__ == "__main__":
    main()
