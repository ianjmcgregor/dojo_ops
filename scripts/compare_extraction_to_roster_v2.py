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
    """
    Load roster display names from students.csv:
      preferred_name + last_name (if present), else first_name + last_name.
    De-dupe by normalized form.
    """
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
            roster.append(first.strip())
        elif last:
            roster.append(last.strip())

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


def unique_names_from_extracted(extracted_csv: Path) -> List[str]:
    rows = read_csv(extracted_csv)
    raw = [(r.get("raw_name") or "").strip() for r in rows]
    out = []
    seen = set()
    for n in raw:
        nn = norm(n)
        if nn and nn not in seen:
            seen.add(nn)
            out.append(n)
    return out


def cluster_names(names: List[str], threshold: int) -> List[List[str]]:
    """
    Greedy clustering by similarity against the first element of each cluster.
    Good enough for identifying obvious OCR variants.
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

    clusters.sort(key=lambda c: (-len(c), c[0].lower()))
    return clusters


def print_section(title: str) -> None:
    print("\n" + title)
    print("-" * len(title))


def main():
    ap = argparse.ArgumentParser(
        description="Compare extracted_names.csv to students.csv roster (v2: per-image report)"
    )
    ap.add_argument("--input", required=True, help="Path to extracted_names.csv (from photo pipeline)")
    ap.add_argument("--students", default=str(DEFAULT_STUDENTS), help="Path to data/students.csv")
    ap.add_argument("--expected", type=int, default=0, help="Expected names on image (optional)")
    ap.add_argument("--strong", type=int, default=90, help="Strong match threshold (default 90)")
    ap.add_argument("--near", type=int, default=80, help="Near match threshold (default 80)")
    ap.add_argument("--weak_cluster", type=int, default=86, help="Clustering threshold for weak-only variants (default 86)")
    args = ap.parse_args()

    input_csv = Path(args.input)
    students_csv = Path(args.students)

    if not input_csv.exists():
        raise FileNotFoundError(f"Missing input: {input_csv}")
    if not students_csv.exists():
        raise FileNotFoundError(f"Missing students file: {students_csv}")

    roster = load_roster(students_csv)
    extracted = unique_names_from_extracted(input_csv)

    # Score every extracted name against roster
    scored: List[dict] = []
    for n in extracted:
        bm = best_match(n, roster)
        if bm:
            scored.append({"extracted": n, "best": bm[0], "score": bm[1]})
        else:
            scored.append({"extracted": n, "best": "", "score": 0})

    # Buckets
    strong = [x for x in scored if x["score"] >= args.strong]
    near = [x for x in scored if args.near <= x["score"] < args.strong]
    weak = [x for x in scored if x["score"] < args.near]

    # "Captured people" estimate: unique roster names among strong+near
    captured_map: Dict[str, List[str]] = {}
    for x in (strong + near):
        captured_map.setdefault(x["best"], []).append(x["extracted"])

    captured_people = len(captured_map)

    # Likely missed vs expected
    likely_missed = None
    if args.expected:
        likely_missed = max(0, args.expected - captured_people)

    # Variants mapped to same roster person (useful duplicate detector)
    multi_variants = {k: v for k, v in captured_map.items() if len(v) >= 2}

    # Weak-only variant clustering (to spot Dahbion/Dahken/Dailhen style groups)
    weak_names = [x["extracted"] for x in weak]
    weak_clusters = [c for c in cluster_names(weak_names, threshold=args.weak_cluster) if len(c) >= 2]

    # Print report
    print("\n🧾 Extraction vs Roster Report (v2)")
    print(f"Input:   {input_csv}")
    print(f"Roster:  {students_csv}")
    print(f"Roster size: {len(roster)}")
    print(f"Extracted unique names: {len(extracted)}")
    if args.expected:
        diff = args.expected - len(extracted)
        print(f"Expected (you entered): {args.expected}  (diff vs extracted: {diff:+d})")

    print_section("Summary")
    print(f"Strong matches (>= {args.strong}): {len(strong)}")
    print(f"Near matches   ({args.near}-{args.strong-1}): {len(near)}")
    print(f"Weak matches   (< {args.near}): {len(weak)}")
    print(f"Captured roster people (strong+near unique): {captured_people}")
    if likely_missed is not None:
        print(f"Likely missed vs expected (using captured roster people): {likely_missed}")
        print("  (Note: if non-roster visitors attended, 'missed' may be overestimated.)")

    # Table of all extracted → best roster
    print_section("Extracted → Best roster match")
    # Sort by score desc then name
    scored_sorted = sorted(scored, key=lambda x: (-x["score"], x["extracted"].lower()))
    for x in scored_sorted:
        tag = "STRONG" if x["score"] >= args.strong else ("NEAR" if x["score"] >= args.near else "WEAK")
        best = x["best"] if x["best"] else "(none)"
        print(f"[{tag:6}] {x['extracted']:<25} → {best:<25} ({x['score']})")

    # Multi-variant mapping
    if multi_variants:
        print_section("⚠ Multiple extracted variants mapped to the same roster person")
        for roster_name, vars_ in sorted(multi_variants.items(), key=lambda kv: (-len(kv[1]), kv[0].lower())):
            print(f"- {roster_name}: {', '.join(vars_)}")

    # Weak suggestions (top 3 candidates) to help decide quickly
    if weak:
        print_section("Weak/unmatched extracted names (top suggestions)")
        for x in sorted(weak, key=lambda a: (-a["score"], a["extracted"].lower())):
            # Show top 3 suggestions to help human decide
            suggestions = process.extract(x["extracted"], roster, scorer=fuzz.WRatio, limit=3)
            sug_txt = ", ".join([f"{s[0]}({int(s[1])})" for s in suggestions]) if suggestions else "(none)"
            print(f"- {x['extracted']}: {sug_txt}")

    # Weak clusters
    if weak_clusters:
        print_section("Likely OCR variant clusters among weak names")
        for c in weak_clusters:
            print(f"- {c[0]} ⇢ {', '.join(c[1:])}")

    print("\nDone.\n")


if __name__ == "__main__":
    main()
