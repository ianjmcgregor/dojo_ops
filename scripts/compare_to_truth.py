#!/usr/bin/env python3
"""
Compare extracted attendance names to a ground-truth list.

Purpose
- Measure OCR/extraction quality per image/session using a human "truth" list.
- Produce precision/recall style metrics and a helpful reconciliation report.

Assumptions
- You keep a truth file at: dojo_ops/imports/truth.txt   (default)
  One expected attendee name per line. Blank lines and lines starting with # are ignored.

- You compare against an extracted CSV like:
  dojo_ops/imports/attendance_photos/<IMPORT_ID>/extracted_names.csv
  (the same format produced by extract_names_from_photos_ai.py)

Usage examples
  python scripts/compare_to_truth.py \
    --input imports/attendance_photos/IMP-20260226-194112/extracted_names.csv

  python scripts/compare_to_truth.py \
    --input imports/attendance_photos/IMP-20260226-194112/extracted_names.csv \
    --truth imports/truth.txt \
    --match_threshold 88

Notes
- Matching is fuzzy (RapidFuzz WRatio). Tune --match_threshold.
- This does NOT require students.csv. It's image-ground-truth based.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRUTH = ROOT / "imports" / "truth.txt"


def norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[\.\,\'\"\(\)\[\]\{\}]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def read_truth_lines(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Truth file not found: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    out: List[str] = []
    seen = set()
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        n = norm(line)
        if n and n not in seen:
            seen.add(n)
            out.append(line)
    return out


def read_extracted_names(csv_path: Path) -> List[str]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        if not r.fieldnames or "raw_name" not in r.fieldnames:
            raise ValueError(f"{csv_path} must contain a 'raw_name' column")
        names = [(row.get("raw_name") or "").strip() for row in r]
    out: List[str] = []
    seen = set()
    for name in names:
        n = norm(name)
        if n and n not in seen:
            seen.add(n)
            out.append(name)
    return out


def best_match(name: str, candidates: List[str]) -> Optional[Tuple[str, int]]:
    if not candidates:
        return None
    hit = process.extractOne(name, candidates, scorer=fuzz.WRatio)
    if not hit:
        return None
    cand, score, _ = hit
    return cand, int(score)


def print_section(title: str) -> None:
    print("\n" + title)
    print("-" * len(title))


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare extracted_names.csv to imports/truth.txt (ground truth)")
    ap.add_argument("--input", required=True, help="Path to extracted_names.csv")
    ap.add_argument("--truth", default=str(DEFAULT_TRUTH), help="Path to truth.txt (default imports/truth.txt)")
    ap.add_argument("--match_threshold", type=int, default=88, help="Fuzzy match threshold (default 88)")
    ap.add_argument("--show_pairs", action="store_true", help="Show all matched pairs")
    ap.add_argument("--show_top3_for_misses", action="store_true", help="For missed truth names, show top3 extracted suggestions")
    args = ap.parse_args()

    input_csv = Path(args.input)
    truth_path = Path(args.truth)

    truth = read_truth_lines(truth_path)
    extracted = read_extracted_names(input_csv)

    # Match extracted -> truth (one-to-one greedy by best score)
    truth_remaining = truth[:]
    matched_pairs: List[Tuple[str, str, int]] = []   # (truth_name, extracted_name, score)
    extracted_unmatched: List[str] = []

    for ex in extracted:
        bm = best_match(ex, truth_remaining)
        if bm and bm[1] >= args.match_threshold:
            truth_name, score = bm[0], bm[1]
            matched_pairs.append((truth_name, ex, score))
            # remove to enforce 1-to-1
            truth_remaining = [t for t in truth_remaining if t != truth_name]
        else:
            extracted_unmatched.append(ex)

    truth_unmatched = truth_remaining

    tp = len(matched_pairs)
    fp = len(extracted_unmatched)
    fn = len(truth_unmatched)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    print("\n🧾 Compare to Truth Report")
    print(f"Input: {input_csv}")
    print(f"Truth: {truth_path}")
    print(f"Threshold: {args.match_threshold}")
    print(f"Truth count: {len(truth)}")
    print(f"Extracted unique count: {len(extracted)}")

    print_section("Metrics")
    print(f"True Positives (matched): {tp}")
    print(f"False Positives (extra extracted): {fp}")
    print(f"False Negatives (missed truth): {fn}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1 score:  {f1:.3f}")

    if args.show_pairs:
        print_section("Matched pairs (truth ⇄ extracted)")
        for truth_name, ex, score in sorted(matched_pairs, key=lambda x: (-x[2], x[0].lower())):
            print(f"- {truth_name:<25} ⇄ {ex:<25} ({score})")

    if truth_unmatched:
        print_section("Missed truth names (FN)")
        for t in truth_unmatched:
            print(f"- {t}")

        if args.show_top3_for_misses:
            print_section("Top suggestions for missed truth names (from extracted list)")
            # Suggest which extracted strings might be close to each missed truth
            for t in truth_unmatched:
                sugg = process.extract(t, extracted, scorer=fuzz.WRatio, limit=3)
                sug_txt = ", ".join([f"{s[0]}({int(s[1])})" for s in sugg]) if sugg else "(none)"
                print(f"- {t}: {sug_txt}")

    if extracted_unmatched:
        print_section("Extra extracted names (FP)")
        for ex in extracted_unmatched:
            bm = best_match(ex, truth)
            if bm:
                print(f"- {ex}  (best truth: {bm[0]} {bm[1]})")
            else:
                print(f"- {ex}")

    print("\nDone.\n")


if __name__ == "__main__":
    main()
