#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(".")
IMPORT_ROOT = ROOT / "imports" / "attendance_photos"


def prompt(msg: str) -> str:
    return input(msg).strip()


def open_image(path: Path):
    try:
        subprocess.run(["xdg-open", str(path)], check=False)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True, help="Folder containing attendance photos")
    ap.add_argument("--open", action="store_true", help="Auto-open images while entering names")
    args = ap.parse_args()

    photo_folder = Path(args.folder)
    if not photo_folder.exists():
        print("❌ Folder not found")
        return

    date = prompt("Enter class date (YYYY-MM-DD): ")
    dojo_id = prompt("Enter dojo_id (mt_gambier / millicent / allendale_east): ")
    class_type = prompt("Enter class_type (e.g. general, juniors): ")

    import_id = f"IMP-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    batch_dir = IMPORT_ROOT / import_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    output_csv = batch_dir / "extracted_names.csv"

    photos = sorted(photo_folder.glob("*.*"))

    rows = []

    print(f"\n📸 Processing {len(photos)} images")
    print("Enter one name per line. Blank line moves to next photo.\n")

    for p in photos:
        print(f"\n--- {p.name} ---")

        if args.open:
            open_image(p)

        while True:
            name = input("Name (blank = next photo): ").strip()
            if not name:
                break

            rows.append({
                "date": date,
                "dojo_id": dojo_id,
                "raw_name": name,
                "class_type": class_type,
                "source_import_id": import_id,
                "source_ref": p.name
            })

    if not rows:
        print("⚠ No names entered. Nothing written.")
        return

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["date","dojo_id","raw_name","class_type","source_import_id","source_ref"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n✅ Extraction complete")
    print(f"  Import ID: {import_id}")
    print(f"  Output CSV: {output_csv}")
    print("\nNext step:")
    print(f"  python scripts/ingest_attendance_core.py --input {output_csv}")


if __name__ == "__main__":
    main()

