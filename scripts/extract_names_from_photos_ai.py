#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from openai import OpenAI
from PIL import Image
from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parents[1]
IMPORT_ROOT = ROOT / "imports" / "attendance_photos"
CONFIG_PATH = ROOT / "config_ai.json"

DATA = ROOT / "data"
PATH_STUDENTS = DATA / "students.csv"

CSV_FIELDS = ["date", "dojo_id", "raw_name", "class_type", "source_import_id", "source_ref"]


# ------------------ Helpers ------------------

def load_config() -> dict:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing {CONFIG_PATH}")
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def open_image(path: Path) -> None:
    # Always open; don't crash if it fails
    try:
        subprocess.Popen(
            ["xdg-open", str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
    except Exception:
        pass


def safe_json_loads(text: str) -> dict:
    if text is None:
        raise ValueError("Model returned no content")
    s = text.strip()

    # Remove markdown fences if present
    if s.startswith("```"):
        s = re.sub(r"^```(json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)

    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise ValueError(f"Could not parse JSON from model output:\n{s[:400]}")


def normalize_for_dedupe(name: str) -> str:
    n = (name or "").strip().lower()
    n = re.sub(r"[\.\,\'\"\(\)\[\]\{\}]", "", n)
    n = re.sub(r"\s+", " ", n)
    return n


def dedupe_exact(names: List[str]) -> List[str]:
    seen = set()
    out = []
    for n in names:
        nn = normalize_for_dedupe(n)
        if not nn:
            continue
        if nn in seen:
            continue
        seen.add(nn)
        out.append(n.strip())
    return out


def encode_data_url(img_bytes: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(img_bytes).decode("utf-8")


def read_image_bytes(path: Path) -> Tuple[bytes, str]:
    ext = path.suffix.lower()
    if ext == ".png":
        return path.read_bytes(), "image/png"
    return path.read_bytes(), "image/jpeg"


def image_to_png_bytes(img: Image.Image) -> bytes:
    import io
    b = io.BytesIO()
    img.save(b, format="PNG")
    return b.getvalue()


def crop_regions(image_path: Path, slices: int, overlap: float) -> List[bytes]:
    """
    Returns list of cropped region image bytes (PNG) to improve recall on tight handwriting.
    Crops are vertical slices (top->bottom) with overlap.
    """
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if slices <= 1:
        return [image_to_png_bytes(img)]

    slice_h = h / slices
    overlap_px = int(h * overlap)

    regions = []
    for i in range(slices):
        top = int(i * slice_h) - (overlap_px if i > 0 else 0)
        bot = int((i + 1) * slice_h) + (overlap_px if i < slices - 1 else 0)
        top = max(0, top)
        bot = min(h, bot)
        region = img.crop((0, top, w, bot))
        regions.append(image_to_png_bytes(region))
    return regions


# ------------------ Roster loading ------------------

def load_roster_names() -> List[str]:
    """
    Loads operational roster names from data/students.csv.
    Uses preferred_name last_name if present, else first_name last_name.
    """
    if not PATH_STUDENTS.exists():
        return []

    with PATH_STUDENTS.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        rows = list(r)

    out = []
    for row in rows:
        first = (row.get("first_name") or "").strip()
        last = (row.get("last_name") or "").strip()
        pref = (row.get("preferred_name") or "").strip()

        if not last and not first:
            continue

        if pref and last:
            out.append(f"{pref} {last}".strip())
        elif first and last:
            out.append(f"{first} {last}".strip())
        elif first:
            out.append(first.strip())
        elif last:
            out.append(last.strip())

    # de-dup roster
    seen = set()
    uniq = []
    for n in out:
        nn = normalize_for_dedupe(n)
        if nn and nn not in seen:
            seen.add(nn)
            uniq.append(n)
    return uniq


def best_roster_suggestion(name: str, roster: List[str], threshold: int) -> Optional[Tuple[str, int]]:
    if not roster:
        return None
    hit = process.extractOne(name, roster, scorer=fuzz.WRatio)
    if not hit:
        return None
    suggestion, score, _ = hit
    if score >= threshold:
        return suggestion, int(score)
    return None


# ------------------ Consolidation (near-duplicate clustering) ------------------

def consolidate_near_duplicates(
    names: List[str],
    threshold: int,
) -> List[dict]:
    """
    Cluster similar names. Keeps one representative per cluster.
    Returns list of entries:
      {"raw_name": "...", "variants": [...]}  (variants includes the representative too)
    """
    names = [n.strip() for n in names if n and n.strip()]
    if not names:
        return []

    names = dedupe_exact(names)
    clusters: List[dict] = []

    def choose_rep(variants: List[str]) -> str:
        # Prefer longer (often includes surname), then stable sort
        variants_sorted = sorted(variants, key=lambda x: (-len(x), x.lower()))
        return variants_sorted[0]

    for n in names:
        placed = False
        for c in clusters:
            rep = c["raw_name"]
            score = fuzz.WRatio(n, rep)
            if score >= threshold:
                c["variants"].append(n)
                c["raw_name"] = choose_rep(c["variants"])
                placed = True
                break
        if not placed:
            clusters.append({"raw_name": n, "variants": [n]})

    clusters.sort(key=lambda c: c["raw_name"].lower())
    return clusters


def group_entries_by_suggestion(entries: List[dict]) -> List[dict]:
    """
    If multiple entries have the same suggestion.name, merge them into one.
    Keeps a 'best' raw_name (longest), and merges variants.
    """
    buckets: Dict[str, dict] = {}
    leftovers: List[dict] = []

    def best_name(a: str, b: str) -> str:
        return a if len(a) >= len(b) else b

    for e in entries:
        sug = e.get("suggestion")
        key = (sug.get("name") if sug else "").strip()
        if not key:
            leftovers.append(e)
            continue

        if key not in buckets:
            buckets[key] = {
                **e,
                "variants": list(e.get("variants") or [e["raw_name"]]),
            }
        else:
            b = buckets[key]
            b["raw_name"] = best_name(b["raw_name"], e["raw_name"])
            b_vars = b.get("variants") or []
            e_vars = e.get("variants") or [e["raw_name"]]
            b["variants"] = dedupe_exact(b_vars + e_vars)

            if b.get("suggestion") and e.get("suggestion"):
                if e["suggestion"]["score"] > b["suggestion"]["score"]:
                    b["suggestion"] = e["suggestion"]

    merged = list(buckets.values())
    merged.sort(key=lambda x: x["raw_name"].lower())
    leftovers.sort(key=lambda x: x["raw_name"].lower())
    return merged + leftovers


# ------------------ OpenAI Calls ------------------

def call_vision_extract(
    client: OpenAI,
    model_name: str,
    image_data_url: str,
    extra_instruction: str = "",
) -> dict:
    prompt = (
        "Extract handwritten attendance names from the image.\n\n"
        "Return ONLY JSON with this schema:\n"
        "{\n"
        '  \"names\": [\"Full Name 1\", \"Full Name 2\"],\n'
        '  \"confidence\": 0.0\n'
        "}\n\n"
        "Rules:\n"
        "- Only return actual person names.\n"
        "- Ignore headers, dates, notes, numbers.\n"
        "- Prefer full names when present (first + last).\n"
        "- Do not invent surnames.\n"
        "- If unclear, omit rather than guess.\n"
        "- confidence is your overall confidence (0 to 1) for the list.\n"
    )
    if extra_instruction:
        prompt += "\nAdditional instruction:\n" + extra_instruction.strip() + "\n"

    resp = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "You extract handwritten names and output strict JSON."},
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ]},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    return safe_json_loads(resp.choices[0].message.content)


def extract_names_with_fallback(client: OpenAI, config: dict, image_data_url: str, label: str) -> dict:
    model = config["vision_model"]
    fb = config.get("fallback_model") or model
    try:
        return call_vision_extract(client, model, image_data_url)
    except Exception as e:
        print(f"⚠ Primary model failed on {label}: {e}")
        if fb and fb != model:
            print(f"🔁 Trying fallback model: {fb}")
            return call_vision_extract(client, fb, image_data_url)
        raise


def second_pass_missing_names(client: OpenAI, config: dict, image_data_url: str, already: List[str]) -> List[str]:
    already_list = "\n".join(f"- {n}" for n in already) if already else "(none)"
    extra = (
        "Scan the image again carefully. Return ONLY additional names you may have missed.\n"
        "Do NOT repeat names already found.\n\n"
        f"Already found:\n{already_list}"
    )
    result = extract_names_with_fallback(client, config, image_data_url, "second-pass")
    names = result.get("names", []) if isinstance(result, dict) else []
    already_norm = {normalize_for_dedupe(n) for n in already}
    out = []
    for n in names:
        if normalize_for_dedupe(n) not in already_norm:
            out.append(n)
    return dedupe_exact(out)


# ------------------ Interactive Review ------------------

def print_entries(entries: List[dict]) -> None:
    for i, e in enumerate(entries, 1):
        ct = e.get("class_type", "")
        suffix = f"  [{ct}]" if ct else ""
        sug = e.get("suggestion")
        if sug:
            suffix += f"  → suggest: {sug['name']} ({sug['score']})"
        print(f"{i}. {e['raw_name']}{suffix}")


def interactive_edit(
    entries: List[dict],
    default_class_type: str,
    roster: List[str],
    roster_threshold: int,
) -> List[dict]:
    """
    entries: list of:
      {
        "raw_name": str,
        "class_type": str,
        "variants": [str],
        "suggestion": {"name": str, "score": int} | None
      }
    """

    def refresh_suggestions():
        for e in entries:
            s = best_roster_suggestion(e["raw_name"], roster, roster_threshold)
            e["suggestion"] = {"name": s[0], "score": s[1]} if s else None

    def merge_by_suggestion_now():
        merged = group_entries_by_suggestion(entries)
        entries[:] = merged

    refresh_suggestions()
    merge_by_suggestion_now()
    refresh_suggestions()

    while True:
        print("\nExtracted names:")
        if entries:
            print_entries(entries)
        else:
            print("(none)")

        print("\nCommands:")
        print("  e N           edit name N (then prompt)")
        print("  e N New Name  edit inline (one line)")
        print("  d N           delete name N")
        print("  s N           split name N into two")
        print("  t N           change class_type for name N")
        print("  a             add a new name")
        print("  v N           view merged variants for N")
        print("  m N           show roster suggestion for N")
        print("  y N           accept suggestion for N")
        print("  y all         accept all suggestions")
        print("  y             same as y all")
        print("  ?             print examples")
        print("  c             continue")

        cmd = input("> ").strip()
        if not cmd:
            continue

        if cmd == "?":
            print("\nExamples:")
            print("  y all            accept all suggestions")
            print("  y 3              accept suggestion for item 3")
            print("  e 16 Linda Finch edit item 16 inline")
            print("  e 16             edit item 16 (then you'll be prompted)")
            print("  d 5              delete item 5")
            print("  v 10             view variants that were merged")
            continue

        # Make 'y' shorthand work
        if cmd.lower() == "y":
            cmd = "y all"

        # Inline edit: e N New Name Here
        m_inline_edit = re.match(r"^e\s+(\d+)\s+(.+)$", cmd, flags=re.IGNORECASE)
        if m_inline_edit:
            idx = int(m_inline_edit.group(1)) - 1
            newv = m_inline_edit.group(2).strip()
            if 0 <= idx < len(entries) and newv:
                entries[idx]["raw_name"] = newv
                refresh_suggestions()
                merge_by_suggestion_now()
                refresh_suggestions()
            else:
                print("❌ Out of range or empty name")
            continue

        if cmd.lower() == "c":
            return entries

        if cmd.lower() == "a":
            n = input("New name: ").strip()
            if n:
                entries.append({
                    "raw_name": n,
                    "class_type": default_class_type,
                    "variants": [n],
                    "suggestion": None
                })
                refresh_suggestions()
                merge_by_suggestion_now()
                refresh_suggestions()
            continue

        if cmd.lower() == "y all":
            changed = 0
            for e in entries:
                sug = e.get("suggestion")
                if sug:
                    e["raw_name"] = sug["name"]
                    changed += 1
            if changed:
                print(f"Accepted {changed} suggestions.")
                refresh_suggestions()
                merge_by_suggestion_now()
                refresh_suggestions()
            else:
                print("No suggestions to accept.")
            continue

        m_simple = re.match(r"^(v|m|y)\s+(\d+)\s*$", cmd.lower())
        if m_simple:
            op = m_simple.group(1)
            idx = int(m_simple.group(2)) - 1
            if idx < 0 or idx >= len(entries):
                print("❌ Out of range")
                continue

            if op == "v":
                vars_ = entries[idx].get("variants") or []
                print("\nVariants merged into this entry:")
                for x in vars_:
                    print(" -", x)
                continue

            if op == "m":
                sug = entries[idx].get("suggestion")
                if sug:
                    print(f"Suggestion: {sug['name']} (score {sug['score']})")
                else:
                    print("No strong suggestion.")
                continue

            if op == "y":
                sug = entries[idx].get("suggestion")
                if sug:
                    entries[idx]["raw_name"] = sug["name"]
                    refresh_suggestions()
                    merge_by_suggestion_now()
                    refresh_suggestions()
                else:
                    print("No suggestion to accept.")
                continue

        m = re.match(r"^([edst])\s+(\d+)\s*$", cmd.lower())
        if not m:
            print("❌ Invalid command (type ? for examples)")
            continue

        op = m.group(1)
        idx = int(m.group(2)) - 1
        if idx < 0 or idx >= len(entries):
            print("❌ Out of range")
            continue

        if op == "e":
            newv = input(f"Edit '{entries[idx]['raw_name']}' -> ").strip()
            if newv:
                entries[idx]["raw_name"] = newv
                refresh_suggestions()
                merge_by_suggestion_now()
                refresh_suggestions()
            continue

        if op == "d":
            removed = entries.pop(idx)
            print(f"Deleted: {removed['raw_name']}")
            continue

        if op == "s":
            original = entries[idx]["raw_name"]
            first = input(f"Split '{original}' first name: ").strip()
            second = input(f"Split '{original}' second name: ").strip()
            if first and second:
                ct = entries[idx].get("class_type", default_class_type)
                entries[idx] = {
                    "raw_name": first,
                    "class_type": ct,
                    "variants": [first],
                    "suggestion": None
                }
                entries.insert(idx + 1, {
                    "raw_name": second,
                    "class_type": ct,
                    "variants": [second],
                    "suggestion": None
                })
                refresh_suggestions()
                merge_by_suggestion_now()
                refresh_suggestions()
            else:
                print("❌ Split cancelled (need two names).")
            continue

        if op == "t":
            ct = input(f"New class_type for '{entries[idx]['raw_name']}' (blank = keep): ").strip()
            if ct:
                entries[idx]["class_type"] = ct
            continue


# ------------------ Main ------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True, help="Folder containing attendance photos")
    args = ap.parse_args()

    config = load_config()
    client = OpenAI()
    roster = load_roster_names()

    photo_folder = Path(args.folder)
    if not photo_folder.exists():
        print("❌ Folder not found:", photo_folder)
        sys.exit(1)

    date = input("Enter class date (YYYY-MM-DD): ").strip()
    dojo_id = input("Enter dojo_id (mt_gambier / millicent / allendale_east): ").strip()
    default_class_type = input("Enter default class_type (juniors / general / kata / grading): ").strip()

    import_id = f"IMP-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    batch_dir = IMPORT_ROOT / import_id
    batch_dir.mkdir(parents=True, exist_ok=True)
    output_csv = batch_dir / "extracted_names.csv"

    photos = sorted([p for p in photo_folder.iterdir() if p.is_file()])
    all_rows: List[dict] = []

    print(f"\n📸 Processing {len(photos)} images")
    print(f"Import ID: {import_id}\n")

    conf_threshold = float(config.get("confidence_threshold", 0.75))
    recall_trigger = float(config.get("recall_trigger_ratio", 0.85))
    enable_region = bool(config.get("enable_region_scan", True))
    region_slices = int(config.get("region_slices", 3))
    region_overlap = float(config.get("region_overlap", 0.15))

    # Consolidation + roster suggestion thresholds
    near_dup_threshold = int(config.get("near_duplicate_threshold", 88))
    roster_threshold = int(config.get("roster_suggest_threshold", 90))

    for p in photos:
        print(f"\n--- {p.name} ---")
        open_image(p)

        exp_raw = input("Approx how many names on this image? (blank=skip): ").strip()
        expected = int(exp_raw) if exp_raw.isdigit() else None

        img_bytes, mime = read_image_bytes(p)
        data_url = encode_data_url(img_bytes, mime)
        print(f"Using model: {config['vision_model']}")

        result = extract_names_with_fallback(client, config, data_url, p.name)
        names1 = dedupe_exact(result.get("names", []) if isinstance(result, dict) else [])
        conf1 = float(result.get("confidence", 0.0)) if isinstance(result, dict) else 0.0

        print(f"Confidence: {conf1}")
        print(f"Found {len(names1)} names (pass 1)")

        names_final = list(names1)

        need_recover = False
        if expected is not None and expected > 0:
            if len(names1) < int(expected * recall_trigger):
                need_recover = True
        if conf1 < conf_threshold:
            need_recover = True

        if need_recover:
            print("🔍 Recall looks low → running recovery (second pass + optional region scan)...")

            extra_names = second_pass_missing_names(client, config, data_url, names_final)
            if extra_names:
                print(f"Recovered {len(extra_names)} additional names (second pass)")
                names_final = dedupe_exact(names_final + extra_names)

            if enable_region:
                try:
                    region_pngs = crop_regions(p, slices=region_slices, overlap=region_overlap)
                    for i, region_bytes in enumerate(region_pngs, 1):
                        region_url = encode_data_url(region_bytes, "image/png")
                        r = extract_names_with_fallback(client, config, region_url, f"{p.name} region {i}")
                        rn = dedupe_exact(r.get("names", []) if isinstance(r, dict) else [])
                        before = len(names_final)
                        names_final = dedupe_exact(names_final + rn)
                        added = len(names_final) - before
                        print(f"Region {i}: +{added} new names")
                except Exception as e:
                    print("⚠ Region scan failed (continuing):", e)

            print(f"After recovery (raw): {len(names_final)} names")

        # Step 1: near-duplicate clustering (helps for no-roster cases)
        clusters = consolidate_near_duplicates(names_final, threshold=near_dup_threshold)

        # Build entries
        entries = []
        for c in clusters:
            entries.append({
                "raw_name": c["raw_name"],
                "class_type": default_class_type,
                "variants": c.get("variants", [c["raw_name"]]),
                "suggestion": None
            })

        # Add suggestions before printing
        for e in entries:
            s = best_roster_suggestion(e["raw_name"], roster, roster_threshold)
            e["suggestion"] = {"name": s[0], "score": s[1]} if s else None

        # Step 2: merge by roster suggestion (big win)
        entries = group_entries_by_suggestion(entries)

        print(f"After consolidation: {len(entries)} names")

        entries = interactive_edit(entries, default_class_type, roster, roster_threshold)

        # Final exact dedupe after edits
        cleaned: List[dict] = []
        seen = set()
        for e in entries:
            nn = normalize_for_dedupe(e.get("raw_name", ""))
            if not nn or nn in seen:
                continue
            seen.add(nn)
            cleaned.append(e)

        for e in cleaned:
            all_rows.append({
                "date": date,
                "dojo_id": dojo_id,
                "raw_name": e["raw_name"],
                "class_type": e.get("class_type", default_class_type),
                "source_import_id": import_id,
                "source_ref": p.name,
            })

    if not all_rows:
        print("⚠ No names extracted.")
        sys.exit(0)

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(all_rows)

    print("\n✅ Extraction complete.")
    print(f"Output CSV: {output_csv}")
    print("\nNext step:")
    print(f"python scripts/ingest_attendance_core.py --input {output_csv}")


if __name__ == "__main__":
    main()
