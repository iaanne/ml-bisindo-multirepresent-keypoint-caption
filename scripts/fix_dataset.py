"""Regroup mislabelled videos, fill each class to 20 clips and write a clean dataset.

The original folders are never modified. A new folder ``raw_videos_fixed`` is
created together with an annotation file and review images for the clips that
were added from the unlabelled ``take 1-4 jarak normal`` session.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import pickle
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.extract_keypoints import extract_video  # noqa: E402
from src.data.video_io import read_sampled_frames  # noqa: E402

VIDEO_RE = re.compile(r"^([A-Z])_Ian_(\d+)\.mp4$")
PREFIX_BONUS = 1.35
TARGET_PER_CLASS = 20


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def read_metadata(path: Path) -> dict[tuple[str, str], dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {(row["kelas"], row["nomor"]): row for row in csv.DictReader(handle)}


def source_videos(root: Path, take_root: Path) -> list[dict]:
    records = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        for video in sorted(folder.glob("*.mp4")):
            match = VIDEO_RE.match(video.name)
            if match is None:
                continue
            records.append({
                "path": video,
                "source": "utama",
                "folder": folder.name,
                "prefix": match.group(1),
                "nomor": match.group(2),
            })
    if take_root.is_dir():
        for video in sorted(take_root.glob("*.mp4")):
            records.append({
                "path": video,
                "source": "take",
                "folder": "take",
                "prefix": "",
                "nomor": "",
            })
    return records


def load_feature_cache(path: Path) -> dict:
    if path.exists():
        with path.open("rb") as handle:
            return pickle.load(handle)
    return {}


def save_feature_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(cache, handle)


def get_features(record: dict, cache: dict, hands, num_frames: int) -> dict:
    key = str(record["path"])
    stat = record["path"].stat()
    signature = (stat.st_mtime, stat.st_size)
    if key in cache and cache[key].get("signature") == signature:
        return cache[key]

    try:
        xyz, mask, rate, boxes = extract_video(record["path"], hands, num_frames)
        feature = xyz.mean(axis=0).astype(np.float32)
        readable = True
    except (OSError, IOError, cv2.error) as error:
        print(f"Cannot read {record['path']}: {error}")
        feature = np.zeros((42, 3), dtype=np.float32)
        rate = 0.0
        readable = False
    value = {
        "signature": signature,
        "feature": feature,
        "detection_rate": float(rate),
        "readable": readable,
    }
    cache[key] = value
    return value


def infer_group(nomor: str) -> str:
    number = int(nomor) if nomor.isdigit() else 99
    if number <= 44:
        return "normal"
    if number <= 47:
        return "dekat"
    if number <= 50:
        return "jauh"
    return "ekstra"


def make_contact_sheet(video: Path, target: Path, label: str) -> None:
    frames = read_sampled_frames(video, 3)
    tiles = []
    for frame in frames:
        tile = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        tiles.append(tile)
    sheet = np.concatenate(tiles, axis=1)
    cv2.putText(
        sheet, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
        (0, 255, 255), 2, cv2.LINE_AA,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), sheet)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    classes = config["classes"]
    raw_root = Path(config["paths"]["raw_videos"])
    take_root = Path(config["paths"]["take_videos"])
    fixed_root = Path(config["paths"]["raw_videos_fixed"])
    review_root = Path(config["paths"]["review"])
    metadata = read_metadata(Path(config["paths"]["metadata"]))
    cache_path = Path("data/cache/features_source.pkl")

    records = source_videos(raw_root, take_root)
    print(f"Found {sum(r['source'] == 'utama' for r in records)} main videos "
          f"and {sum(r['source'] == 'take' for r in records)} take videos")

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cache = load_feature_cache(cache_path)
    try:
        for index, record in enumerate(records, start=1):
            record.update(get_features(record, cache, hands, config["num_frames"]))
            if index % 50 == 0 or index == len(records):
                print(f"Features {index}/{len(records)}")
    finally:
        hands.close()
    save_feature_cache(cache_path, cache)

    templates = {}
    for kelas in classes:
        vectors = [
            r["feature"] for r in records
            if r["source"] == "utama" and r["folder"] == kelas
            and r["prefix"] == kelas and r["detection_rate"] >= 0.5
            and r.get("readable", True)
        ]
        if vectors:
            templates[kelas] = np.mean(vectors, axis=0)
    print(f"Templates built for {len(templates)} classes")

    assignments = []
    for record in records:
        if not record.get("readable", True):
            continue
        feature = record["feature"]
        distances = {
            kelas: float(np.linalg.norm(feature - template))
            for kelas, template in templates.items()
        }
        best = min(distances, key=distances.get)
        if record["source"] == "utama" and record["folder"] == record["prefix"]:
            assigned = record["prefix"]
        elif (
            record["source"] == "utama"
            and record["prefix"] in distances
            and distances[record["prefix"]] <= PREFIX_BONUS * distances[best]
        ):
            assigned = record["prefix"]
        else:
            assigned = best
        assignments.append({
            **record,
            "assigned": assigned,
            "distance": distances[assigned],
            "confidence": float(1.0 / (1.0 + distances[assigned])),
            "best": best,
        })

    moved = [
        a for a in assignments
        if a["source"] == "utama" and a["assigned"] != a["folder"]
    ]
    print(f"Videos reassigned to a different class: {len(moved)}")
    for item in moved:
        print(f"  {item['folder']}/{item['path'].name} -> {item['assigned']} "
              f"(prefix {item['prefix']}, distance {item['distance']:.2f})")

    def annotation(record: dict) -> dict:
        if record["source"] == "utama":
            old_keys = [
                (record["folder"], record["nomor"]),
                (record["prefix"], record["nomor"]),
            ]
            meta = next((metadata[key] for key in old_keys if key in metadata), None)
            grup = meta["grup_waktu"] if meta else infer_group(record["nomor"])
            status = "terpilih" if meta else "ekstra"
        else:
            grup = "ekstra"
            status = "tambahan"
        return {
            "old_path": str(record["path"]),
            "source": record["source"],
            "grup_waktu": grup,
            "status": status,
            "detection_rate": round(record["detection_rate"], 4),
            "confidence": round(record["confidence"], 4),
            "distance": round(record["distance"], 4),
        }

    by_class: dict[str, list[dict]] = defaultdict(list)
    for item in assignments:
        if item["source"] == "utama":
            by_class[item["assigned"]].append(item)

    selected: list[dict] = []
    dropped: list[dict] = []
    deficits = {}
    for kelas in classes:
        members = by_class.get(kelas, [])
        members.sort(key=lambda r: (
            annotation(r)["status"] != "terpilih",
            -r["detection_rate"],
            r["distance"],
            int(r["nomor"]) if r["nomor"].isdigit() else 999,
        ))
        selected.extend(members[:TARGET_PER_CLASS])
        dropped.extend(members[TARGET_PER_CLASS:])
        deficits[kelas] = TARGET_PER_CLASS - len(members[:TARGET_PER_CLASS])

    take_pool = [
        a for a in assignments
        if a["source"] == "take" and a.get("readable", True)
        and a["detection_rate"] > 0
    ]
    slots = []
    for kelas in classes:
        slots.extend([kelas] * deficits[kelas])

    review_images = []
    if slots and take_pool:
        cost = np.array([
            [
                np.linalg.norm(item["feature"] - templates[kelas])
                for item in take_pool
            ]
            for kelas in slots
        ])
        rows, cols = linear_sum_assignment(cost)
        for row, col in zip(rows, cols):
            kelas = slots[row]
            record = take_pool[col]
            distance = float(cost[row, col])
            record["distance"] = distance
            record["confidence"] = float(1.0 / (1.0 + distance))
            record["target"] = kelas
            selected.append(record)
            review_images.append((kelas, record))
    if len(slots) > len(review_images):
        print(f"Warning: {len(slots) - len(review_images)} videos still missing")

    print("Class sizes after filling:")
    sizes = defaultdict(int)
    for item in selected:
        sizes[item.get("target", item["assigned"])] += 1
    print(dict(sorted(sizes.items())))
    print(f"Added from take folder: {len(review_images)}, dropped excess: {len(dropped)}")

    if args.dry_run:
        print("Dry run only, no files written")
        return

    if fixed_root.exists():
        raise FileExistsError(
            f"{fixed_root} already exists. Remove or rename it before rerunning."
        )
    for kelas in classes:
        (fixed_root / kelas).mkdir(parents=True, exist_ok=True)

    annotations = []
    log = []
    for kelas in classes:
        members = [
            item for item in selected
            if item.get("target", item["assigned"]) == kelas
        ]
        members.sort(key=lambda r: (
            r["source"] != "utama",
            int(r["nomor"]) if r["nomor"].isdigit() else 999,
            r["distance"],
        ))
        for index, record in enumerate(members, start=41):
            nomor = f"{index:03d}"
            target = fixed_root / kelas / f"{kelas}_Ian_{nomor}.mp4"
            shutil.copy2(record["path"], target)
            info = annotation(record)
            annotations.append({
                "path": str(target),
                "kelas": kelas,
                "nama": "ian",
                "nomor": nomor,
                "grup_waktu": info["grup_waktu"],
                "status": info["status"],
                "sumber": info["source"],
                "detection_rate": info["detection_rate"],
                "confidence": info["confidence"],
                "distance": info["distance"],
                "old_path": info["old_path"],
            })
            log.append({
                "old_path": str(record["path"]),
                "new_path": str(target),
                "old_folder": record["folder"],
                "new_folder": kelas,
                "source": record["source"],
                "distance": round(record["distance"], 4),
            })

    annotation_path = Path(config["paths"]["annotations"])
    with annotation_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(annotations[0].keys()))
        writer.writeheader()
        writer.writerows(annotations)

    log_path = Path("data/relocation_log.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(log[0].keys()))
        writer.writeheader()
        writer.writerows(log)

    for kelas, record in review_images:
        make_contact_sheet(
            record["path"],
            review_root / f"{kelas}_{Path(record['path']).stem}.jpg",
            f"{kelas} conf={record['confidence']:.2f}",
        )
    gallery = ["<html><body><h1>Review video tambahan</h1>"]
    for kelas, record in review_images:
        name = f"{kelas}_{Path(record['path']).stem}.jpg"
        gallery.append(
            f"<div><h3>{html.escape(kelas)} {html.escape(str(record['path']))}</h3>"
            f"<img src='{html.escape(name)}' width='960'></div>"
        )
    gallery.append("</body></html>")
    (review_root / "index.html").write_text("\n".join(gallery), encoding="utf-8")

    print(f"Clean dataset: {fixed_root}")
    print(f"Annotations: {annotation_path}")
    print(f"Review gallery: {review_root / 'index.html'}")


if __name__ == "__main__":
    main()
