#!/usr/bin/env python3
"""Pasang bundle per fold dari hasil unduhan Kaggle ke folder deployment.

Contoh:
    python scripts/install_fold_bundles.py results/kaggle_runs/folds_013

Skrip mencari folder `deploy_bundle/folds/fold_<k>` (atau `folds/fold_<k>`) di
dalam sumber, lalu menyalin bobot dan JSON-nya ke
`deployment/deploy_bundle_merged/fold_<k>/`. Kalau folder tujuan sudah ada,
deploy_meta.json digabung: model_folds dan trained_models digabung, bukan
ditimpa, supaya hasil dua run (mis. 3DCNN+STARK dan empat model lain) bisa
saling melengkapi.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = PROJECT / "deployment" / "deploy_bundle_merged"
META_NAMES = ("deploy_meta.json", "label_map.json", "preprocess_config.json", "model_arch.py")


def find_fold_dirs(root: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    if not root.exists():
        return found
    for path in sorted(root.rglob("fold_*")):
        if not path.is_dir():
            continue
        suffix = path.name.split("fold_", 1)[-1]
        if not suffix.isdigit():
            continue
        if not list(path.glob("model_*.pth")):
            continue
        found[int(suffix)] = path
    return found


def merge_meta(dest_meta: dict, src_meta: dict, fold: int) -> dict:
    merged = dict(dest_meta)
    merged.update({k: v for k, v in src_meta.items() if k not in ("model_folds", "trained_models")})
    folds = dict(dest_meta.get("model_folds") or {})
    folds.update(src_meta.get("model_folds") or {})
    merged["model_folds"] = folds
    merged["trained_models"] = sorted(
        set(dest_meta.get("trained_models") or []) | set(src_meta.get("trained_models") or []) | set(folds)
    )
    merged["fold"] = fold
    return merged


def install(src_root: Path, dest_root: Path, dry_run: bool = False) -> dict:
    report: dict = {"installed": [], "skipped": [], "dest": str(dest_root)}
    for fold, src in sorted(find_fold_dirs(src_root).items()):
        target = dest_root / f"fold_{fold}"
        models = sorted(p.stem.replace("model_", "", 1) for p in src.glob("model_*.pth"))
        if dry_run:
            report["installed"].append({"fold": fold, "models": models, "dry_run": True})
            continue
        target.mkdir(parents=True, exist_ok=True)
        for pth in src.glob("model_*.pth"):
            shutil.copy2(pth, target / pth.name)
        src_meta = {}
        if (src / "deploy_meta.json").exists():
            src_meta = json.loads((src / "deploy_meta.json").read_text(encoding="utf-8"))
        for name in ("label_map.json", "preprocess_config.json", "model_arch.py"):
            if (src / name).exists() and not (target / name).exists():
                shutil.copy2(src / name, target / name)
        dest_meta = {}
        if (target / "deploy_meta.json").exists():
            dest_meta = json.loads((target / "deploy_meta.json").read_text(encoding="utf-8"))
        merged = merge_meta(dest_meta, src_meta, fold)
        (target / "deploy_meta.json").write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
        report["installed"].append(
            {"fold": fold, "models": sorted(merged.get("trained_models") or []), "subject": merged.get("test_subject")}
        )
    if not report["installed"]:
        report["skipped"].append(str(src_root))
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", type=Path, help="folder hasil unduhan Kaggle")
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    results = [install(src if src.is_absolute() else Path.cwd() / src, args.dest, args.dry_run) for src in args.sources]
    print(json.dumps(results, indent=1, ensure_ascii=False))

    if not args.dry_run:
        sys.path.insert(0, str(PROJECT / "deployment"))
        import config  # noqa: E402  (butuh cwd proyek)

        print("BUNDLES:", {k: v.name for k, v in config.BUNDLES.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
