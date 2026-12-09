"""Konfigurasi bersama untuk deployment lokal BISINDO."""
from pathlib import Path
import json
import re

BASE = Path(__file__).resolve().parent
_MERGED = BASE / "deploy_bundle_merged"
BUNDLE = _MERGED if _MERGED.exists() else (BASE / "deploy_bundle")

_FOLD_DIR = re.compile(r"fold[_-]?(\d+)$", re.IGNORECASE)


def _read_from(bundle: Path, name: str, default):
    path = bundle / name
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def _read(name, default):
    return _read_from(BUNDLE, name, default)


def _bundle_models(bundle: Path) -> list[str]:
    return sorted(p.stem.replace("model_", "", 1) for p in bundle.glob("model_*.pth"))


def _fold_of(bundle: Path, meta: dict | None = None) -> int:
    meta = meta or _read_from(bundle, "deploy_meta.json", {})
    try:
        return int(meta.get("fold", 0))
    except (TypeError, ValueError):
        return 0


def discover_bundles() -> dict[int, Path]:
    """Cari semua bundle per fold.

    Bentuk yang dikenali:
      deployment/deploy_bundle_merged            -> fold dari deploy_meta.json
      deployment/deploy_bundle                   -> fold dari deploy_meta.json
      deployment/deploy_bundles/fold_<k>/        -> fold dari nama folder
      deployment/deploy_bundle_merged/fold_<k>/  -> fold dari nama folder
    """
    found: dict[int, Path] = {}

    def add(bundle: Path, fold: int | None = None) -> None:
        if not (bundle / "deploy_meta.json").exists():
            return
        if not _bundle_models(bundle):
            return
        key = _fold_of(bundle) if fold is None else fold
        found.setdefault(key, bundle)

    for root in (BASE / "deploy_bundle_merged", BASE / "deploy_bundle", BASE / "deploy_bundles"):
        if not root.is_dir():
            continue
        add(root)
        for sub in sorted(root.iterdir()):
            match = _FOLD_DIR.search(sub.name)
            if sub.is_dir() and match:
                add(sub, int(match.group(1)))

    for sub in sorted(BASE.glob("deploy_bundle*fold_*")):
        match = _FOLD_DIR.search(sub.name)
        if sub.is_dir() and match:
            add(sub, int(match.group(1)))

    return dict(sorted(found.items()))


LABEL_MAP = _read("label_map.json", {})
PREPROC = _read("preprocess_config.json", {})
META = _read("deploy_meta.json", {})

CLASSES = LABEL_MAP.get("classes", [])
NUM_CLASSES = int(LABEL_MAP.get("num_classes", len(CLASSES) or 46))
HAND_DIM = int(LABEL_MAP.get("hand_dim", PREPROC.get("hand_dim", 126)))
MAX_FRAMES = int(LABEL_MAP.get("max_frames", PREPROC.get("max_frames", 16)))
IMG_SIZE = int(LABEL_MAP.get("img_size", PREPROC.get("img_size", 224)))
LABEL_TO_IDX = LABEL_MAP.get("label_to_idx", {})
IDX_TO_LABEL = {int(k): v for k, v in LABEL_MAP.get("idx_to_label", {}).items()}

FRAME_MODELS = ["3DCNN", "CNN_BiLSTM", "VideoSwin"]
KP_MODELS = ["BiLSTM_CTC", "STARK", "SLGTformer"]

SUBJECTS = list(META.get("subjects") or ["ian", "kayla", "nadhifa", "trisha"])

BUNDLES = discover_bundles()
DEFAULT_FOLD = _fold_of(BUNDLE, META) if BUNDLES else 0

try:
    import torch

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:  # pragma: no cover
    DEVICE = "cpu"


def bundle_path(fold: int | None = None) -> Path:
    if fold is None:
        fold = DEFAULT_FOLD
    return BUNDLES.get(fold, BUNDLE)


def bundle_meta(fold: int | None = None) -> dict:
    if fold is None:
        return META
    if fold in BUNDLES:
        return _read_from(BUNDLES[fold], "deploy_meta.json", {})
    return {}


def bundle_models(fold: int | None = None) -> list[str]:
    return _bundle_models(bundle_path(fold))


def fold_fusion(fold: int | None = None) -> dict:
    """Pasangan fusi dan bobotnya untuk satu fold.

    Notebook Kaggle menyimpan daftar `fusion` berisi satu baris per fold:
    `frame_model`, `kp_model`, `alpha` (bobot frame), dan skor validasi.
    Baris itu yang dipakai kalau ada, karena itu pilihan yang benar-benar
    diuji saat eksperimen. Kalau bundle lama tidak punya daftar itu,
    kembalikan pasangan dan bobot yang tersimpan di meta (bisa kosong).
    """
    meta = bundle_meta(fold)
    want = fold if fold is not None else meta.get("fold")
    row: dict = {}
    rows = meta.get("fusion")
    if isinstance(rows, list):
        for item in rows:
            if (
                isinstance(item, dict)
                and item.get("fold") == want
                and item.get("frame_model")
                and item.get("kp_model")
            ):
                row = item
                break

    pair = meta.get("fusion_pair") or {}
    weights = meta.get("fusion_weights") or {}

    if row:
        if not (pair.get("frame") and pair.get("keypoint")):
            pair = {"frame": row["frame_model"], "keypoint": row["kp_model"]}
        alpha = row.get("alpha")
        if not weights and isinstance(alpha, (int, float)):
            weights = {"frame": float(alpha), "keypoint": round(1.0 - float(alpha), 4)}

    if not (pair.get("frame") and pair.get("keypoint")):
        pair = {}
    if not (weights.get("frame") is not None and weights.get("keypoint") is not None):
        weights = {"frame": 0.5, "keypoint": 0.5}

    return {"fusion_pair": pair or None, "fusion_weights": weights, "fusion_row": row}


def fold_subject(fold: int) -> str | None:
    if fold in BUNDLES:
        subject = bundle_meta(fold).get("test_subject")
        if subject:
            return subject
    if 0 <= fold < len(SUBJECTS):
        return SUBJECTS[fold]
    return None


def bundle_ready(fold: int | None = None) -> bool:
    path = bundle_path(fold)
    return (path / "label_map.json").exists() and (path / "deploy_meta.json").exists()
