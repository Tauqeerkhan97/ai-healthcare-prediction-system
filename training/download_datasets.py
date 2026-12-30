"""Dataset download and verification script for the Healthcare AI Platform.

Downloads publicly available academic datasets into `datasets/`:
1. UCI Early Stage Diabetes Risk Prediction (CC BY 4.0)
2. Chest X-Ray Images (Pneumonia) from Mendeley Data / Kermany et al. (CC BY 4.0)
3. MIT-BIH Arrhythmia Database from PhysioNet via wfdb (ODC-By 1.0)
"""

from __future__ import annotations

import argparse
import io
import os
import zipfile
from pathlib import Path
from typing import Iterable

import requests
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT_DIR / "datasets"

UCI_DIABETES_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/529/"
    "early+stage+diabetes+risk+prediction+dataset.zip"
)
MENDELEY_DATASET_API = "https://data.mendeley.com/public-api/datasets/rscbjbr9sj"

# Representative inter-patient MIT-BIH records covering N, S, V beats across train/val/test
MITDB_SUBSET_RECORDS = [
    "100", "101", "103", "105", "106", "108",
    "109", "111", "112", "113", "115", "116",
    "118", "119", "121", "122", "221", "232", "233",
    "124", "200", "201", "203", "205", "207", "208", "209",
    "210", "212", "213", "214", "215", "219",
    "220", "222", "223", "228", "230", "231", "234",
]


def _download_file(url: str, dest: Path, desc: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=desc,
        ) as bar:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    return dest


def download_diabetes() -> Path:
    out_dir = DATASETS_DIR / "diabetes"
    csv_path = out_dir / "diabetes_data_upload.csv"
    if csv_path.exists():
        print(f"[diabetes] Already present: {csv_path}")
        return csv_path

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[diabetes] Downloading from UCI ML Repository...")
    resp = requests.get(UCI_DIABETES_ZIP_URL, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        zf.extractall(out_dir)

    if not csv_path.exists():
        candidates = list(out_dir.rglob("*.csv"))
        if not candidates:
            raise FileNotFoundError("No CSV found in UCI diabetes archive.")
        candidates[0].rename(csv_path)

    print(f"[diabetes] Saved to {csv_path}")
    return csv_path


def download_chest_xray(source: str = "hf") -> Path:
    out_dir = DATASETS_DIR / "chest_xray"
    if (out_dir / "train").exists() and (out_dir / "test").exists():
        print(f"[chest_xray] Already present: {out_dir}")
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    if source == "hf":
        import pandas as pd
        from PIL import Image

        print("[chest_xray] Downloading Kermany et al. Chest X-Ray (Pneumonia) parquet mirror from HuggingFace...")
        api_url = "https://datasets-server.huggingface.co/parquet?dataset=hf-vision/chest-xray-classification"
        # Use hf-vision/chest-xray-pneumonia
        api_url = "https://datasets-server.huggingface.co/parquet?dataset=hf-vision/chest-xray-pneumonia"
        resp = requests.get(api_url, timeout=30)
        resp.raise_for_status()
        pq_list = resp.json().get("parquet_files", [])
        if not pq_list:
            raise RuntimeError(f"Unexpected HuggingFace parquet response: {resp.text[:200]}")

        split_map = {"train": "train", "validation": "val", "test": "test"}
        for part_idx, entry in enumerate(pq_list):
            hf_split = entry["split"]
            local_split = split_map.get(hf_split, hf_split)
            dl_url = entry["url"]
            local_pq = DATASETS_DIR / f"cxr_{local_split}_{part_idx}.parquet"
            if not local_pq.exists():
                _download_file(dl_url, local_pq, local_pq.name)

            df = pd.read_parquet(local_pq)
            label_col = "label" if "label" in df.columns else "labels"
            for idx, row in df.iterrows():
                label_idx = int(row[label_col])
                cls_name = "NORMAL" if label_idx == 0 else "PNEUMONIA"
                cls_dir = out_dir / local_split / cls_name
                cls_dir.mkdir(parents=True, exist_ok=True)
                img_obj = row["image"]
                img_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
                img_path = cls_dir / f"{local_split}_{part_idx}_{idx:05d}.jpg"
                if not img_path.exists():
                    with Image.open(io.BytesIO(img_bytes)) as im:
                        im.convert("RGB").save(img_path, format="JPEG")
            local_pq.unlink(missing_ok=True)

        print(f"[chest_xray] Ready at {out_dir}")
        return out_dir

    print("[chest_xray] Querying Mendeley Data API (v2) for Kermany et al. (2018)...")
    meta = requests.get(f"{MENDELEY_DATASET_API}?version=2", timeout=30)
    meta.raise_for_status()
    files = meta.json().get("files", [])
    zip_entry = None
    for f in files:
        if "chestxray" in f.get("filename", "").lower() or f.get("filename", "").lower().endswith(".zip"):
            zip_entry = f
            break
    if not zip_entry:
        raise RuntimeError("Could not locate ChestXRay zip in Mendeley Data metadata.")

    download_url = zip_entry["content_details"]["download_url"]
    zip_path = DATASETS_DIR / "ChestXRay2017.zip"
    if not zip_path.exists():
        _download_file(download_url, zip_path, "ChestXRay2017.zip")

    print("[chest_xray] Extracting archive...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATASETS_DIR)

    extracted_candidates = [
        DATASETS_DIR / "ChestXRay2017" / "chest_xray",
        DATASETS_DIR / "chest_xray",
    ]
    for cand in extracted_candidates:
        if cand.exists() and (cand / "train").exists():
            if cand != out_dir:
                for sub in ("train", "test", "val"):
                    if (cand / sub).exists() and not (out_dir / sub).exists():
                        (cand / sub).rename(out_dir / sub)
            break

    print(f"[chest_xray] Ready at {out_dir}")
    return out_dir


def download_mitdb(records: Iterable[str] | None = None) -> Path:
    import wfdb

    out_dir = DATASETS_DIR / "mitdb"
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_list = list(records) if records is not None else MITDB_SUBSET_RECORDS

    missing_files = []
    for rec in rec_list:
        for ext in ("dat", "hea", "atr"):
            fname = f"{rec}.{ext}"
            if not (out_dir / fname).exists():
                missing_files.append(fname)

    if not missing_files:
        print(f"[mitdb] All {len(rec_list)} records already present in {out_dir}")
        return out_dir

    print(f"[mitdb] Downloading {len(missing_files)} files from PhysioNet (mitdb)...")
    wfdb.dl_files("mitdb", dl_dir=str(out_dir), files=missing_files)
    print(f"[mitdb] Ready at {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download healthcare datasets.")
    parser.add_argument(
        "--dataset",
        choices=["all", "diabetes", "chest_xray", "mitdb"],
        default="all",
    )
    parser.add_argument(
        "--mitdb-subset",
        action="store_true",
        help="Download a 16-record subset of MIT-BIH instead of 40 records.",
    )
    args = parser.parse_args()

    if args.dataset in ("all", "diabetes"):
        download_diabetes()
    if args.dataset in ("all", "chest_xray"):
        download_chest_xray()
    if args.dataset in ("all", "mitdb"):
        recs = MITDB_SUBSET_RECORDS[:19] if args.mitdb_subset else MITDB_SUBSET_RECORDS
        download_mitdb(recs)


if __name__ == "__main__":
    main()
