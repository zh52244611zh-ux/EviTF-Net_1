#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproduce the FIXED record partition published in 2062714_Manuscript.DOCX.

Input:  MIT-BIH Arrhythmia Database (PhysioNet mitdb/1.0.0), original WFDB records.
Output: train.pt, val.pt, test.pt, sample_metadata.csv, split_summary.json.

Important:
  * Splits are by record/patient, NEVER by individual heartbeat.
  * Records 201 and 202 belong to one subject and remain in TRAIN.
  * This reproduces Table 2's record assignments, not necessarily Table 3's
    claimed beat counts (those depend on undocumented inclusion rules).
  * This script does not invent RR features, which the manuscript does not specify.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

try:
    import wfdb
except ImportError as exc:
    raise SystemExit("Install dependencies: pip install wfdb numpy torch") from exc


TRAIN_RECORDS = (
    "101", "106", "107", "108", "109", "112", "113", "114", "115",
    "116", "117", "118", "119", "121", "122", "123", "124",
    "201", "202", "203", "205", "207", "208", "209", "210", "212",
    "213", "214", "215", "217", "219", "220", "221", "222", "223",
    "230", "231", "232",
)
VAL_RECORDS = ("100", "103", "200", "211", "233")
TEST_RECORDS = ("102", "104", "105", "111", "234")
SPLITS = {"train": TRAIN_RECORDS, "val": VAL_RECORDS, "test": TEST_RECORDS}

AAMI = {
    "N": ("N", "L", "R", "e", "j"),
    "S": ("A", "a", "J", "S"),
    "V": ("V", "E"),
    "F": ("F",),
    "Q": ("/", "f", "Q"),
}
CLASS_TO_ID = {name: i for i, name in enumerate(("N", "S", "V", "F", "Q"))}
SYMBOL_TO_ID = {
    symbol: CLASS_TO_ID[name]
    for name, symbols in AAMI.items()
    for symbol in symbols
}
CLASS_NAMES = list(CLASS_TO_ID)


def patient_id_for(record_id):
    # PhysioNet documents that these two records originate from one subject.
    return "subject_201_202" if record_id in ("201", "202") else f"subject_{record_id}"


def check_partition():
    all_records = [record for recs in SPLITS.values() for record in recs]
    assert len(TRAIN_RECORDS) == 38 and len(VAL_RECORDS) == 5 and len(TEST_RECORDS) == 5
    assert len(all_records) == len(set(all_records)) == 48, "Record overlap or missing record!"
    patient_groups = {
        split: {patient_id_for(record) for record in recs}
        for split, recs in SPLITS.items()
    }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = patient_groups[left] & patient_groups[right]
        assert not overlap, f"Patient leakage between {left} and {right}: {overlap}"
    return {split: len(patients) for split, patients in patient_groups.items()}


def find_channel(record):
    # Manuscript says "upper ECG channel": physical channel index 0,
    # which is MLII in most (but not all) MIT-BIH records.
    assert record.p_signal.shape[1] >= 1
    return record.p_signal[:, 0]


def zscore_per_beat(x, epsilon=1e-8):
    x = np.asarray(x, dtype=np.float32)
    return (x - x.mean()) / (x.std() + epsilon)


def extract_record(record_id, db_dir, half_window=256):
    base = str(db_dir / record_id)
    record = wfdb.rdrecord(base)
    annotation = wfdb.rdann(base, "atr")
    signal = find_channel(record)
    if not np.isclose(record.fs, 360.0):
        raise ValueError(f"{record_id}: unexpected sampling frequency {record.fs}")
    segments, labels, metadata = [], [], []
    discarded_boundary = 0
    discarded_symbols = Counter()

    for annotation_index, (sample_position, symbol) in enumerate(
        zip(annotation.sample, annotation.symbol)
    ):
        if symbol not in SYMBOL_TO_ID:
            discarded_symbols[symbol] += 1
            continue
        start = int(sample_position) - half_window
        end = start + 2 * half_window
        if start < 0 or end > len(signal):
            discarded_boundary += 1
            continue

        segment = signal[start:end]
        if not np.all(np.isfinite(segment)):
            raise ValueError(f"{record_id}: nonfinite signal at sample {sample_position}")
        segments.append(zscore_per_beat(segment))
        label = SYMBOL_TO_ID[symbol]
        labels.append(label)
        metadata.append({
            "sample_id": f"{record_id}:{int(sample_position)}:{annotation_index}",
            "record_id": record_id,
            "patient_id": patient_id_for(record_id),
            "annotation_sample": int(sample_position),
            "annotation_index": int(annotation_index),
            "original_symbol": symbol,
            "label": label,
            "aami_class": CLASS_NAMES[label],
        })

    if not segments:
        raise RuntimeError(f"{record_id} produced no usable beats")
    x = np.stack(segments).astype(np.float32, copy=False)
    y = np.array(labels, dtype=np.int64)
    return x, y, metadata, {
        "record_id": record_id,
        "selected_channel_index": 0,
        "selected_channel_name": record.sig_name[0],
        "included": int(len(y)),
        "discarded_boundary": discarded_boundary,
        "discarded_other_symbols": dict(discarded_symbols),
        "class_counts": {name: int((y == label).sum()) for name, label in CLASS_TO_ID.items()},
    }


def download_mitdb(db_dir):
    db_dir.mkdir(parents=True, exist_ok=True)
    # WFDB fetches official MIT-BIH version 1.0.0 files from PhysioNet.
    wfdb.dl_database("mitdb", dl_dir=str(db_dir), records=list(
        dict.fromkeys(rec for records in SPLITS.values() for rec in records)
    ), annotators=["atr"], keep_subdirs=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-dir", type=Path, default=Path("mitdb"),
                        help="Folder containing 100.hea, 100.dat, 100.atr, etc.")
    parser.add_argument("--out-dir", type=Path, default=Path("mitdb_paper_split"))
    parser.add_argument("--download", action="store_true",
                        help="Download official WFDB files if needed")
    args = parser.parse_args()

    patients_per_split = check_partition()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.download:
        download_mitdb(args.db_dir)

    missing = [
        str(args.db_dir / f"{rec}.{ext}")
        for recs in SPLITS.values()
        for rec in recs
        for ext in ("hea", "dat", "atr")
        if not (args.db_dir / f"{rec}.{ext}").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} WFDB files. First examples: {missing[:8]}. "
            "Provide --db-dir with the original MIT-BIH records, or use --download."
        )

    summary = {
        "dataset": "MIT-BIH Arrhythmia Database v1.0.0",
        "split_method": "Fixed, published record lists; patient-group isolation checked",
        "sampling_rate_hz": 360,
        "signal_length": 512,
        "channel_selection": "Upper channel, physical index 0",
        "normalization": "Independent beat-wise Z-score before noise augmentation",
        "aami_id_to_class": {str(v): k for k, v in CLASS_TO_ID.items()},
        "records": {k: list(v) for k, v in SPLITS.items()},
        "n_patients": patients_per_split,
        "subsets": {},
        "record_details": [],
    }
    all_meta = []
    for split, record_ids in SPLITS.items():
        xs, ys, metas = [], [], []
        for record_id in record_ids:
            x, y, meta, detail = extract_record(record_id, args.db_dir)
            xs.append(x)
            ys.append(y)
            metas.extend(meta)
            detail["split"] = split
            summary["record_details"].append(detail)
            print(f"[{split:5s}] {record_id}: {len(y):5d} beats; lead={detail['selected_channel_name']}")

        samples = torch.from_numpy(np.concatenate(xs, axis=0)[:, None, :].copy())
        labels = torch.from_numpy(np.concatenate(ys, axis=0).copy())
        payload = {
            "samples": samples,          # [N, 1, 512], float32
            "labels": labels,            # [N], int64
            "sample_ids": [m["sample_id"] for m in metas],
            "record_ids": [m["record_id"] for m in metas],
            "patient_ids": [m["patient_id"] for m in metas],
            "annotation_samples": torch.tensor(
                [m["annotation_sample"] for m in metas], dtype=torch.int64
            ),
            "class_names": CLASS_NAMES,
        }
        assert samples.shape == (len(metas), 1, 512)
        assert labels.shape == (len(metas),)
        torch.save(payload, args.out_dir / f"{split}.pt")
        for meta in metas:
            meta["split"] = split
        all_meta.extend(metas)
        summary["subsets"][split] = {
            "n_records": len(record_ids),
            "n_patients": patients_per_split[split],
            "n_beats": len(metas),
            "class_counts": {
                name: int((labels == idx).sum())
                for name, idx in CLASS_TO_ID.items()
            },
        }

    # Recheck actual saved sample grouping (important for auditability).
    group_sets = {}
    for split in SPLITS:
        group_sets[split] = {
            m["patient_id"] for m in all_meta if m["split"] == split
        }
    assert not (group_sets["train"] & group_sets["val"])
    assert not (group_sets["train"] & group_sets["test"])
    assert not (group_sets["val"] & group_sets["test"])

    metadata_path = args.out_dir / "sample_metadata.csv"
    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "split", "sample_id", "record_id", "patient_id",
            "annotation_sample", "annotation_index", "original_symbol",
            "label", "aami_class",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_meta)
    with (args.out_dir / "split_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("\nActual split and class distribution from original WFDB annotations:")
    print(f"{'subset':<8} {'total':>8} {'N':>8} {'S':>8} {'V':>8} {'F':>8} {'Q':>8}")
    for split, obj in summary["subsets"].items():
        cc = obj["class_counts"]
        print(f"{split:<8} {obj['n_beats']:>8} " +
              " ".join(f"{cc[c]:>8}" for c in CLASS_NAMES))
    print("\nManuscript's Table 3 reports 83,918 / 10,490 / 10,489 beats.")
    print("Do not force these counts: verify extraction details if actual counts differ.")
    print(f"Saved files to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
