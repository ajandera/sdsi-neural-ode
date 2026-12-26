"""Real CSV Runner for Kaggle EEG (Feeling Emotions) & Delhi Climate SDSI Reservoirs.

Replaces the earlier prototype mock with the exact block-pooled SDSI physical
reservoir pipeline (cyclic-shift coupling, procedural heterogeneous stiffness,
M-block statistical pooling readout, and strictly leakage-free chronological /
stratified train-test evaluation).

Requires downloading the public Kaggle CSVs locally:
  - EEG:     https://www.kaggle.com/datasets/birdy654/eeg-brainwave-dataset-feeling-emotions
  - Climate: https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data

Usage:
    python sdsi_kaggle.py --eeg-csv /path/to/emotions.csv --n-nodes 100000
    python sdsi_kaggle.py --climate-csv /path/to/DailyDelhiClimateTrain.csv --n-nodes 100000
"""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from reservoir_benchmarks import run_reservoir_features


def run_eeg_csv(csv_path: Path, n_nodes: int = 100_000):
    with csv_path.open() as f:
        reader = csv.reader(f)
        header = next(reader)
        label_idx = header.index("label")
        X_list, y_list = [], []
        label_map = {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}
        for row in reader:
            y_list.append(label_map[row[label_idx].strip().upper()])
            X_list.append([float(v) for i, v in enumerate(row) if i != label_idx])

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # Stream samples through SDSI reservoir (alpha = 1.0, stiff lam_max = 25.0)
    feats_tr, fin_tr, _ = run_reservoir_features(X_tr_s, n_nodes=n_nodes, n_blocks=256, solver="sdsi", alpha=1.0)
    feats_te, fin_te, _ = run_reservoir_features(X_te_s, n_nodes=n_nodes, n_blocks=256, solver="sdsi", alpha=1.0)

    z_scaler = StandardScaler()
    Z_tr = z_scaler.fit_transform(np.hstack([X_tr_s, feats_tr]))
    Z_te = z_scaler.transform(np.hstack([X_te_s, feats_te]))

    clf = LogisticRegression(C=0.5, max_iter=1000)
    clf.fit(Z_tr, y_tr)
    probs = clf.predict_proba(Z_te)
    preds = np.argmax(probs, axis=1)
    return {
        "n_nodes": n_nodes,
        "finite": fin_tr and fin_te,
        "accuracy": float(accuracy_score(y_te, preds)),
        "macro_f1": float(f1_score(y_te, preds, average="macro")),
        "log_loss": float(log_loss(y_te, probs)),
    }


def run_climate_csv(csv_path: Path, n_nodes: int = 100_000, horizon: int = 7):
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    cols = ["meantemp", "humidity", "wind_speed", "meanpressure"]
    arr = np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float64)
    X_raw, Y_raw = arr[:-horizon], arr[horizon:, [0, 3]]  # meantemp, meanpressure

    split = int(0.8 * len(X_raw))
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_raw[:split])
    X_te = scaler.transform(X_raw[split:])
    X_all = np.vstack([X_tr, X_te])

    feats, finite, _ = run_reservoir_features(X_all, n_nodes=n_nodes, n_blocks=256, solver="sdsi", alpha=1.0)
    z_scaler = StandardScaler()
    Z_tr = z_scaler.fit_transform(np.hstack([X_all[:split], feats[:split]]))
    Z_te = z_scaler.transform(np.hstack([X_all[split:], feats[split:]]))

    reg = Ridge(alpha=50.0)
    reg.fit(Z_tr, Y_raw[:split])
    pred = reg.predict(Z_te)
    return {
        "n_nodes": n_nodes,
        "finite": finite,
        "temp_rmse": float(np.sqrt(np.mean((pred[:, 0] - Y_raw[split:, 0]) ** 2))),
        "pressure_mae": float(np.mean(np.abs(pred[:, 1] - Y_raw[split:, 1]))),
    }


def main():
    parser = argparse.ArgumentParser(description="Kaggle EEG / Delhi Climate SDSI Reservoir Runner")
    parser.add_argument("--eeg-csv", type=Path, default=None)
    parser.add_argument("--climate-csv", type=Path, default=None)
    parser.add_argument("--n-nodes", type=int, default=100_000)
    args = parser.parse_args()

    if not args.eeg_csv and not args.climate_csv:
        print("Provide --eeg-csv and/or --climate-csv (no mock data is used).")
        return
    if args.eeg_csv:
        print("EEG:", json.dumps(run_eeg_csv(args.eeg_csv, n_nodes=args.n_nodes), indent=2))
    if args.climate_csv:
        print("Climate:", json.dumps(run_climate_csv(args.climate_csv, n_nodes=args.n_nodes), indent=2))


if __name__ == "__main__":
    main()
