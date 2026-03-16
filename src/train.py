# -*- coding: utf-8 -*-
"""
Train SVD-style matrix factorization (TruncatedSVD on train only). Save model and RMSE/MAE on test.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import load_ratings


def train(n_factors=50, test_frac=0.2, save_model=True):
    df = load_ratings()
    np.random.seed(42)
    df = df.sample(frac=1).reset_index(drop=True)
    n_test = int(len(df) * test_frac)
    train_df = df.iloc[n_test:]
    test_df = df.iloc[:n_test]

    pivot = train_df.pivot_table(index="user_id", columns="item_id", values="rating")
    user_ids = pivot.index.tolist()
    item_ids = pivot.columns.tolist()
    global_mean = pivot.values[np.isfinite(pivot.values)].mean()
    M = pivot.fillna(global_mean).values
    M_centered = M - global_mean

    svd = TruncatedSVD(n_components=n_factors, random_state=42)
    U = svd.fit_transform(M_centered)
    Vt = svd.components_
    pred_all = global_mean + U @ Vt

    # Evaluate on test set (only pairs we have in test)
    rmse_list, mae_list = [], []
    for _, row in test_df.iterrows():
        uid, iid, true_r = row["user_id"], row["item_id"], row["rating"]
        try:
            i = user_ids.index(uid)
            j = item_ids.index(iid)
        except ValueError:
            continue
        pred = np.clip(pred_all[i, j], 1, 5)
        rmse_list.append((true_r - pred) ** 2)
        mae_list.append(abs(true_r - pred))
    rmse = np.sqrt(np.mean(rmse_list)) if rmse_list else 0
    mae = np.mean(mae_list) if mae_list else 0
    print(f"RMSE: {rmse:.4f} | MAE: {mae:.4f} (test set)")

    base = Path(__file__).resolve().parent.parent
    reports_dir = base / "reports"
    reports_dir.mkdir(exist_ok=True)
    with open(reports_dir / "metrics_summary.txt", "w") as f:
        f.write(f"RMSE: {rmse:.4f}\nMAE: {mae:.4f}\n")
    print("Saved reports/metrics_summary.txt")

    if save_model:
        (base / "models").mkdir(exist_ok=True)
        state = {
            "U": U, "Vt": Vt, "global_mean": global_mean,
            "user_ids": user_ids, "item_ids": item_ids,
        }
        with open(base / "models" / "svd_model.pkl", "wb") as f:
            pickle.dump(state, f)
        print("Model saved to models/svd_model.pkl")

    return state, rmse, mae


if __name__ == "__main__":
    train()
