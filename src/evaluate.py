# -*- coding: utf-8 -*-
"""
Compute RMSE/MAE and ranking metrics (Hit@K, NDCG@K) using the saved model.
"""
import pickle
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import load_ratings


def hit_rate_at_k(state, df, k=10, test_frac=0.2):
    item_ids = state["item_ids"]
    np.random.seed(42)
    df = df.sample(frac=1)
    n_test = int(len(df) * test_frac)
    train_df = df.iloc[n_test:]
    test_df = df.iloc[:n_test]
    U, Vt = state["U"], state["Vt"]
    gm = state["global_mean"]
    ui = state["user_ids"]
    hits = 0
    total = 0
    for uid in test_df["user_id"].unique():
        try:
            i = ui.index(uid)
        except ValueError:
            continue
        scores = gm + U[i] @ Vt
        rated_train = set(train_df[train_df["user_id"] == uid]["item_id"])
        order = [j for j in range(len(item_ids)) if item_ids[j] not in rated_train]
        order.sort(key=lambda j: scores[j], reverse=True)
        top_k = [item_ids[j] for j in order[:k]]
        test_items = set(test_df[test_df["user_id"] == uid]["item_id"])
        if any(x in test_items for x in top_k):
            hits += 1
        total += 1
    return hits / total if total else 0


def ndcg_at_k(state, df, k=10, test_frac=0.2):
    item_ids = state["item_ids"]
    np.random.seed(42)
    df = df.sample(frac=1)
    n_test = int(len(df) * test_frac)
    train_df = df.iloc[n_test:]
    test_df = df.iloc[:n_test]
    U, Vt = state["U"], state["Vt"]
    gm = state["global_mean"]
    ui = state["user_ids"]
    dcg_sum = idcg_sum = n = 0
    for uid in test_df["user_id"].unique():
        try:
            i = ui.index(uid)
        except ValueError:
            continue
        scores = gm + U[i] @ Vt
        rated_train = set(train_df[train_df["user_id"] == uid]["item_id"])
        order = [j for j in range(len(item_ids)) if item_ids[j] not in rated_train]
        order.sort(key=lambda j: scores[j], reverse=True)
        top_k = [(item_ids[j], scores[j]) for j in order[:k]]
        test_ratings = dict(zip(test_df[test_df["user_id"] == uid]["item_id"], test_df[test_df["user_id"] == uid]["rating"]))
        rels = [test_ratings.get(iid, 0) for iid, _ in top_k]
        dcg = sum((2 ** r - 1) / np.log2(ii + 2) for ii, r in enumerate(rels))
        ideal = sorted(rels, reverse=True)[:k]
        idcg = sum((2 ** r - 1) / np.log2(ii + 2) for ii, r in enumerate(ideal))
        dcg_sum += dcg
        idcg_sum += idcg if idcg > 0 else 1
        n += 1
    return dcg_sum / idcg_sum if n and idcg_sum else 0


def run_evaluation():
    base = Path(__file__).resolve().parent.parent
    path = base / "models" / "svd_model.pkl"
    if not path.exists():
        print("Run train.py first.")
        return
    with open(path, "rb") as f:
        state = pickle.load(f)
    df = load_ratings()
    k = 10
    hit = hit_rate_at_k(state, df, k=k)
    ndcg = ndcg_at_k(state, df, k=k)
    print(f"Hit@{k}: {hit:.4f} | NDCG@{k}: {ndcg:.4f}")
    reports_dir = base / "reports"
    reports_dir.mkdir(exist_ok=True)
    with open(reports_dir / "metrics_summary.txt", "a") as f:
        f.write(f"Hit@{k}: {hit:.4f}\nNDCG@{k}: {ndcg:.4f}\n")
    print("Updated reports/metrics_summary.txt")
    return hit, ndcg


if __name__ == "__main__":
    run_evaluation()
