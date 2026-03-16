# -*- coding: utf-8 -*-
"""
Given a user id, return top-N recommended items (excluding already rated).
"""
import pickle
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import load_ratings


def load_model():
    base = Path(__file__).resolve().parent.parent
    path = base / "models" / "svd_model.pkl"
    if not path.exists():
        raise FileNotFoundError("Run train.py first.")
    with open(path, "rb") as f:
        return pickle.load(f)


def recommend(user_id, n=10, exclude_rated=True):
    state = load_model()
    U = state["U"]
    Vt = state["Vt"]
    global_mean = state["global_mean"]
    user_ids = state["user_ids"]
    item_ids = state["item_ids"]
    try:
        i = user_ids.index(str(user_id))
    except ValueError:
        return []
    scores = global_mean + U[i] @ Vt
    if exclude_rated:
        df = load_ratings()
        rated = set(df[df["user_id"] == str(user_id)]["item_id"].astype(str))
        order = [j for j in range(len(item_ids)) if item_ids[j] not in rated]
    else:
        order = list(range(len(item_ids)))
    order.sort(key=lambda j: scores[j], reverse=True)
    return [item_ids[j] for j in order[:n]]


if __name__ == "__main__":
    uid = sys.argv[1] if len(sys.argv) > 1 else "1"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    recs = recommend(uid, n=n)
    print(f"Top-{n} for user {uid}:", recs[:n])
