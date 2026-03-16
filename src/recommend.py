# -*- coding: utf-8 -*-
"""
Recommendation helpers.
- recommend(user_id): top-N items for a user.
- similar_movies(title): items with similar latent factors to a given movie title.
"""
import math
import pickle
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import load_ratings, load_movie_titles  # noqa: E402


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


def _cosine(a, b):
    num = float((a * b).sum())
    den = math.sqrt(float((a * a).sum())) * math.sqrt(float((b * b).sum()))
    return num / den if den else 0.0


def similar_movies(title_query, n=10):
    """
    Given a (partial) movie title, return up to N similar movies based on item factors.
    Returns a list of dicts: {item_id, title, similarity}.
    """
    state = load_model()
    item_ids = state["item_ids"]
    Vt = state["Vt"]  # shape (factors, items)
    item_factors = Vt.T  # (items, factors)

    titles_df = load_movie_titles()
    if titles_df.empty:
        return []

    # Find best match for the query
    mask = titles_df["title"].str.contains(title_query, case=False, na=False)
    matches = titles_df[mask]
    if matches.empty:
        return []
    target_row = matches.iloc[0]
    target_id = str(target_row["item_id"])

    try:
        idx = item_ids.index(target_id)
    except ValueError:
        return []

    v = item_factors[idx]
    sims = []
    for j, iid in enumerate(item_ids):
        if j == idx:
            continue
        sim = _cosine(v, item_factors[j])
        sims.append((iid, sim))
    sims.sort(key=lambda x: x[1], reverse=True)

    id_to_title = dict(zip(titles_df["item_id"].astype(str), titles_df["title"]))
    out = []
    for iid, sim in sims[:n]:
        out.append(
            {
                "item_id": iid,
                "title": id_to_title.get(str(iid), str(iid)),
                "similarity": round(float(sim), 4),
            }
        )
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--similar":
        query = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else "Toy Story"
        res = similar_movies(query, n=10)
        print(f"Similar to '{query}':")
        for r in res:
            print(r)
    else:
        uid = sys.argv[1] if len(sys.argv) > 1 else "1"
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        recs = recommend(uid, n=n)
        print(f"Top-{n} for user {uid}:", recs[:n])

