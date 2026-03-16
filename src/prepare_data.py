# -*- coding: utf-8 -*-
"""
Load ratings and (optionally) movie titles.
Ratings come either from a local CSV in data/ or from MovieLens 100k (downloaded).
"""
import pandas as pd
from pathlib import Path


def load_ratings():
    base = Path(__file__).resolve().parent.parent
    csv_path = base / "data" / "ratings.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        cols = [c for c in ["user_id", "userId"] if c in df.columns]
        df = df.rename(columns={cols[0]: "user_id"}) if cols else df
        cols = [c for c in ["item_id", "movieId"] if c in df.columns]
        df = df.rename(columns={cols[0]: "item_id"}) if cols else df
        df = df[["user_id", "item_id", "rating"]].dropna()
        df["user_id"] = df["user_id"].astype(str)
        df["item_id"] = df["item_id"].astype(str)
        return df

    # MovieLens 100k: try to download raw ratings file
    try:
        url = "https://files.grouplens.org/datasets/movielens/ml-100k/u.data"
        df = pd.read_csv(
            url,
            sep="\t",
            header=None,
            names=["user_id", "item_id", "rating", "timestamp"],
        )
        df = df[["user_id", "item_id", "rating"]]
        df["user_id"] = df["user_id"].astype(str)
        df["item_id"] = df["item_id"].astype(str)
        return df
    except Exception as e:
        raise FileNotFoundError(
            "No data/ratings.csv found and could not download MovieLens. "
            "Add data/ratings.csv with columns user_id, item_id, rating."
        ) from e


def load_movie_titles():
    """
    Return a DataFrame with item_id and title.
    Tries local data/movies.csv first, then MovieLens 100k u.item.
    """
    base = Path(__file__).resolve().parent.parent
    csv_path = base / "data" / "movies.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        # Accept common column names
        cols = [c for c in ["item_id", "movieId"] if c in df.columns]
        if cols:
            df = df.rename(columns={cols[0]: "item_id"})
        if "title" not in df.columns:
            raise ValueError("movies.csv must contain a 'title' column.")
        df = df[["item_id", "title"]].dropna()
        df["item_id"] = df["item_id"].astype(str)
        return df

    # MovieLens 100k metadata file
    try:
        url = "https://files.grouplens.org/datasets/movielens/ml-100k/u.item"
        df = pd.read_csv(
            url,
            sep="|",
            header=None,
            encoding="latin-1",
            names=[
                "item_id",
                "title",
                "release_date",
                "video_release_date",
                "imdb_url",
            ]
            + [f"col_{i}" for i in range(19)],
        )
        df = df[["item_id", "title"]]
        df["item_id"] = df["item_id"].astype(str)
        return df
    except Exception:
        # Titles are nice to have but not strictly required
        return pd.DataFrame(columns=["item_id", "title"])


def get_user_item_matrix(df=None):
    """Return pivot table (users x items), user_ids, item_ids."""
    if df is None:
        df = load_ratings()
    pivot = df.pivot_table(index="user_id", columns="item_id", values="rating")
    return pivot, pivot.index.tolist(), pivot.columns.tolist()
