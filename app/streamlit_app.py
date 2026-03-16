# -*- coding: utf-8 -*-
"""
Small Streamlit app:
- Tab 1: recommendations by user id.
- Tab 2: similar movies by title using item factors.
Run from project root with:
    streamlit run app/streamlit_app.py
"""
from pathlib import Path

import streamlit as st

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from recommend import recommend, similar_movies  # noqa: E402
from prepare_data import load_ratings, load_movie_titles  # noqa: E402


st.title("Movie recommendation")
st.write(
    "This app uses collaborative filtering (matrix factorization) "
    "to suggest movies either for a given user id or for a given movie title."
)

df = load_ratings()
titles_df = load_movie_titles()
id_to_title = (
    dict(zip(titles_df["item_id"].astype(str), titles_df["title"]))
    if not titles_df.empty
    else {}
)

tab_user, tab_movie = st.tabs(["By user id", "By movie title"])

with tab_user:
    st.subheader("Recommendations by user id")
    user_ids = sorted(df["user_id"].unique().tolist())
    default_user = user_ids[0] if user_ids else "1"
    user_id = st.text_input(
        "User id (as in MovieLens / ratings.csv)", value=str(default_user), key="user"
    )
    top_n = st.slider(
        "How many recommendations?", min_value=3, max_value=20, value=10, key="n_user"
    )
    if st.button("Get recommendations", key="btn_user"):
        recs = recommend(user_id, n=top_n)
        if not recs:
            st.warning("No recommendations for this user (maybe not enough ratings).")
        else:
            titles = [id_to_title.get(str(i), str(i)) for i in recs]
            st.subheader(f"Top {top_n} items for user {user_id}")
            st.dataframe({"item_id": recs, "title": titles})

with tab_movie:
    st.subheader("Similar movies by title")
    popular_titles = (
        sorted(titles_df["title"].unique().tolist())[:300] if not titles_df.empty else []
    )

    col_left, col_right = st.columns([2, 1])

    with col_left:
        query = st.text_input(
            "Type part of a movie title (e.g. 'Toy Story')",
            value="Toy Story" if not popular_titles else popular_titles[0],
            key="movie_query",
        )
        top_n_sim = st.slider(
            "How many similar movies?", min_value=3, max_value=30, value=10, key="n_movie"
        )
        if st.button("Find similar movies", key="btn_movie"):
            sims = similar_movies(query, n=top_n_sim)
            if not sims:
                st.warning("No match found for that title (or no metadata available).")
            else:
                st.dataframe(sims)

    with col_right:
        if popular_titles:
            st.caption("Some movies you can try:")
            import pandas as pd  # local import to keep top clean

            sidebar_df = pd.DataFrame({"title": popular_titles})
            # Show as a small scrollable table, roughly 10 rows tall
            st.dataframe(sidebar_df, height=260)

