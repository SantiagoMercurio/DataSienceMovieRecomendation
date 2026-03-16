# Recommendation system
<img width="1135" height="910" alt="image" src="https://github.com/user-attachments/assets/4694c88b-1348-41dc-8cc5-15bbc9658107" />

Collaborative filtering (SVD-style matrix factorization) on ratings to recommend items. Uses MovieLens 100k (auto-downloaded from GroupLens) or your own `data/ratings.csv`. Evaluation: RMSE, MAE, Hit@K, NDCG@K.

---

## Proof it works

After running `train.py` and `evaluate.py` you get metrics like:

- **RMSE**: 1.06  
- **MAE**: 0.86  
- **Hit@10**: 0.68  
- **NDCG@10**: 0.68  

These are stored in [reports/metrics_summary.txt](reports/metrics_summary.txt).

Pipeline: `python src/train.py` → `python src/evaluate.py` → `python src/recommend.py <user_id> [n]`

---

## Dataset

- **Source:** MovieLens 100k (943 users, 1,682 movies, 100,000 ratings).  
- **Default:** downloaded automatically from GroupLens on first run (if no local CSV).  
- **Optional:** use your own `data/ratings.csv` with columns `user_id`, `item_id`, `rating` (or `userId`, `movieId`, `rating`).

---

## Algorithm (how it works)

- We build a **user–item rating matrix** and fill missing cells with the global mean rating.  
- We apply **TruncatedSVD** to factorize the matrix into user factors and item factors.  
- To score a movie for a given user we combine that user’s factors with each item’s factors and get a predicted rating.  
- Recommendations are the movies with the highest predicted rating that the user has not rated yet.  

This is a classic **collaborative filtering** approach using matrix factorization (no deep learning, just linear algebra and scikit-learn).

---

## How to run

From the project root (`02_recomendacion/`):

```bash
pip install -r requirements.txt
python src/train.py
python src/evaluate.py
python src/recommend.py 1 10
```

- `train.py` trains the SVD-style model and saves it to `models/`. Writes RMSE/MAE to `reports/metrics_summary.txt`.
- `evaluate.py` loads the model, runs ranking evaluation, and appends Hit@10 and NDCG@10 to `reports/metrics_summary.txt`.
- `recommend.py <user_id> [n]` prints top-`n` recommended item IDs for that user (default n=10).

---

### How to run the Streamlit demo

From the same project root:

```bash
cd 02_recomendacion
streamlit run app/streamlit_app.py
```

- **By user id** tab: enter a user id and get a top-N list of recommended item ids + titles.  
- **By movie title** tab: type (or pick) a movie title and see the most similar movies based on item factors.

---

## Results

- **reports/metrics_summary.txt** – RMSE, MAE, Hit@10, NDCG@10.

---

## Business insights (MovieLens)

- Only a small fraction of users generate most of the ratings (heavy users vs casual users).  
- A handful of movies receive a very large number of ratings (popularity long tail).  
- Ratings are generally positive (more 4s and 5s than low scores), so evaluation needs ranking metrics, not only accuracy on raw ratings.

These insights come directly from the EDA notebook and can be extended with more plots (e.g. per-genre stats if metadata is added).

---

## Project structure

```
02_recomendacion/
├── data/           # Optional ratings.csv
├── models/         # svd_model.pkl after train.py
├── notebooks/      # EDA and modeling
├── reports/        # metrics_summary.txt
├── src/
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   └── recommend.py
├── requirements.txt
└── README.md
```
