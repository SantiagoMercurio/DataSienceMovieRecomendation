# Recommendation system

Collaborative filtering (SVD) on ratings to recommend items. Uses MovieLens 100k (auto-downloaded from GroupLens) or your own data/ratings.csv. Evaluation: RMSE, Hit@K, NDCG@K.

---

## Proof it works

After running `train.py` and `evaluate.py` you get metrics like:

- **RMSE / MAE** – rating prediction error
- **Hit@10** – share of users for whom at least one test item appears in top-10 recommendations
- **NDCG@10** – ranking quality

Example: [reports/metrics_summary.txt](reports/metrics_summary.txt)

Pipeline: `python src/train.py` → `python src/evaluate.py` → `python src/recommend.py <user_id> [n]`

---

## Dataset

- **Default:** MovieLens 100k is downloaded automatically from GroupLens on first run (if no local CSV).
- **Optional:** Put your own `data/ratings.csv` with columns `user_id`, `item_id`, `rating` (or `userId`, `movieId`, `rating`).

## How to run

From the project root (`02_recomendacion/`):

```bash
pip install -r requirements.txt
python src/train.py
python src/evaluate.py
python src/recommend.py 1 10
```

- `train.py` trains SVD and saves the model to `models/`. Writes RMSE/MAE to `reports/metrics_summary.txt`.
- `evaluate.py` loads the model, runs on the test set, and appends Hit@10 and NDCG@10 to `reports/metrics_summary.txt`.
- `recommend.py <user_id> [n]` prints top-`n` recommended item IDs for that user (default n=10).

## Results

- **reports/metrics_summary.txt** – RMSE, MAE, Hit@10, NDCG@10.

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
