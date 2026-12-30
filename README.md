# Collaborative Filtering Recommendation (Movie Recommender)

Recommends movies based on 100,000 ratings from 943 users with Singular Value Decomposition (SVD), including instant recommendations for brand-new users.

## Example

```python
recommend_for_new_user({"Star Wars": 5, "Terminator, The": 5, "Alien (1979)": 5, "English Patient": 1})
```

A user who likes science fiction is offered *Return of the Jedi*, *Raiders of the Lost Ark* and *Terminator 2*, without retraining the model.

## Results on held-out ratings

| Method | RMSE | MAE | Precision@10 |
|---|---|---|---|
| Overall mean | 1.126 | 0.944 | – |
| User + movie averages | 0.945 | 0.746 | 7.2% |
| User-based filtering | 0.927 | 0.724 | 6.2% |
| Item-based filtering | **0.912** | **0.711** | 8.1% |
| **SVD (5 factors)** | 0.925 | 0.725 | **11.1%** |
| Most popular movies (not personalised) | – | – | 13.1% |

- SVD gives the best top-10 list of the personalised methods, while item-based filtering predicts single ratings most accurately
- Popularity is a strong reference point, partly because users mostly rate popular films. It shows the same 52 films to everyone, while SVD uses 171
- For new users, recommendations start with well-loved films and become more personal as ratings are added

![Model comparison](images/model_comparison.png)
![SVD tuning](images/svd_tuning.png)

## Workflow

1. **Quality checks** – 18 films listed under two ids merged
2. **EDA** – rating distribution, sparsity (93.6% empty), long tail, genres
3. **Split** – 70% training, 10% validation, 20% test for each user
4. **User-item matrix** – centred with regularised user and movie effects
5. **Training** – averages, user-based, item-based and SVD
6. **Tuning** – number of factors and gain on the validation set
7. **Evaluation** – RMSE, MAE, precision and recall at 10
8. **Recommendations** – for existing users and for new users by projection

## Run it

The dataset is not included, because the MovieLens licence does not allow redistribution. See [data/README.md](data/README.md) for the file you need, then run:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/movie_recommender.ipynb
```

**Tech stack:** Python, pandas, NumPy, SciPy, scikit-learn, Matplotlib, seaborn
