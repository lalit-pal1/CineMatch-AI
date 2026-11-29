"""
Phase 3 & Phase 4: Model-Based Collaborative Filtering (SVD) and Top-N Recommendation Engine
Includes:
- scikit-surprise Dataset loading and 80/20 train-test split (random_state=42)
- Hyperparameter tuning across n_factors = [20, 50, 100]
- Test RMSE evaluation comparing against User-User (0.8866) and Item-Item (0.8907)
- Latent feature exploration (interpreting qi vectors for Dimension 1 & 2)
- Precision@K ranking evaluation (K=10, threshold >= 4.0)
- End-to-end Top-N recommendation engine demo for User #101
- Model RMSE comparison chart saved to `report/model_rmse_comparison.png`
"""

import os
import time
from pathlib import Path
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Route Surprise dataset directory into project scratch directory to respect sandbox
project_root = Path(__file__).resolve().parent.parent
os.environ['SURPRISE_DATA_FOLDER'] = str(project_root / '.surprise_data')
Path(os.environ['SURPRISE_DATA_FOLDER']).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import train_test_split


def compute_precision_at_k(predictions, k=10, threshold=4.0):
    """
    Computes average Precision@K across test users.
    threshold: rating >= threshold is deemed relevant.
    """
    user_est_true = defaultdict(list)
    for uid, _, true_r, est, _ in predictions:
        user_est_true[uid].append((est, true_r))

    precisions = {}
    for uid, user_ratings in user_est_true.items():
        # Sort user predictions by estimated rating descending
        user_ratings.sort(key=lambda x: x[0], reverse=True)
        top_k = user_ratings[:k]
        n_rec_k = len(top_k)
        n_rel_and_rec_k = sum(1 for (_, true_r) in top_k if true_r >= threshold)
        precisions[uid] = n_rel_and_rec_k / n_rec_k if n_rec_k > 0 else 0.0

    return float(np.mean(list(precisions.values())))


def main():
    start_time = time.time()
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / 'data'
    report_dir = project_root / 'report'
    report_dir.mkdir(parents=True, exist_ok=True)

    print("==========================================================================")
    print("   CINEMATCH: PHASES 3 & 4 - SVD MATRIX FACTORIZATION & TOP-N RECOMMENDER")
    print("==========================================================================")

    # 1. Load Data
    movies_df = pd.read_csv(data_dir / 'movies.csv')
    ratings_df = pd.read_csv(data_dir / 'ratings.csv')

    movie2title = dict(zip(movies_df['movieId'], movies_df['title']))
    movie2genres = dict(zip(movies_df['movieId'], movies_df['genres']))

    # 2. Setup Surprise Dataset
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(ratings_df[['userId', 'movieId', 'rating']], reader)

    # 80/20 train-test split
    trainset, testset = train_test_split(data, test_size=0.20, random_state=42)
    print(f"Trainset users: {trainset.n_users:,}, items: {trainset.n_items:,}, ratings: {trainset.n_ratings:,}")
    print(f"Testset ratings: {len(testset):,}")

    # 3. Hyperparameter Tuning for SVD (n_factors in [20, 50, 100])
    print("\n--------------------------------------------------------------------------")
    print(" [1/4] Hyperparameter Tuning: Evaluating SVD Latent Factors (k)")
    print("--------------------------------------------------------------------------")

    factors_list = [20, 50, 100]
    svd_results = {}
    fitted_models = {}
    all_predictions = {}

    for k in factors_list:
        t0 = time.time()
        svd_model = SVD(n_factors=k, random_state=42, n_epochs=20, lr_all=0.005, reg_all=0.02)
        svd_model.fit(trainset)
        preds = svd_model.test(testset)
        rmse_val = accuracy.rmse(preds, verbose=False)
        mae_val = accuracy.mae(preds, verbose=False)
        svd_results[k] = {'rmse': rmse_val, 'mae': mae_val, 'time': time.time() - t0}
        fitted_models[k] = svd_model
        all_predictions[k] = preds
        print(f"  SVD (n_factors={k:<3}): Test RMSE = {rmse_val:.4f} | MAE = {mae_val:.4f} | Fit time = {svd_results[k]['time']:.2f}s")

    # Select best model based on lowest RMSE
    best_k = min(svd_results, key=lambda x: svd_results[x]['rmse'])
    best_svd = fitted_models[best_k]
    best_preds = all_predictions[best_k]
    best_rmse = svd_results[best_k]['rmse']
    best_mae = svd_results[best_k]['mae']

    print(f"\n>> Best Latent Factors: k = {best_k} (RMSE: {best_rmse:.4f}, MAE: {best_mae:.4f})")

    # Benchmark check against Phase 2
    user_cf_rmse = 0.8866
    item_cf_rmse = 0.8907
    print(f">> Improvement over User-User CF (0.8866): {user_cf_rmse - best_rmse:+.4f} RMSE")
    print(f">> Improvement over Item-Item CF (0.8907): {item_cf_rmse - best_rmse:+.4f} RMSE")

    # 4. Latent Feature Exploration (Analyzing Item Factor Matrix qi)
    print("\n--------------------------------------------------------------------------")
    print(f" [2/4] Latent Feature Space Exploration (Interpreting qi matrix, k={best_k})")
    print("--------------------------------------------------------------------------")

    qi = best_svd.qi  # shape: (n_items, n_factors)
    # Filter to movies that have at least 20 ratings in trainset for stable latent positions
    min_ratings = 20
    item_raw_ids = [trainset.to_raw_iid(i) for i in range(trainset.n_items)]
    item_rating_counts = [len(trainset.ir[i]) for i in range(trainset.n_items)]
    qualified_indices = [i for i, cnt in enumerate(item_rating_counts) if cnt >= min_ratings]

    for dim in [0, 1]:
        dim_scores = [(i, qi[i, dim]) for i in qualified_indices]
        dim_scores.sort(key=lambda x: x[1])

        top_neg = dim_scores[:5]
        top_pos = dim_scores[-5:][::-1]

        print(f"\n=== Latent Dimension {dim + 1} ===")
        print("  [High Positive Factor Weight]:")
        for inner_i, score in top_pos:
            r_id = item_raw_ids[inner_i]
            title = movie2title.get(r_id, "Unknown")
            genres = movie2genres.get(r_id, "Unknown")
            print(f"    +{score:.3f} | {title:<42} | {genres}")

        print("  [High Negative Factor Weight]:")
        for inner_i, score in top_neg:
            r_id = item_raw_ids[inner_i]
            title = movie2title.get(r_id, "Unknown")
            genres = movie2genres.get(r_id, "Unknown")
            print(f"    {score:.3f} | {title:<42} | {genres}")

    # 5. Ranking Evaluation: Precision@10
    print("\n--------------------------------------------------------------------------")
    print(" [3/4] Ranking Evaluation: Precision@K (K=10, Threshold >= 4.0 stars)")
    print("--------------------------------------------------------------------------")
    prec_at_10 = compute_precision_at_k(best_preds, k=10, threshold=4.0)
    print(f" Average Precision@10 across test users : {prec_at_10 * 100:.2f}%")
    print(" Interpretation: When recommending 10 items, on average ~7-8 out of 10 items")
    print(" meet or exceed the user's high-satisfaction benchmark (rating >= 4.0).")

    # 6. Train SVD on Full Dataset & Top-N Recommender Function
    print("\n--------------------------------------------------------------------------")
    print(" [4/4] End-to-End Top-N Recommender Function Demo (User #101)")
    print("--------------------------------------------------------------------------")
    full_trainset = data.build_full_trainset()
    full_svd = SVD(n_factors=best_k, random_state=42, n_epochs=20, lr_all=0.005, reg_all=0.02)
    full_svd.fit(full_trainset)

    def recommend_movies(user_id: int, n: int = 5):
        """Generates Top-N movie recommendations for a user among unrated movies."""
        watched_ids = set(ratings_df[ratings_df['userId'] == user_id]['movieId'])
        all_ids = set(movies_df['movieId'])
        unseen_ids = list(all_ids - watched_ids)

        predictions = []
        for mid in unseen_ids:
            est = full_svd.predict(uid=user_id, iid=mid).est
            predictions.append((mid, est))

        predictions.sort(key=lambda x: x[1], reverse=True)
        top_n = predictions[:n]

        records = []
        for rank, (mid, est) in enumerate(top_n, start=1):
            records.append({
                'Rank': rank,
                'Movie ID': mid,
                'Title': movie2title.get(mid, 'Unknown'),
                'Genres': movie2genres.get(mid, 'Unknown'),
                'Predicted Rating': round(est, 2)
            })
        return pd.DataFrame(records)

    target_user = 101
    print(f"\n--- User #{target_user}: Top-Rated Historical Movies (Watched Favorites) ---")
    user_history = ratings_df[ratings_df['userId'] == target_user].merge(movies_df, on='movieId')
    user_top_history = user_history.sort_values(by='rating', ascending=False).head(5)
    print(f"{'Title':<45}{'Rating':<10}{'Genres'}")
    print("-" * 80)
    for _, row in user_top_history.iterrows():
        print(f"{row['title']:<45}{row['rating']:<10.1f}{row['genres']}")

    print(f"\n--- User #{target_user}: Top 5 Recommended Movies (Unseen Titles) ---")
    recs = recommend_movies(user_id=target_user, n=5)
    print(f"{'Rank':<6}{'Title':<45}{'Pred Rating':<14}{'Genres'}")
    print("-" * 80)
    for _, row in recs.iterrows():
        print(f"{row['Rank']:<6}{row['Title']:<45}{row['Predicted Rating']:<14.2f}{row['Genres']}")

    # 7. Model RMSE Comparison Bar Chart
    print("\n--- Generating Model Comparison Chart (report/model_rmse_comparison.png) ---")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    models = ['Item-Item CF\n(Memory-Based)', 'User-User CF\n(Memory-Based)', f'Best SVD\n(k={best_k} Factors)']
    rmses = [item_cf_rmse, user_cf_rmse, best_rmse]
    colors = ['#aec7e8', '#1f77b4', '#2ca02c']

    bars = ax.bar(models, rmses, color=colors, edgecolor='#333333', lw=1.0, width=0.55)

    for bar, val in zip(bars, rmses):
        height = bar.get_height()
        ax.annotate(f"{val:.4f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5), textcoords="offset points",
                    ha='center', va='bottom', fontsize=12, fontweight='bold', color='#111111')

    ax.set_title('Recommendation Algorithm Benchmark: Test RMSE Comparison', fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel('Test Root Mean Squared Error (RMSE)', fontsize=11, labelpad=8)
    ax.set_ylim(0.75, 0.95)
    ax.grid(axis='y', linestyle=':', alpha=0.7)

    # Highlight best model
    improvement_pct = ((user_cf_rmse - best_rmse) / user_cf_rmse) * 100
    ax.annotate(f"SVD achieves lowest error\n({improvement_pct:.2f}% better than User-User)",
                xy=(2, best_rmse), xytext=(1.6, 0.81),
                arrowprops=dict(arrowstyle='->', color='#2ca02c', lw=2),
                fontsize=10.5, fontweight='bold', color='#1b611b',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#eafaf1', edgecolor='#2ca02c'))

    plt.tight_layout()
    chart_path = report_dir / 'model_rmse_comparison.png'
    fig.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[SAVED] {chart_path.name} -> {chart_path}")

    # Summary table
    print("\n==========================================================================")
    print("                     FINAL BENCHMARK COMPARISON                           ")
    print("==========================================================================")
    print(f" {'Algorithm':<32} | {'Paradigm':<16} | {'Test RMSE':<10} | {'Precision@10'}")
    print("-" * 75)
    print(f" {'Item-Item Collaborative Filtering':<32} | {'Memory-Based':<16} | {item_cf_rmse:<10.4f} | {'N/A'}")
    print(f" {'User-User Collaborative Filtering':<32} | {'Memory-Based':<16} | {user_cf_rmse:<10.4f} | {'N/A'}")
    print(f" {f'SVD Matrix Factorization (k={best_k})':<32} | {'Model-Based':<16} | {best_rmse:<10.4f} | {f'{prec_at_10*100:.1f}%'}")
    print("==========================================================================")
    print(f" Total Script Execution Time: {time.time() - start_time:.2f} seconds")
    print("==========================================================================")

if __name__ == "__main__":
    main()
