"""
Phase 2: Memory-Based Collaborative Filtering (User-User and Item-Item)
Includes:
- Pure NumPy manual Cosine Similarity implementation (no sklearn pairwise)
- Train-test split (80/20, random_state=42)
- User-User Collaborative Filtering (Top-30 neighbors, mean-centered deviation)
- Item-Item Collaborative Filtering (Top-30 neighbors, adjusted similarity)
- Test RMSE comparison & Top 5 recommendations similar to "Toy Story (1995)"
"""

import time
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

def manual_cosine_similarity(matrix: np.ndarray) -> np.ndarray:
    """
    Computes pairwise cosine similarity between row vectors of a 2D matrix
    strictly using pure NumPy (np.dot and np.linalg.norm).
    
    Formula:
        cos_sim(u, v) = (u . v) / (||u||_2 * ||v||_2)
    """
    # Compute L2 norms along rows: shape (N, 1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # Prevent division by zero for unrated zero vectors
    norms = np.where(norms == 0, 1e-9, norms)
    # Normalize rows
    normalized = matrix / norms
    # Matrix product of normalized rows gives full pairwise cosine similarity matrix
    sim_matrix = np.dot(normalized, normalized.T)
    # Clip numerical precision artifacts into [-1.0, 1.0]
    return np.clip(sim_matrix, -1.0, 1.0)


def compute_rmse(actuals: np.ndarray, predictions: np.ndarray) -> float:
    """Computes Root Mean Squared Error (RMSE) between actual and predicted ratings."""
    return float(np.sqrt(np.mean((actuals - predictions) ** 2)))


def main():
    start_time = time.time()
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / 'data'

    print("==========================================================================")
    print("   CINEMATCH: PHASE 2 - MEMORY-BASED COLLABORATIVE FILTERING             ")
    print("==========================================================================")

    # 1. Load Data
    movies_df = pd.read_csv(data_dir / 'movies.csv')
    ratings_df = pd.read_csv(data_dir / 'ratings.csv')
    df_merged = pd.merge(ratings_df, movies_df, on='movieId', how='inner')

    print(f"Total ratings loaded : {len(df_merged):,}")
    print(f"Unique users         : {df_merged['userId'].nunique():,}")
    print(f"Unique movies        : {df_merged['movieId'].nunique():,}")

    # 2. 80/20 Train-Test Split (random_state=42)
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(df_merged, test_size=0.20, random_state=42)
    print(f"\nTrain set size       : {len(train_df):,} ratings (80%)")
    print(f"Test set size        : {len(test_df):,} ratings (20%)")

    # Map user IDs and movie IDs to continuous 0-based indices
    unique_users = sorted(df_merged['userId'].unique())
    unique_movies = sorted(df_merged['movieId'].unique())
    user2idx = {u: i for i, u in enumerate(unique_users)}
    idx2user = {i: u for i, u in enumerate(unique_users)}
    movie2idx = {m: i for i, m in enumerate(unique_movies)}
    idx2movie = {i: m for i, m in enumerate(unique_movies)}

    movie2title = dict(zip(movies_df['movieId'], movies_df['title']))
    title2movie = dict(zip(movies_df['title'], movies_df['movieId']))

    num_users = len(unique_users)
    num_movies = len(unique_movies)

    # 3. Build Training Utility Matrix R_train (shape: num_users x num_movies)
    # Using 0.0 to represent unobserved entries
    R_train = np.zeros((num_users, num_movies), dtype=np.float32)
    for _, row in train_df.iterrows():
        u_idx = user2idx[row['userId']]
        m_idx = movie2idx[row['movieId']]
        R_train[u_idx, m_idx] = row['rating']

    global_mean = float(train_df['rating'].mean())
    print(f"Global training mean rating: {global_mean:.3f}")

    # Compute User means on observed training ratings
    user_counts = (R_train > 0).sum(axis=1)
    user_sums = R_train.sum(axis=1)
    user_means = np.where(user_counts > 0, user_sums / np.maximum(user_counts, 1), global_mean)

    # Compute Movie means on observed training ratings
    movie_counts = (R_train > 0).sum(axis=0)
    movie_sums = R_train.sum(axis=0)
    movie_means = np.where(movie_counts > 0, movie_sums / np.maximum(movie_counts, 1), global_mean)

    # -------------------------------------------------------------------------
    # 4. User-User Collaborative Filtering
    # -------------------------------------------------------------------------
    print("\n--------------------------------------------------------------------------")
    print(" [1/2] Computing User-User Collaborative Filtering...")
    print("--------------------------------------------------------------------------")
    t0 = time.time()

    # Mean-center user vectors: (r_ui - user_mean) for rated items; 0 for unrated
    R_user_centered = np.zeros_like(R_train)
    for u in range(num_users):
        mask = R_train[u] > 0
        R_user_centered[u, mask] = R_train[u, mask] - user_means[u]

    # Manual Cosine Similarity on user-centered vectors (Pure NumPy)
    user_sim_matrix = manual_cosine_similarity(R_user_centered)
    np.fill_diagonal(user_sim_matrix, 0.0)  # zero out self-similarity
    print(f" User similarity matrix computed: {user_sim_matrix.shape} in {time.time() - t0:.2f}s")

    # Predict test ratings using Top-K users
    K_USERS = 30
    user_preds = []
    test_actuals = test_df['rating'].values

    test_u_indices = [user2idx[u] for u in test_df['userId']]
    test_m_indices = [movie2idx[m] for m in test_df['movieId']]

    # Pre-extract movie ratings by user: for quick lookup
    # Movie m rated by which users?
    movie_raters = [np.where(R_train[:, m] > 0)[0] for m in range(num_movies)]

    for u_idx, m_idx in zip(test_u_indices, test_m_indices):
        raters = movie_raters[m_idx]
        if len(raters) == 0:
            pred = user_means[u_idx]
        else:
            sims = user_sim_matrix[u_idx, raters]
            # Consider only positive correlation
            pos_mask = sims > 0
            pos_raters = raters[pos_mask]
            pos_sims = sims[pos_mask]

            if len(pos_sims) == 0:
                pred = user_means[u_idx]
            else:
                if len(pos_sims) > K_USERS:
                    top_k_idx = np.argpartition(pos_sims, -K_USERS)[-K_USERS:]
                    pos_sims = pos_sims[top_k_idx]
                    pos_raters = pos_raters[top_k_idx]

                devs = R_train[pos_raters, m_idx] - user_means[pos_raters]
                sim_sum = np.sum(np.abs(pos_sims))
                if sim_sum > 0:
                    pred = user_means[u_idx] + (np.dot(pos_sims, devs) / sim_sum)
                else:
                    pred = user_means[u_idx]

        user_preds.append(np.clip(pred, 0.5, 5.0))

    user_preds = np.array(user_preds)
    user_rmse = compute_rmse(test_actuals, user_preds)
    print(f" User-User CF Test RMSE (k={K_USERS}) : {user_rmse:.4f}")

    # -------------------------------------------------------------------------
    # 5. Item-Item Collaborative Filtering
    # -------------------------------------------------------------------------
    print("\n--------------------------------------------------------------------------")
    print(" [2/2] Computing Item-Item Collaborative Filtering...")
    print("--------------------------------------------------------------------------")
    t0 = time.time()

    # Mean-center item vectors (columns): (r_ui - movie_mean) for rated; 0 for unrated
    R_item_centered = np.zeros_like(R_train)
    for m in range(num_movies):
        mask = R_train[:, m] > 0
        R_item_centered[mask, m] = R_train[mask, m] - movie_means[m]

    # Transpose so rows are items: shape (num_movies, num_users)
    item_vectors = R_item_centered.T
    item_sim_matrix = manual_cosine_similarity(item_vectors)
    np.fill_diagonal(item_sim_matrix, 0.0)  # zero out self-similarity
    print(f" Item similarity matrix computed: {item_sim_matrix.shape} in {time.time() - t0:.2f}s")

    # Predict test ratings using Top-K items
    K_ITEMS = 30
    item_preds = []

    # Pre-extract user rated items: for quick lookup
    user_rated_items = [np.where(R_train[u, :] > 0)[0] for u in range(num_users)]

    for u_idx, m_idx in zip(test_u_indices, test_m_indices):
        rated_items = user_rated_items[u_idx]
        if len(rated_items) == 0:
            pred = movie_means[m_idx]
        else:
            sims = item_sim_matrix[m_idx, rated_items]
            pos_mask = sims > 0
            pos_items = rated_items[pos_mask]
            pos_sims = sims[pos_mask]

            if len(pos_sims) == 0:
                pred = movie_means[m_idx]
            else:
                if len(pos_sims) > K_ITEMS:
                    top_k_idx = np.argpartition(pos_sims, -K_ITEMS)[-K_ITEMS:]
                    pos_sims = pos_sims[top_k_idx]
                    pos_items = pos_items[top_k_idx]

                devs = R_train[u_idx, pos_items] - movie_means[pos_items]
                sim_sum = np.sum(np.abs(pos_sims))
                if sim_sum > 0:
                    pred = movie_means[m_idx] + (np.dot(pos_sims, devs) / sim_sum)
                else:
                    pred = movie_means[m_idx]
        item_preds.append(np.clip(pred, 0.5, 5.0))

    item_preds = np.array(item_preds)
    item_rmse = compute_rmse(test_actuals, item_preds)
    print(f" Item-Item CF Test RMSE (k={K_ITEMS}) : {item_rmse:.4f}")

    # -------------------------------------------------------------------------
    # 6. Sample Similarity Check: Top 5 Similar Movies to "Toy Story (1995)"
    # -------------------------------------------------------------------------
    toy_story_id = 1
    toy_story_title = "Toy Story (1995)"
    print("\n--------------------------------------------------------------------------")
    print(f" Sample Similarity Check: Top 5 Movies Similar to '{toy_story_title}'")
    print("--------------------------------------------------------------------------")

    if toy_story_id in movie2idx:
        ts_idx = movie2idx[toy_story_id]
        ts_sims = item_sim_matrix[ts_idx].copy()
        top_sim_indices = np.argsort(ts_sims)[::-1][:5]

        print(f"{'Rank':<6}{'Cosine Sim':<14}{'Movie ID':<10}{'Title'}")
        print("-" * 75)
        for rank, sim_idx in enumerate(top_sim_indices, start=1):
            m_id = idx2movie[sim_idx]
            m_title = movie2title.get(m_id, "Unknown Title")
            sim_score = ts_sims[sim_idx]
            print(f"{rank:<6}{sim_score:<14.4f}{m_id:<10}{m_title}")
    else:
        print(f" Movie '{toy_story_title}' (id={toy_story_id}) not found.")

    # -------------------------------------------------------------------------
    # 7. Summary Comparison
    # -------------------------------------------------------------------------
    print("\n==========================================================================")
    print("                     PHASE 2 MODEL COMPARISON                             ")
    print("==========================================================================")
    print(f" {'Algorithm':<28} | {'k Neighbors':<12} | {'Test RMSE':<10} | {'Status'}")
    print("-" * 65)
    print(f" {'User-User Collaborative Filtering':<28} | {K_USERS:<12} | {user_rmse:<10.4f} | {'Evaluated'}")
    print(f" {'Item-Item Collaborative Filtering':<28} | {K_ITEMS:<12} | {item_rmse:<10.4f} | {'Evaluated'}")
    diff = user_rmse - item_rmse
    winner = "Item-Item CF" if diff > 0 else "User-User CF"
    print("-" * 65)
    print(f" Performance Delta: {abs(diff):.4f} (Advantage: {winner})")
    print(f" Total Execution Time: {time.time() - start_time:.2f} seconds")
    print("==========================================================================")

if __name__ == "__main__":
    main()
