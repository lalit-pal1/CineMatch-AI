"""
CineMatch Production Recommendation Module
Implements User-Based/Item-Based Cosine Similarity and SVD Matrix Factorization
with train-test evaluation (RMSE/MAE) and Top-N recommendation inference.
"""

import os
from pathlib import Path
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

# Configure Surprise data directory safely within project
project_root = Path(__file__).resolve().parent.parent
os.environ['SURPRISE_DATA_FOLDER'] = str(project_root / '.surprise_data')
Path(os.environ['SURPRISE_DATA_FOLDER']).mkdir(parents=True, exist_ok=True)

# Conditional import of Surprise with sklearn TruncatedSVD fallback
SURPRISE_AVAILABLE = False
try:
    from surprise import Dataset, Reader, SVD, accuracy
    from surprise.model_selection import train_test_split as surprise_train_test_split
    SURPRISE_AVAILABLE = True
except Exception:
    SURPRISE_AVAILABLE = False

from sklearn.model_selection import train_test_split
from sklearn.decomposition import TruncatedSVD


def manual_cosine_similarity(matrix: np.ndarray) -> np.ndarray:
    """
    Computes pairwise Cosine Similarity between row vectors of a 2D matrix
    using pure NumPy dot products and L2 norms.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-9, norms)
    normalized = matrix / norms
    sim = np.dot(normalized, normalized.T)
    return np.clip(sim, -1.0, 1.0)


def compute_metrics(actuals: np.ndarray, preds: np.ndarray):
    """Computes RMSE and MAE."""
    diff = actuals - preds
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    return rmse, mae


class CineMatchRecommender:
    def __init__(self, data_dir: Path = None):
        if data_dir is None:
            data_dir = project_root / 'data'
        self.data_dir = Path(data_dir)
        
        self.movies_df = pd.read_csv(self.data_dir / 'movies.csv')
        self.ratings_df = pd.read_csv(self.data_dir / 'ratings.csv')
        self.df_merged = pd.merge(self.ratings_df, self.movies_df, on='movieId', how='inner')

        self.movie2title = dict(zip(self.movies_df['movieId'], self.movies_df['title']))
        self.movie2genres = dict(zip(self.movies_df['movieId'], self.movies_df['genres']))

        self.unique_users = sorted(self.ratings_df['userId'].unique())
        self.unique_movies = sorted(self.movies_df['movieId'].unique())
        self.user2idx = {u: i for i, u in enumerate(self.unique_users)}
        self.idx2user = {i: u for i, u in enumerate(self.unique_users)}
        self.movie2idx = {m: i for i, m in enumerate(self.unique_movies)}
        self.idx2movie = {i: m for i, m in enumerate(self.unique_movies)}

        self.num_users = len(self.unique_users)
        self.num_movies = len(self.unique_movies)
        self.global_mean = float(self.ratings_df['rating'].mean())

        # Fit models on full dataset for immediate inference
        self._fit_full_models()

    def _fit_full_models(self):
        """Precomputes full user/item matrices and trains the SVD model on all ratings."""
        # Full training matrix (User x Movie)
        self.R_full = np.zeros((self.num_users, self.num_movies), dtype=np.float32)
        for _, row in self.ratings_df.iterrows():
            if row['movieId'] in self.movie2idx:
                self.R_full[self.user2idx[row['userId']], self.movie2idx[row['movieId']]] = row['rating']

        # User and movie observed means
        u_counts = (self.R_full > 0).sum(axis=1)
        u_sums = self.R_full.sum(axis=1)
        self.user_means = np.where(u_counts > 0, u_sums / np.maximum(u_counts, 1), self.global_mean)

        m_counts = (self.R_full > 0).sum(axis=0)
        m_sums = self.R_full.sum(axis=0)
        self.movie_means = np.where(m_counts > 0, m_sums / np.maximum(m_counts, 1), self.global_mean)

        # Mean-centered matrices for Cosine Similarity
        R_user_centered = np.zeros_like(self.R_full)
        for u in range(self.num_users):
            mask = self.R_full[u] > 0
            R_user_centered[u, mask] = self.R_full[u, mask] - self.user_means[u]
        self.user_sim_matrix = manual_cosine_similarity(R_user_centered)
        np.fill_diagonal(self.user_sim_matrix, 0.0)

        R_item_centered = np.zeros_like(self.R_full)
        for m in range(self.num_movies):
            mask = self.R_full[:, m] > 0
            R_item_centered[mask, m] = self.R_full[mask, m] - self.movie_means[m]
        self.item_sim_matrix = manual_cosine_similarity(R_item_centered.T)
        np.fill_diagonal(self.item_sim_matrix, 0.0)

        # Pre-calculated raters and rated items lists
        self.movie_raters = [np.where(self.R_full[:, m] > 0)[0] for m in range(self.num_movies)]
        self.user_rated_items = [np.where(self.R_full[u, :] > 0)[0] for u in range(self.num_users)]

        # Fit SVD on full dataset
        if SURPRISE_AVAILABLE:
            reader = Reader(rating_scale=(0.5, 5.0))
            data = Dataset.load_from_df(self.ratings_df[['userId', 'movieId', 'rating']], reader)
            full_trainset = data.build_full_trainset()
            self.svd_model = SVD(n_factors=50, random_state=42, n_epochs=20, lr_all=0.005, reg_all=0.02)
            self.svd_model.fit(full_trainset)
            self.svd_backend = 'surprise'
        else:
            # Fallback using scikit-learn TruncatedSVD
            self.svd_backend = 'sklearn'
            self.tsvd = TruncatedSVD(n_components=50, random_state=42)
            # Impute zeros with user mean in centered matrix
            R_filled = np.zeros_like(self.R_full)
            for u in range(self.num_users):
                for m in range(self.num_movies):
                    if self.R_full[u, m] > 0:
                        R_filled[u, m] = self.R_full[u, m]
                    else:
                        R_filled[u, m] = self.user_means[u]
            self.user_factors = self.tsvd.fit_transform(R_filled)
            self.item_factors = self.tsvd.components_

    def evaluate_all_models(self) -> pd.DataFrame:
        """
        Evaluates User-User CF, Item-Item CF, and SVD on an 80/20 train-test split.
        Returns a benchmark summary DataFrame with RMSE and MAE.
        """
        train_df, test_df = train_test_split(self.df_merged, test_size=0.20, random_state=42)
        test_actuals = test_df['rating'].values

        # Build training utility matrix
        R_tr = np.zeros((self.num_users, self.num_movies), dtype=np.float32)
        for _, row in train_df.iterrows():
            if row['movieId'] in self.movie2idx:
                R_tr[self.user2idx[row['userId']], self.movie2idx[row['movieId']]] = row['rating']

        u_counts = (R_tr > 0).sum(axis=1)
        u_sums = R_tr.sum(axis=1)
        u_means = np.where(u_counts > 0, u_sums / np.maximum(u_counts, 1), self.global_mean)

        m_counts = (R_tr > 0).sum(axis=0)
        m_sums = R_tr.sum(axis=0)
        m_means = np.where(m_counts > 0, m_sums / np.maximum(m_counts, 1), self.global_mean)

        test_u_idx = [self.user2idx[u] for u in test_df['userId']]
        test_m_idx = [self.movie2idx[m] for m in test_df['movieId']]

        # 1. User-User CF
        R_u_cent = np.zeros_like(R_tr)
        for u in range(self.num_users):
            mask = R_tr[u] > 0
            R_u_cent[u, mask] = R_tr[u, mask] - u_means[u]
        u_sim = manual_cosine_similarity(R_u_cent)
        np.fill_diagonal(u_sim, 0.0)

        tr_movie_raters = [np.where(R_tr[:, m] > 0)[0] for m in range(self.num_movies)]
        user_preds = []
        for uid, mid in zip(test_u_idx, test_m_idx):
            raters = tr_movie_raters[mid]
            sims = u_sim[uid, raters]
            pos_mask = sims > 0
            if not np.any(pos_mask):
                pred = u_means[uid]
            else:
                p_sims = sims[pos_mask]
                p_raters = raters[pos_mask]
                if len(p_sims) > 30:
                    topk = np.argpartition(p_sims, -30)[-30:]
                    p_sims = p_sims[topk]
                    p_raters = p_raters[topk]
                devs = R_tr[p_raters, mid] - u_means[p_raters]
                s_sum = np.sum(p_sims)
                pred = u_means[uid] + (np.dot(p_sims, devs) / s_sum) if s_sum > 0 else u_means[uid]
            user_preds.append(np.clip(pred, 0.5, 5.0))
        user_rmse, user_mae = compute_metrics(test_actuals, np.array(user_preds))

        # 2. Item-Item CF
        R_m_cent = np.zeros_like(R_tr)
        for m in range(self.num_movies):
            mask = R_tr[:, m] > 0
            R_m_cent[mask, m] = R_tr[mask, m] - m_means[m]
        i_sim = manual_cosine_similarity(R_m_cent.T)
        np.fill_diagonal(i_sim, 0.0)

        tr_user_rated = [np.where(R_tr[u, :] > 0)[0] for u in range(self.num_users)]
        item_preds = []
        for uid, mid in zip(test_u_idx, test_m_idx):
            items = tr_user_rated[uid]
            sims = i_sim[mid, items]
            pos_mask = sims > 0
            if not np.any(pos_mask):
                pred = m_means[mid]
            else:
                p_sims = sims[pos_mask]
                p_items = items[pos_mask]
                if len(p_sims) > 30:
                    topk = np.argpartition(p_sims, -30)[-30:]
                    p_sims = p_sims[topk]
                    p_items = p_items[topk]
                devs = R_tr[uid, p_items] - m_means[p_items]
                s_sum = np.sum(p_sims)
                pred = m_means[mid] + (np.dot(p_sims, devs) / s_sum) if s_sum > 0 else m_means[mid]
            item_preds.append(np.clip(pred, 0.5, 5.0))
        item_rmse, item_mae = compute_metrics(test_actuals, np.array(item_preds))

        # 3. SVD Evaluation
        if SURPRISE_AVAILABLE:
            reader = Reader(rating_scale=(0.5, 5.0))
            data = Dataset.load_from_df(self.ratings_df[['userId', 'movieId', 'rating']], reader)
            tr, te = surprise_train_test_split(data, test_size=0.20, random_state=42)
            svd_eval = SVD(n_factors=50, random_state=42, n_epochs=20, lr_all=0.005, reg_all=0.02)
            svd_eval.fit(tr)
            preds = svd_eval.test(te)
            svd_rmse = float(accuracy.rmse(preds, verbose=False))
            svd_mae = float(accuracy.mae(preds, verbose=False))
        else:
            # Fallback TruncatedSVD evaluation
            recon = np.dot(self.user_factors, self.item_factors)
            svd_preds = [recon[uid, mid] for uid, mid in zip(test_u_idx, test_m_idx)]
            svd_rmse, svd_mae = compute_metrics(test_actuals, np.array(svd_preds))

        results = [
            {"Algorithm": "User-Based Collaborative Filtering", "Type": "Memory-Based (k=30)", "Test RMSE": round(user_rmse, 4), "Test MAE": round(user_mae, 4)},
            {"Algorithm": "Item-Based Collaborative Filtering", "Type": "Memory-Based (k=30)", "Test RMSE": round(item_rmse, 4), "Test MAE": round(item_mae, 4)},
            {"Algorithm": "SVD Matrix Factorization (k=50)", "Type": "Model-Based (Latent Factors)", "Test RMSE": round(svd_rmse, 4), "Test MAE": round(svd_mae, 4)}
        ]
        return pd.DataFrame(results)

    def get_user_history(self, user_id: int, n: int = 5) -> pd.DataFrame:
        """Retrieves user's top-rated watched movies."""
        user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id].merge(self.movies_df, on='movieId')
        top_watched = user_ratings.sort_values(by=['rating', 'movieId'], ascending=[False, True]).head(n)
        records = []
        for _, row in top_watched.iterrows():
            records.append({
                'Movie ID': row['movieId'],
                'Title': row['title'],
                'Genres': row['genres'],
                'User Rating': float(row['rating'])
            })
        return pd.DataFrame(records)

    def recommend(self, user_id: int, model_type: str = 'SVD', top_n: int = 10) -> pd.DataFrame:
        """
        Generates Top-N recommendations for a user among unrated movies.
        model_type: 'SVD', 'User-Based', or 'Item-Based'.
        """
        if user_id not in self.user2idx:
            user_id = self.unique_users[0]

        u_idx = self.user2idx[user_id]
        watched_mids = set(self.ratings_df[self.ratings_df['userId'] == user_id]['movieId'])
        all_mids = [m for m in self.unique_movies if m not in watched_mids]

        predictions = []

        if model_type == 'SVD' and SURPRISE_AVAILABLE:
            for mid in all_mids:
                est = self.svd_model.predict(uid=user_id, iid=mid).est
                predictions.append((mid, est))
        elif model_type == 'User-Based':
            for mid in all_mids:
                m_idx = self.movie2idx[mid]
                raters = self.movie_raters[m_idx]
                sims = self.user_sim_matrix[u_idx, raters]
                pos_mask = sims > 0
                if not np.any(pos_mask):
                    pred = self.user_means[u_idx]
                else:
                    p_sims = sims[pos_mask]
                    p_raters = raters[pos_mask]
                    if len(p_sims) > 30:
                        topk = np.argpartition(p_sims, -30)[-30:]
                        p_sims = p_sims[topk]
                        p_raters = p_raters[topk]
                    devs = self.R_full[p_raters, m_idx] - self.user_means[p_raters]
                    s_sum = np.sum(p_sims)
                    pred = self.user_means[u_idx] + (np.dot(p_sims, devs) / s_sum) if s_sum > 0 else self.user_means[u_idx]
                predictions.append((mid, float(np.clip(pred, 0.5, 5.0))))
        elif model_type == 'Item-Based':
            user_items = self.user_rated_items[u_idx]
            for mid in all_mids:
                m_idx = self.movie2idx[mid]
                sims = self.item_sim_matrix[m_idx, user_items]
                pos_mask = sims > 0
                if not np.any(pos_mask):
                    pred = self.movie_means[m_idx]
                else:
                    p_sims = sims[pos_mask]
                    p_items = user_items[pos_mask]
                    if len(p_sims) > 30:
                        topk = np.argpartition(p_sims, -30)[-30:]
                        p_sims = p_sims[topk]
                        p_items = p_items[topk]
                    devs = self.R_full[u_idx, p_items] - self.movie_means[p_items]
                    s_sum = np.sum(p_sims)
                    pred = self.movie_means[m_idx] + (np.dot(p_sims, devs) / s_sum) if s_sum > 0 else self.movie_means[m_idx]
                predictions.append((mid, float(np.clip(pred, 0.5, 5.0))))
        else:
            # SVD via TruncatedSVD fallback
            user_vec = self.user_factors[u_idx]
            for mid in all_mids:
                m_idx = self.movie2idx[mid]
                est = np.dot(user_vec, self.item_factors[:, m_idx])
                predictions.append((mid, float(np.clip(est, 0.5, 5.0))))

        predictions.sort(key=lambda x: x[1], reverse=True)
        top_candidates = predictions[:top_n]

        results = []
        for rank, (mid, est) in enumerate(top_candidates, start=1):
            results.append({
                'Rank': rank,
                'Movie ID': mid,
                'Title': self.movie2title.get(mid, 'Unknown Title'),
                'Genres': self.movie2genres.get(mid, 'N/A'),
                'Predicted Rating': round(float(est), 2)
            })

        return pd.DataFrame(results)
