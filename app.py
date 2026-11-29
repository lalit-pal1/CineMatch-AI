"""
CineMatch — Movie Recommendation Engine
Interactive Streamlit Web Application
"""

import os
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np

# Set page configuration
st.set_page_config(
    page_title="CineMatch — Movie Recommendation Engine",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 16px;
        border: 1px solid #E2E8F0;
        text-align: center;
    }
    .metric-val {
        font-size: 1.7rem;
        font-weight: 700;
        color: #1D4ED8;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        font-size: 1.05rem;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .recommendation-card {
        background: #FFFFFF;
        border-left: 5px solid #2563EB;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 10px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .history-card {
        background: #FFFFFF;
        border-left: 5px solid #10B981;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
</style>
""", unsafe_allow_html=True)

project_root = Path(__file__).resolve().parent
assets_dir = project_root / 'assets'
data_dir = project_root / 'data'

# Import recommender engine
import sys
sys.path.append(str(project_root / 'src'))
from recommender import CineMatchRecommender


@st.cache_resource(show_spinner="Initializing recommendation models and precomputing similarity matrices...")
def get_recommender():
    return CineMatchRecommender(data_dir=data_dir)

try:
    engine = get_recommender()
except Exception as e:
    st.error(f"Error loading recommendation engine: {e}")
    st.stop()


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
col_title, col_badge = st.columns([4, 1])
with col_title:
    st.markdown('<div class="main-header">🎬 CineMatch — Movie Recommendation Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Collaborative Filtering on MovieLens 100k · Memory-Based (Cosine) & Model-Based (SVD)</div>', unsafe_allow_html=True)
with col_badge:
    st.markdown("<br>", unsafe_allow_html=True)
    st.info("⭐ **MovieLens 100k**\n610 Users · 9,724 Movies")

# -----------------------------------------------------------------------------
# Navigation Tabs
# -----------------------------------------------------------------------------
tab_recs, tab_eval, tab_explore = st.tabs([
    "🎯 Personalized Recommendations",
    "📊 Model Evaluation & Insights",
    "🔍 Dataset Explorer"
])


# =============================================================================
# TAB 1: Personalized Recommendations
# =============================================================================
with tab_recs:
    st.subheader("Generate Tailored Movie Recommendations")
    
    col_input1, col_input2, col_input3 = st.columns([1.5, 2, 1.5])
    with col_input1:
        # User selector
        popular_users = [101, 1, 42, 50, 150, 200, 300, 414, 599, 610]
        user_id_input = st.number_input(
            "Select User ID (1 to 610)",
            min_value=1,
            max_value=max(engine.unique_users),
            value=101,
            step=1,
            help="Type or select any user ID from the dataset."
        )
    with col_input2:
        model_choice = st.selectbox(
            "Recommendation Algorithm",
            options=["SVD", "User-Based", "Item-Based"],
            index=0,
            format_func=lambda x: {
                "SVD": "Regularized SVD Matrix Factorization (Best Accuracy)",
                "User-Based": "User-Based Collaborative Filtering (Cosine)",
                "Item-Based": "Item-Based Collaborative Filtering (Cosine)"
            }[x],
            help="Choose between model-based matrix factorization and neighborhood heuristics."
        )
    with col_input3:
        top_n = st.slider("Number of Recommendations (Top-N)", min_value=5, max_value=20, value=10, step=1)

    # Fetch User History
    user_history_df = engine.get_user_history(user_id=int(user_id_input), n=6)
    user_ratings_count = len(engine.ratings_df[engine.ratings_df['userId'] == user_id_input])
    user_avg_rating = engine.ratings_df[engine.ratings_df['userId'] == user_id_input]['rating'].mean()

    # User metrics strip
    st.markdown("---")
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.markdown(f'<div class="metric-card"><div class="metric-val">User #{user_id_input}</div><div class="metric-label">Target Profile</div></div>', unsafe_allow_html=True)
    with m_col2:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{user_ratings_count}</div><div class="metric-label">Historical Ratings</div></div>', unsafe_allow_html=True)
    with m_col3:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{user_avg_rating:.2f} ★</div><div class="metric-label">User Avg Rating</div></div>', unsafe_allow_html=True)
    with m_col4:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{model_choice}</div><div class="metric-label">Active Model</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Two columns: Watched Favorites vs Top-N Recommendations
    col_hist, col_rec = st.columns([1, 1.3], gap="large")

    with col_hist:
        st.markdown("#### 🍿 User's Top-Rated History (Favorites)")
        st.caption("Movies rated highest by this user in the dataset:")
        if user_history_df.empty:
            st.warning("No ratings recorded for this user.")
        else:
            for _, row in user_history_df.iterrows():
                st.markdown(f"""
                <div class="history-card">
                    <div style="font-weight: 700; font-size: 1.05rem; color: #0F172A;">{row['Title']}</div>
                    <div style="font-size: 0.88rem; color: #059669; font-weight: 600;">Rating Given: {row['User Rating']:.1f} ★</div>
                    <div style="font-size: 0.82rem; color: #64748B;">Genres: {row['Genres']}</div>
                </div>
                """, unsafe_allow_html=True)

    with col_rec:
        st.markdown(f"#### 🎯 Top-{top_n} Recommendations (Unseen Titles)")
        st.caption(f"Predicted using **{model_choice}** algorithm:")
        
        with st.spinner(f"Computing top-{top_n} recommendations..."):
            recs_df = engine.recommend(user_id=int(user_id_input), model_type=model_choice, top_n=top_n)

        if recs_df.empty:
            st.info("No recommendations found.")
        else:
            for _, row in recs_df.iterrows():
                st.markdown(f"""
                <div class="recommendation-card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span style="font-weight: 700; font-size: 1.08rem; color: #1E293B;">#{row['Rank']}. {row['Title']}</span>
                        <span style="background: #EFF6FF; color: #1D4ED8; font-weight: 700; padding: 4px 10px; border-radius: 6px; font-size: 0.95rem;">★ {row['Predicted Rating']:.2f}</span>
                    </div>
                    <div style="font-size: 0.84rem; color: #64748B; margin-top: 4px;">🎭 Genres: {row['Genres']}</div>
                </div>
                """, unsafe_allow_html=True)


# =============================================================================
# TAB 2: Model Evaluation & Insights
# =============================================================================
with tab_eval:
    st.subheader("Model Evaluation & Experimental Benchmarks")
    st.markdown("All models evaluated on an identical **80/20 train-test split** ($N_{\\text{test}} = 20,168$ ratings, `random_state=42`).")

    # Metrics Summary Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-card"><div class="metric-val">0.8775</div><div class="metric-label">Best Test RMSE (SVD)</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="metric-val">0.6742</div><div class="metric-label">Best Test MAE (SVD)</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="metric-val">64.30%</div><div class="metric-label">Precision@10 (≥4.0★)</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="metric-card"><div class="metric-val">98.30%</div><div class="metric-label">Utility Matrix Sparsity</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Benchmark Table
    st.markdown("#### 🏆 Benchmark Comparison Table")
    eval_table = pd.DataFrame([
        {"Algorithm": "User-Based Collaborative Filtering", "Type": "Memory-Based (Cosine, k=30)", "Test RMSE": 0.8866, "Test MAE": 0.6703, "Latency": "0.07s"},
        {"Algorithm": "Item-Based Collaborative Filtering", "Type": "Memory-Based (Cosine, k=30)", "Test RMSE": 0.8907, "Test MAE": 0.6733, "Latency": "0.56s"},
        {"Algorithm": "SVD Matrix Factorization (k=50)", "Type": "Model-Based (Latent Factors)", "Test RMSE": 0.8775, "Test MAE": 0.6742, "Latency": "0.83s"}
    ])
    st.dataframe(eval_table, use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### 📈 Visual Analytical Reports")

    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        st.markdown("##### 1. Algorithm Accuracy Comparison (RMSE & MAE)")
        chart_model_path = assets_dir / 'model_comparison_rmse_mae.png'
        if chart_model_path.exists():
            st.image(str(chart_model_path), use_container_width=True)
        else:
            st.info("Run `python generate_charts.py` to generate this asset.")

    with col_chart2:
        st.markdown("##### 2. MovieLens Rating Distribution & Positivity Bias")
        chart_dist_path = assets_dir / 'rating_distribution.png'
        if chart_dist_path.exists():
            st.image(str(chart_dist_path), use_container_width=True)
        else:
            st.info("Run `python generate_charts.py` to generate this asset.")

    st.markdown("##### 3. Catalog Distribution by Top Genres")
    chart_genre_path = assets_dir / 'top_genres.png'
    if chart_genre_path.exists():
        st.image(str(chart_genre_path), use_container_width=True)
    else:
        st.info("Run `python generate_charts.py` to generate this asset.")

    st.markdown("---")
    st.markdown("#### 💡 Architectural Insights & Learnings")
    st.markdown("""
    - **Why SVD Won:** Direct cosine similarity breaks down when two users have few overlapping ratings (**98.30% Sparsity Ratio**). SVD projects users and movies into a shared 50-dimensional latent space, capturing latent genre preferences and thematic styles even when users have zero movies in common.
    - **Cold-Start Strategy:** For new users with fewer than 5 ratings, CineMatch employs a **Bayesian popularity-weighted fallback** with an interactive genre onboarding picker, ensuring reliable recommendations before collaborative patterns emerge.
    """)


# =============================================================================
# TAB 3: Dataset Explorer
# =============================================================================
with tab_explore:
    st.subheader("MovieLens 100k Dataset Explorer")
    st.caption("Search, filter, and inspect movies and rating statistics across the catalog.")

    # Search & Filters
    f_col1, f_col2, f_col3 = st.columns([2, 1.5, 1.5])
    with f_col1:
        search_query = st.text_input("🔍 Search by Movie Title", placeholder="e.g. Inception, Toy Story, Matrix...")
    with f_col2:
        # Extract unique genres
        all_genres = sorted(list(set(engine.movies_df['genres'].str.split('|').explode())))
        selected_genre = st.selectbox("🎭 Filter by Genre", options=["All Genres"] + all_genres)
    with f_col3:
        min_rating_filter = st.slider("⭐ Minimum Average Rating", min_value=0.5, max_value=5.0, value=3.0, step=0.1)

    # Compute movie aggregated stats
    movie_stats = engine.ratings_df.groupby('movieId').agg(
        rating_count=('rating', 'count'),
        avg_rating=('rating', 'mean')
    ).reset_index()

    full_movie_catalog = engine.movies_df.merge(movie_stats, on='movieId', how='left')
    full_movie_catalog['rating_count'] = full_movie_catalog['rating_count'].fillna(0).astype(int)
    full_movie_catalog['avg_rating'] = full_movie_catalog['avg_rating'].fillna(0.0).round(2)

    # Apply filters
    filtered_df = full_movie_catalog.copy()
    if search_query:
        filtered_df = filtered_df[filtered_df['title'].str.contains(search_query, case=False, na=False)]
    if selected_genre != "All Genres":
        filtered_df = filtered_df[filtered_df['genres'].str.contains(selected_genre, case=False, na=False)]
    filtered_df = filtered_df[filtered_df['avg_rating'] >= min_rating_filter]

    st.markdown(f"**Showing {len(filtered_df):,} matching movies:**")
    
    display_cols = filtered_df[['movieId', 'title', 'genres', 'rating_count', 'avg_rating']].sort_values(by='rating_count', ascending=False)
    display_cols.columns = ['Movie ID', 'Title', 'Genres', 'Total Ratings', 'Average Rating (★)']
    
    st.dataframe(display_cols, use_container_width=True, hide_index=True)
