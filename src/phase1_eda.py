"""
Phase 1: Exploratory Data Analysis & The Utility Matrix
Standalone execution script for CineMatch recommendation engine.
"""

from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')  # Headless backend to prevent GUI window blocking
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

def main():
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / 'data'
    report_dir = project_root / 'report'
    report_dir.mkdir(parents=True, exist_ok=True)

    print("==================================================================")
    print("      CINEMATCH: PHASE 1 - DATA ANALYSIS & THE UTILITY MATRIX    ")
    print("==================================================================")

    # 1. Load Data
    movies_df = pd.read_csv(data_dir / 'movies.csv')
    ratings_df = pd.read_csv(data_dir / 'ratings.csv')
    print(f"Loaded movies.csv  : {movies_df.shape[0]:,} rows, {movies_df.shape[1]} columns")
    print(f"Loaded ratings.csv : {ratings_df.shape[0]:,} rows, {ratings_df.shape[1]} columns")

    # 2. Merge Data
    df_merged = pd.merge(ratings_df, movies_df, on='movieId', how='inner')
    total_ratings = len(df_merged)
    n_users = df_merged['userId'].nunique()
    n_movies = df_merged['movieId'].nunique()
    n_titles = df_merged['title'].nunique()
    print(f"Merged Dataset     : {total_ratings:,} ratings across {n_users:,} users and {n_titles:,} titles")

    # 3. Rating Statistics
    mean_rating = df_merged['rating'].mean()
    median_rating = df_merged['rating'].median()
    std_rating = df_merged['rating'].std()
    print("\n--- Rating Summary Statistics ---")
    print(f"Mean Rating        : {mean_rating:.3f} stars")
    print(f"Median Rating      : {median_rating:.1f} stars")
    print(f"Std Deviation      : {std_rating:.3f}")

    # 4. Top 10 Most-Rated Movies
    top_10 = df_merged.groupby('title').agg(
        rating_count=('rating', 'count'),
        mean_rating=('rating', 'mean'),
        genres=('genres', 'first')
    ).sort_values(by='rating_count', ascending=False).head(10).reset_index()

    print("\n--- Top 10 Most-Rated Movies ---")
    print(f"{'Rank':<5}{'Title':<45}{'Ratings':<10}{'Mean':<8}{'Genres'}")
    print("-" * 90)
    for idx, row in top_10.iterrows():
        title_disp = (row['title'][:42] + '...') if len(row['title']) > 45 else row['title']
        print(f"{idx+1:<5}{title_disp:<45}{row['rating_count']:<10}{row['mean_rating']:.2f}    {row['genres']}")

    # 5. Long Tail Distribution Plot
    movie_counts = df_merged.groupby('title').size().sort_values(ascending=False).values
    ranks = np.arange(1, len(movie_counts) + 1)
    cum_ratings_pct = (np.cumsum(movie_counts) / total_ratings) * 100
    rank_pct = (ranks / len(ranks)) * 100

    # 50% and 80% cutoff indices
    idx_50 = np.where(cum_ratings_pct >= 50)[0][0] + 1
    idx_80 = np.where(cum_ratings_pct >= 80)[0][0] + 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Subplot 1: Ratings vs Movie Rank
    ax1.plot(ranks, movie_counts, color='#1f77b4', lw=2.2, label='Ratings per Movie')
    ax1.fill_between(ranks, movie_counts, color='#1f77b4', alpha=0.25)
    ax1.axvline(x=idx_50, color='#d62728', linestyle='--', lw=1.5, label=f'50% Cutoff (Top {idx_50} movies)')
    ax1.text(100, max(movie_counts) * 0.85, f"Popular Head\\nTop {idx_50} movies\\n(50% of ratings)",
             color='#b30000', fontsize=10, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#ffe6e6', edgecolor='#d62728', alpha=0.9))
    ax1.text(len(ranks) * 0.55, max(movie_counts) * 0.25, f"Niche Long Tail\\n{len(ranks) - idx_50:,} movies\\n(Remaining 50%)",
             color='#1f77b4', fontsize=10, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#e6f2ff', edgecolor='#1f77b4', alpha=0.9))
    ax1.set_title('Long Tail Distribution: Movie Popularity Curve', fontsize=13, fontweight='bold', pad=10)
    ax1.set_xlabel('Movie Popularity Rank (Sorted Descending)', fontsize=11)
    ax1.set_ylabel('Number of Ratings Received', fontsize=11)
    ax1.set_xlim(1, len(ranks))
    ax1.set_ylim(0, max(movie_counts) * 1.08)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='upper right')

    # Subplot 2: Cumulative Rating Share (Pareto 80/20)
    ax2.plot(rank_pct, cum_ratings_pct, color='#2ca02c', lw=2.5, label='Cumulative Ratings %')
    ax2.plot([0, 100], [0, 100], color='#7f7f7f', linestyle=':', label='Uniform Equality Line')
    ax2.axvline(x=rank_pct[idx_80 - 1], color='#d62728', linestyle='--', lw=1.2)
    ax2.axhline(y=80, color='#d62728', linestyle='--', lw=1.2)
    ax2.scatter([rank_pct[idx_80 - 1]], [80], color='#d62728', s=80, zorder=5)
    ax2.annotate(f"80% of ratings from\\njust {rank_pct[idx_80 - 1]:.1f}% of catalog",
                 xy=(rank_pct[idx_80 - 1], 80), xytext=(rank_pct[idx_80 - 1] + 12, 65),
                 arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.5),
                 fontsize=10, fontweight='bold', color='#d62728',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#fff0f0', edgecolor='#d62728'))
    ax2.set_title('Cumulative Rating Concentration (Pareto Principle)', fontsize=13, fontweight='bold', pad=10)
    ax2.set_xlabel('Percentage of Movie Catalog (%)', fontsize=11)
    ax2.set_ylabel('Cumulative Percentage of Ratings (%)', fontsize=11)
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc='lower right')

    plt.tight_layout()
    long_tail_path = report_dir / 'long_tail_distribution.png'
    fig.savefig(long_tail_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"\n[SAVED] {long_tail_path.name} -> {long_tail_path}")

    # 6. Rating Distribution Plot
    rating_counts = df_merged['rating'].value_counts().sort_index()
    categories = [f"{r:.1f}" for r in rating_counts.index]
    counts = rating_counts.values
    pcts = (counts / total_ratings) * 100

    fig, ax = plt.subplots(figsize=(11, 5.5))
    colors = sns.color_palette("mako", len(categories))
    bars = ax.bar(categories, counts, color=colors, edgecolor='#333333', lw=0.8, width=0.65)

    for bar, count, pct in zip(bars, counts, pcts):
        height = bar.get_height()
        ax.annotate(f"{count:,}\\n({pct:.1f}%)",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold', color='#222222')

    ax.axvline(x=categories.index(f"{round(mean_rating*2)/2:.1f}"), color='#d62728', linestyle='--', lw=2,
               label=f'Mean Rating ({mean_rating:.2f}★)')
    ax.axvline(x=categories.index(f"{median_rating:.1f}"), color='#ff7f0e', linestyle='-.', lw=2,
               label=f'Median Rating ({median_rating:.1f}★)')

    ax.set_title('MovieLens Rating Value Distribution (0.5 to 5.0 Stars)', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('User Rating (Stars)', fontsize=11, labelpad=6)
    ax.set_ylabel('Total Number of Ratings', fontsize=11, labelpad=6)
    ax.set_ylim(0, max(counts) * 1.18)
    ax.grid(axis='y', linestyle=':', alpha=0.7)
    ax.legend(loc='upper left', fontsize=10)

    plt.tight_layout()
    rating_dist_path = report_dir / 'rating_distribution.png'
    fig.savefig(rating_dist_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[SAVED] {rating_dist_path.name} -> {rating_dist_path}")

    # 7. User-Item Utility Matrix & Sparsity Calculation
    print("\n--- Constructing User-Item Utility Matrix ---")
    utility_matrix = df_merged.pivot_table(index='userId', columns='title', values='rating')
    n_u, n_m = utility_matrix.shape
    total_cells = n_u * n_m
    non_null_cells = total_ratings
    null_cells = total_cells - non_null_cells
    sparsity_ratio = (1.0 - (non_null_cells / total_cells)) * 100

    print(f"Utility Matrix Shape : {n_u} Users  x  {n_m} Movies")
    print(f"Total Matrix Cells   : {total_cells:,}")
    print(f"Observed Ratings     : {non_null_cells:,}")
    print(f"Empty (NaN) Cells    : {null_cells:,}")
    print(f"Density Ratio        : {(non_null_cells / total_cells) * 100:.4f}%")
    print(f"Exact Sparsity Ratio : {sparsity_ratio:.4f}%")

    # Display 10x10 slice
    sample_users = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    sample_movies = list(top_10['title'])
    slice_10x10 = utility_matrix.loc[sample_users, sample_movies]

    print("\n--- Sample 10x10 Utility Matrix Slice (Showing NaN Patterns) ---")
    print(slice_10x10.to_string())

    print("\n==================================================================")
    print("           PHASE 1 EXECUTION COMPLETED SUCCESSFULLY!              ")
    print("==================================================================")

if __name__ == "__main__":
    main()
