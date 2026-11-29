# CineMatch — Movie Recommendation Engine

> 🚀 **Live Demo:** [Streamlit Cloud App URL (Placeholder)](https://cinematch-engine.streamlit.app)

**CineMatch** is an end-to-end, production-ready movie recommendation platform built on the **MovieLens 100k (Small)** dataset (`ml-latest-small`). It compares memory-based collaborative filtering (User-User & Item-Item Cosine Similarity) with regularized model-based matrix factorization (SVD), achieving state-of-the-art predictive accuracy and personalized Top-N ranking wrapped in an interactive Streamlit web application.

---

## Benchmark Results (80/20 Train-Test Split)

All models were evaluated across $N_{\text{train}} = 80,668$ and $N_{\text{test}} = 20,168$ ratings (`random_state=42`):

| Model | Paradigm | Hyperparameters | Test RMSE | Test MAE | Precision@10 | Latency |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Item-Item CF** | Memory-Based | $k=30$ neighbors | `0.8907` | `0.6733` | N/A | 0.56s |
| **User-User CF** | Memory-Based | $k=30$ neighbors | `0.8866` | `0.6703` | N/A | 0.07s |
| **SVD Matrix Factorization (Best)** | Model-Based | **$k=50$ latent factors** | **`0.8775`** | **`0.6742`** | **64.30%** | 0.83s |

- **Catalog Dimensions:** 610 Users × 9,724 Movies = 5,931,640 potential interaction cells.
- **Sparsity Ratio:** **98.3000%** unobserved entries, overcoming neighborhood overlap limits via 50-dimensional latent matrix compression.

---

## Project Structure

```
cinematch/
├── app.py                            # Streamlit Web Application (3 Interactive Tabs)
├── generate_charts.py                # Asset generation script (saves to assets/)
├── requirements.txt                  # Python dependencies
├── README.md                         # Documentation & run instructions
├── assets/                           # High-resolution charts for Streamlit app
│   ├── rating_distribution.png       # Rating value distribution (0.5 to 5.0 stars)
│   ├── top_genres.png                # Movie catalog distribution by genre
│   └── model_comparison_rmse_mae.png # Model accuracy comparison (RMSE & MAE)
├── data/                             # Raw MovieLens dataset CSVs
│   ├── movies.csv                    # 9,742 titles
│   └── ratings.csv                   # 100,836 ratings
├── notebooks/
│   └── cinematch_analysis.ipynb      # Master notebook with Phases 1 - 4
├── src/                              # Production modules
│   ├── recommender.py                # Core recommendation engine (Cosine & SVD)
│   ├── demo_cli.py                   # Interactive Recommendation CLI
│   ├── phase1_eda.py                 # Phase 1 standalone script
│   ├── phase2_memory_based.py        # Phase 2 standalone script
│   └── phase3_4_svd_recommender.py   # Phase 3 & 4 standalone script
└── report/                           # Analytical reports & evaluations
    ├── evaluation_report.md          # Comprehensive evaluation report
    ├── demo_output.txt               # Sample demo output for User #101
    └── ...
```

---

## Quickstart & Installation

### 1. Environment Setup

```powershell
# Clone the repository
git clone https://github.com/your-username/cinematch.git
cd cinematch

# Create and activate virtual environment (Python 3.10 recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1    # On Windows
# source .venv/bin/activate     # On Linux / macOS

# Install dependencies
pip install -r requirements.txt
```

---

### 2. Generate Application Assets & Verify Models

Run `generate_charts.py` to evaluate models, print dataset stats, and generate the 3 high-resolution visualization assets inside `assets/`:

```powershell
python generate_charts.py
```

Expected output:
- `assets/rating_distribution.png`
- `assets/top_genres.png`
- `assets/model_comparison_rmse_mae.png`

---

### 3. Launch the Streamlit Web Application

Launch the interactive web application:

```powershell
streamlit run app.py
```

The app features 3 tabs:
1. **🎯 Personalized Recommendations:** Select any User ID (1 to 610), pick between SVD vs. User-Based vs. Item-Based Cosine Similarity, adjust the Top-N slider (5–20), and inspect the user's historical favorites alongside predicted recommendations.
2. **📊 Model Evaluation & Insights:** Inspect the RMSE/MAE comparison table, summary metrics cards, and visual analytical charts.
3. **🔍 Dataset Explorer:** Search and filter the MovieLens catalog by movie title, genre, and minimum average star rating.

---

### 4. Interactive CLI Demo

Query recommendations directly from the terminal:

```powershell
# Run with default User #101
python src/demo_cli.py

# Query a specific user with top 10 recommendations
python src/demo_cli.py --user 42 --top_n 10
```

---

### 5. Jupyter Notebook Analysis

To inspect the mathematical derivations and interactive code cells:

```powershell
jupyter notebook
```
Open [`notebooks/cinematch_analysis.ipynb`](notebooks/cinematch_analysis.ipynb) and select the `Python 3.10 (CineMatch)` kernel.
