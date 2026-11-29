"""
CineMatch Verification Script
Validates package installations, dataset loading, and basic Surprise SVD operation.
"""

import sys

def main():
    print(f"Python Version: {sys.version}")

    # 1. Package Imports Check
    try:
        import pandas as pd
        import numpy as np
        import matplotlib
        import seaborn as sns
        import sklearn
        import surprise
        import jupyter
        import ipykernel
        print("[PASS] All required packages imported successfully:")
        print(f"  - pandas: {pd.__version__}")
        print(f"  - numpy: {np.__version__}")
        print(f"  - scikit-learn: {sklearn.__version__}")
        print(f"  - scikit-surprise: {surprise.__version__}")
        print(f"  - matplotlib: {matplotlib.__version__}")
        print(f"  - seaborn: {sns.__version__}")
        print(f"  - ipykernel: {ipykernel.__version__}")
    except Exception as e:
        print(f"[FAIL] Import error: {e}")
        sys.exit(1)

    # 2. Dataset Verification Check
    try:
        movies = pd.read_csv("data/movies.csv")
        ratings = pd.read_csv("data/ratings.csv")
        print("\n[PASS] MovieLens 100k dataset loaded successfully:")
        print(f"  - data/movies.csv: {movies.shape[0]} rows, {movies.shape[1]} columns")
        print(f"  - data/ratings.csv: {ratings.shape[0]} rows, {ratings.shape[1]} columns")
        print(f"  - Unique users: {ratings['userId'].nunique():,}")
        print(f"  - Unique movies rated: {ratings['movieId'].nunique():,}")
        print(f"  - Rating range: {ratings['rating'].min()} - {ratings['rating'].max()}")
    except Exception as e:
        print(f"[FAIL] Dataset error: {e}")
        sys.exit(1)

    # 3. Quick Scikit-Surprise Algorithm Test
    try:
        from surprise import Dataset, Reader, SVD
        reader = Reader(rating_scale=(0.5, 5.0))
        sample_df = ratings[["userId", "movieId", "rating"]].head(2000)
        data = Dataset.load_from_df(sample_df, reader)
        trainset = data.build_full_trainset()
        svd = SVD(n_factors=10, random_state=42)
        svd.fit(trainset)
        test_pred = svd.predict(uid=1, iid=1)
        print("\n[PASS] Collaborative Filtering (Surprise SVD) smoke test:")
        print(f"  - Predicted rating for User 1 on Movie 1: {test_pred.est:.2f} (True/Raw: {test_pred.r_ui})")
    except Exception as e:
        print(f"[FAIL] Surprise algorithm error: {e}")
        sys.exit(1)

    print("\n==========================================")
    print("SUCCESS: CineMatch workspace is ready!")
    print("==========================================")

if __name__ == "__main__":
    main()
