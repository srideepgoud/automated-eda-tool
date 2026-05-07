# meta_selector.py

import pandas as pd

def recommend_algorithms(csv_path: str):
    df = pd.read_csv(csv_path)

    num_features = df.select_dtypes(include=['number']).shape[1]
    cat_features = df.select_dtypes(include=['object']).shape[1]

    if num_features > cat_features:
        return ["xgboost", "lightgbm", "rf"]
    else:
        return ["dt", "logistic", "knn"]
