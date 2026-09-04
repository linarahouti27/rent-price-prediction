from src.data.loading import load_files
from src.data.splitting import hash_split
from src.data.cleaning import drop_missing_rows, extract_house_type, coerce_dtypes, fit_sanity_bounds, apply_sanity_filter
from src.features.pipeline import build_cleaning_pipeline, build_preprocessor
from src.models.train import (
    train_ridge, train_lasso, train_elastic_net,
    train_random_forest, find_learning_rate_and_n_estimators, train_xgboost
)
from src.models.evaluate import compute_metrics, plot_predicted_vs_actual
import pandas as pd

def main():
    # 1. Load and clean raw data
    folder_path_avito = r"data\raw\avito"
    df_avito = load_files(folder_path_avito)
    folder_path_mubawab = r"data\raw\mubawab"
    df_mubawab = load_files(folder_path_mubawab)
    df = pd.concat([df_avito, df_mubawab], ignore_index=True)
    df = drop_missing_rows(df)
    df['house_type'] = df['url'].apply(extract_house_type)
    df = coerce_dtypes(df)

    # 2. Split
    df['split'] = df['url'].apply(hash_split)
    train_set = df[df['split'] == 'train']
    test_set = df[df['split'] == 'test']

    # 3. Sanity filtering (fit on train only)
    bounds = fit_sanity_bounds(train_set)
    train_set, _ = apply_sanity_filter(train_set, bounds)
    test_set, _ = apply_sanity_filter(test_set, bounds)

    X_train_raw = train_set.drop(columns=["price"])
    y_train = train_set["price"]
    X_test_raw = test_set.drop(columns=["price"])
    y_test = test_set["price"]

    # 4. Text cleaning + preprocessing pipeline
    cleaning_pipeline = build_cleaning_pipeline()
    X_train_clean = cleaning_pipeline.fit_transform(X_train_raw)
    X_test_clean = cleaning_pipeline.transform(X_test_raw)

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_clean, y_train)
    X_test = preprocessor.transform(X_test_clean)

    # 5. Train models
    results = {}

    rf_search = train_random_forest(X_train, y_train)
    results['RandomForest'] = rf_search.best_estimator_

    best_lr, best_n_est, _ = find_learning_rate_and_n_estimators(X_train, y_train)
    xgb_search = train_xgboost(X_train, y_train, n_estimators=best_n_est, learning_rate=best_lr)
    results['XGBoost'] = xgb_search.best_estimator_

    # 6. Evaluate
    for name, model in results.items():
        y_pred = model.predict(X_test)
        print(name, compute_metrics(y_test, y_pred))


if __name__ == "__main__":
    main()