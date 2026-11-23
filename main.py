import mlflow
import pandas as pd
from prefect import flow, task

from src.data.cleaning import (
    apply_sanity_filter,
    coerce_dtypes,
    drop_missing_rows,
    extract_house_type,
    fit_sanity_bounds,
)
from src.data.loading import load_files
from src.data.splitting import hash_split
from src.features.pipeline import build_cleaning_pipeline, build_preprocessor
from src.models.evaluate import compute_metrics
from src.models.inference_pipeline import RentPricePipeline
from src.models.train import (
    find_learning_rate_and_n_estimators,
    train_random_forest,
    train_xgboost,
)


@task(retries=2, retry_delay_seconds=10)
def load_and_clean_data():
    folder_path_avito = "data/raw/avito"
    df_avito = load_files(folder_path_avito)
    folder_path_mubawab = "data/raw/mubawab"
    df_mubawab = load_files(folder_path_mubawab)
    df = pd.concat([df_avito, df_mubawab], ignore_index=True)
    df = drop_missing_rows(df)
    df["house_type"] = df["url"].apply(extract_house_type)
    df = coerce_dtypes(df)
    return df


@task
def split_data(df):
    df["split"] = df["url"].apply(hash_split)
    train_set = df[df["split"] == "train"]
    test_set = df[df["split"] == "test"]
    return train_set, test_set


@task
def apply_sanity_filtering(train_set, test_set):
    bounds = fit_sanity_bounds(train_set)
    train_set, _ = apply_sanity_filter(train_set, bounds)
    test_set, _ = apply_sanity_filter(test_set, bounds)
    return train_set, test_set


@task
def build_features(train_set, test_set):
    X_train_raw = train_set.drop(columns=["price"])
    y_train = train_set["price"]
    X_test_raw = test_set.drop(columns=["price"])
    y_test = test_set["price"]

    cleaning_pipeline = build_cleaning_pipeline()
    X_train_clean = cleaning_pipeline.fit_transform(X_train_raw)
    X_test_clean = cleaning_pipeline.transform(X_test_raw)

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_clean, y_train)
    X_test = preprocessor.transform(X_test_clean)

    return X_train, y_train, X_test, y_test, cleaning_pipeline, preprocessor


@task(retries=1)
def train_random_forest_task(X_train, y_train):
    rf_search = train_random_forest(X_train, y_train)
    return rf_search.best_estimator_, rf_search.best_params_


@task(retries=1)
def train_xgboost_task(X_train, y_train):
    best_lr, best_n_est, _ = find_learning_rate_and_n_estimators(X_train, y_train)
    xgb_search = train_xgboost(
        X_train, y_train, n_estimators=best_n_est, learning_rate=best_lr
    )
    best_params = {
        **xgb_search.best_params_,
        "learning_rate": best_lr,
        "n_estimators": best_n_est,
    }
    return xgb_search.best_estimator_, best_params


@task
def evaluate_and_log(
    name, model, params, X_test, y_test, cleaning_pipeline, preprocessor
):
    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)
    print(name, metrics)

    bundled_pipeline = RentPricePipeline(cleaning_pipeline, preprocessor, model)

    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.pyfunc.log_model(name, python_model=bundled_pipeline)

    return metrics


@flow(name="rent-price-training-pipeline")
def main():
    mlflow.set_experiment("rent-price-prediction")

    df = load_and_clean_data()
    train_set, test_set = split_data(df)
    train_set, test_set = apply_sanity_filtering(train_set, test_set)
    X_train, y_train, X_test, y_test, cleaning_pipeline, preprocessor = build_features(
        train_set, test_set
    )

    # Sequential: each model's search gets the full 2 cores to itself,
    # instead of two multi-core searches competing for the same cores at once
    rf_model, rf_params = train_random_forest_task(X_train, y_train)
    xgb_model, xgb_params = train_xgboost_task(X_train, y_train)

    evaluate_and_log(
        "RandomForest",
        rf_model,
        rf_params,
        X_test,
        y_test,
        cleaning_pipeline,
        preprocessor,
    )
    evaluate_and_log(
        "XGBoost",
        xgb_model,
        xgb_params,
        X_test,
        y_test,
        cleaning_pipeline,
        preprocessor,
    )


if __name__ == "__main__":
    main()
