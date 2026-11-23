import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from xgboost import XGBRegressor


def train_ridge(X_train, y_train, random_state=42):
    ridge_ttr = TransformedTargetRegressor(
        regressor=Ridge(max_iter=10000), func=np.log, inverse_func=np.exp
    )
    param_dist = {"regressor__alpha": loguniform(1e2, 1e4)}
    search = RandomizedSearchCV(
        ridge_ttr,
        param_dist,
        n_iter=100,
        cv=10,
        scoring="neg_root_mean_squared_error",
        random_state=random_state,
    )
    search.fit(X_train, y_train)
    return search


def train_lasso(X_train, y_train, random_state=42):
    lasso_ttr = TransformedTargetRegressor(
        regressor=Lasso(max_iter=10000), func=np.log, inverse_func=np.exp
    )
    param_dist = {"regressor__alpha": loguniform(1e-4, 1e1)}
    search = RandomizedSearchCV(
        lasso_ttr,
        param_dist,
        n_iter=100,
        cv=10,
        scoring="neg_root_mean_squared_error",
        random_state=random_state,
    )
    search.fit(X_train, y_train)
    return search


def train_elastic_net(X_train, y_train, random_state=42):
    elastic_ttr = TransformedTargetRegressor(
        regressor=ElasticNet(max_iter=10000), func=np.log, inverse_func=np.exp
    )
    param_dist = {
        "regressor__alpha": loguniform(1e-4, 1e4),
        "regressor__l1_ratio": uniform(0, 1),
    }
    search = RandomizedSearchCV(
        elastic_ttr,
        param_dist,
        n_iter=500,
        cv=10,
        scoring="neg_root_mean_squared_error",
        random_state=random_state,
    )
    search.fit(X_train, y_train)
    return search


def train_random_forest(X_train, y_train, random_state=42):
    param_dist = {
        "n_estimators": randint(200, 800),
        "max_depth": randint(5, 30),
        "min_samples_split": randint(2, 20),
        "min_samples_leaf": randint(1, 10),
        "max_features": uniform(0.3, 0.7),
        "max_samples": uniform(0.5, 0.5),
    }
    search = RandomizedSearchCV(
        RandomForestRegressor(random_state=random_state, n_jobs=1),
        param_dist,
        n_iter=100,
        cv=5,
        scoring="neg_root_mean_squared_error",
        random_state=random_state,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search


def find_learning_rate_and_n_estimators(
    X_train, y_train, learning_rates=(0.01, 0.02, 0.05), random_state=42
):
    """Try a few learning rates, use early stopping to find each one's best n_estimators.
    Returns the (learning_rate, n_estimators) pair with the best validation score."""

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=random_state
    )

    results = []
    for lr in learning_rates:
        model = XGBRegressor(
            n_estimators=3000,
            learning_rate=lr,
            random_state=random_state,
            n_jobs=1,
            early_stopping_rounds=50,
            eval_metric="rmse",
        )
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

        val_pred = model.predict(X_val)
        val_rmse = root_mean_squared_error(y_val, val_pred)

        results.append(
            {
                "learning_rate": lr,
                "n_estimators": model.best_iteration,
                "val_rmse": val_rmse,
            }
        )

    best = min(results, key=lambda r: r["val_rmse"])
    return best["learning_rate"], best["n_estimators"], results


def train_xgboost(X_train, y_train, n_estimators, learning_rate, random_state=42):
    param_dist = {
        "max_depth": randint(3, 10),
        "subsample": uniform(0.5, 0.5),
        "colsample_bytree": uniform(0.5, 0.5),
        "min_child_weight": randint(1, 10),
        "gamma": uniform(0, 5),
        "reg_alpha": uniform(0, 5),
        "reg_lambda": uniform(0, 5),
    }
    model = XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        random_state=random_state,
        n_jobs=1,
    )
    search = RandomizedSearchCV(
        model,
        param_dist,
        n_iter=150,
        cv=5,
        scoring="neg_root_mean_squared_error",
        random_state=random_state,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search
