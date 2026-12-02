import os
import time
import warnings
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from optuna.integration.mlflow import MLflowCallback
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore")

# 1. Load Dataset & Clean Data
df = pd.read_csv("car_MSRP_cleaned.csv")

df.rename(
    columns={"MSRP (Manufacturer's suggested retail Price)": "MSRP"},
    inplace=True,
)
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(" ", "_", regex=False)
)

df = df.drop_duplicates().reset_index(drop=True)

for col in ["engine_hp", "engine_cylinders", "number_of_doors"]:
    df[col] = df[col].fillna(df[col].median())

df["engine_fuel_type"] = df["engine_fuel_type"].fillna(
    df["engine_fuel_type"].mode()[0]
)
df["market_category"] = df["market_category"].fillna("Unknown")
df = df.dropna(subset=["msrp"]).reset_index(drop=True)

# 2. Segregate Features and Target
X = df.drop(columns=["msrp"])
y = np.log1p(df["msrp"])  # Log-transform skewed MSRP; inverted with np.expm1 for evaluation

# 3. Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()


def build_pipeline(scaler_type: str, model) -> Pipeline:
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", scaler, numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("Preprocessor", preprocessor),
            ("Model", model),
        ]
    )


def evaluate_cv(pipeline: Pipeline) -> float:
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        scoring="r2",
        cv=kf,
        n_jobs=-1,
    )
    return float(scores.mean())


# 4. Optuna Objective Functions (maximizing CV R2 / Accuracy)
def objective_knn(trial: optuna.Trial) -> float:
    scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])
    model = KNeighborsRegressor(
        n_neighbors=trial.suggest_int("n_neighbors", 3, 21, step=2),
        weights=trial.suggest_categorical("weights", ["uniform", "distance"]),
        p=trial.suggest_int("p", 1, 2),
    )
    return evaluate_cv(build_pipeline(scaler_type, model))


def objective_dt(trial: optuna.Trial) -> float:
    scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])
    model = DecisionTreeRegressor(
        criterion=trial.suggest_categorical(
            "criterion", ["squared_error", "friedman_mse", "absolute_error"]
        ),
        max_depth=trial.suggest_int("max_depth", 2, 30),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
        max_features=trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
        random_state=42,
    )
    return evaluate_cv(build_pipeline(scaler_type, model))


def objective_svr(trial: optuna.Trial) -> float:
    scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])
    kernel = trial.suggest_categorical("kernel", ["linear", "rbf", "poly"])
    params = {
        "C": trial.suggest_float("C", 1e-2, 1e2, log=True),
        "epsilon": trial.suggest_float("epsilon", 0.01, 0.5, log=True),
        "kernel": kernel,
    }
    if kernel in ["rbf", "poly"]:
        params["gamma"] = trial.suggest_categorical("gamma", ["scale", "auto"])
    if kernel == "poly":
        params["degree"] = trial.suggest_int("degree", 2, 4)
    return evaluate_cv(build_pipeline(scaler_type, SVR(**params)))


def objective_rf(trial: optuna.Trial) -> float:
    scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])
    model = RandomForestRegressor(
        n_estimators=trial.suggest_int("n_estimators", 100, 400, step=50),
        max_depth=trial.suggest_int("max_depth", 5, 35),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 1.0]),
        bootstrap=trial.suggest_categorical("bootstrap", [True, False]),
        random_state=42,
        n_jobs=-1,
    )
    return evaluate_cv(build_pipeline(scaler_type, model))


def objective_gb(trial: optuna.Trial) -> float:
    scaler_type = trial.suggest_categorical("scaler_type", ["standard", "minmax"])
    model = GradientBoostingRegressor(
        n_estimators=trial.suggest_int("n_estimators", 100, 400, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 10),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
        max_features=trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        random_state=42,
    )
    return evaluate_cv(build_pipeline(scaler_type, model))


def instantiate_best_model(model_name: str, best_params: dict):
    if model_name == "KNN":
        return KNeighborsRegressor(
            n_neighbors=best_params["n_neighbors"],
            weights=best_params["weights"],
            p=best_params["p"],
        )
    if model_name == "DecisionTree":
        return DecisionTreeRegressor(
            criterion=best_params["criterion"],
            max_depth=best_params["max_depth"],
            min_samples_split=best_params["min_samples_split"],
            min_samples_leaf=best_params["min_samples_leaf"],
            max_features=best_params["max_features"],
            random_state=42,
        )
    if model_name == "SVR":
        params = {
            "C": best_params["C"],
            "epsilon": best_params["epsilon"],
            "kernel": best_params["kernel"],
        }
        if best_params["kernel"] in ["rbf", "poly"]:
            params["gamma"] = best_params["gamma"]
        if best_params["kernel"] == "poly":
            params["degree"] = best_params["degree"]
        return SVR(**params)
    if model_name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=best_params["n_estimators"],
            max_depth=best_params["max_depth"],
            min_samples_split=best_params["min_samples_split"],
            min_samples_leaf=best_params["min_samples_leaf"],
            max_features=best_params["max_features"],
            bootstrap=best_params["bootstrap"],
            random_state=42,
            n_jobs=-1,
        )
    if model_name == "GradientBoosting":
        return GradientBoostingRegressor(
            n_estimators=best_params["n_estimators"],
            learning_rate=best_params["learning_rate"],
            max_depth=best_params["max_depth"],
            min_samples_split=best_params["min_samples_split"],
            min_samples_leaf=best_params["min_samples_leaf"],
            max_features=best_params["max_features"],
            subsample=best_params["subsample"],
            random_state=42,
        )
    raise ValueError(f"Unsupported model: {model_name}")


objectives = {
    "KNN": objective_knn,
    "DecisionTree": objective_dt,
    "SVR": objective_svr,
    "RandomForest": objective_rf,
    "GradientBoosting": objective_gb,
}

# 5. MLflow & Optuna Execution Loop
mlflow.set_experiment("CAR_PRICE_PL_RUNS")

results = {}
model_dict = {"KNN": 0, "DecisionTree": 1, "SVR": 2, "RandomForest": 3, "GradientBoosting": 4}
scaler_dict = {"standard": 0, "minmax": 1}

y_train_actual = np.expm1(y_train)
y_test_actual = np.expm1(y_test)

for model_name, obj_fn in objectives.items():
    print(f"\n--- Optimizing {model_name} ---")

    mlflow_cb = MLflowCallback(
        tracking_uri=None,
        metric_name="cv_accuracy",
        mlflow_kwargs={"nested": True},
    )

    study = optuna.create_study(direction="maximize")

    start_fit = time.time()
    study.optimize(obj_fn, n_trials=20, callbacks=[mlflow_cb])
    fit_time = time.time() - start_fit

    best_params = study.best_params
    best_model = instantiate_best_model(model_name, best_params)
    final_pipeline = build_pipeline(best_params["scaler_type"], best_model)

    print(f"Best CV Accuracy (R2) for {model_name}: {study.best_value:.4f}")

    # Fit final pipeline on full training set
    final_pipeline.fit(X_train, y_train)

    # Predict on train and test sets
    train_pred = np.expm1(final_pipeline.predict(X_train))
    start_test = time.time()
    test_pred = np.expm1(final_pipeline.predict(X_test))
    test_time = time.time() - start_test

    # Compute exact metrics required by iris_pipeline_hpt structure
    train_accuracy = float(r2_score(y_train_actual, train_pred))
    test_accuracy = float(r2_score(y_test_actual, test_pred))
    test_rmse = float(np.sqrt(mean_squared_error(y_test_actual, test_pred)))
    test_mae = float(mean_absolute_error(y_test_actual, test_pred))

    print(
        f"{model_name} -> Train Accuracy (R2): {train_accuracy:.4f}, "
        f"Test Accuracy (R2): {test_accuracy:.4f}, "
        f"Test RMSE: {test_rmse:.2f}, Test MAE: {test_mae:.2f}"
    )
    print(f"{model_name} -> Train Time: {fit_time:.2f}s, Test Time: {test_time:.2f}s")

    # Track model size
    model_path = f"{model_name}_final_model.pkl"
    joblib.dump(final_pipeline, model_path)
    model_size = os.path.getsize(model_path)

    # Log all 7 exact metrics to MLflow
    mlflow.log_metric("model_id", model_dict[model_name])
    mlflow.log_metric("scaler_id", scaler_dict[best_params["scaler_type"]])
    mlflow.log_metric("train_time", fit_time)
    mlflow.log_metric("test_time", test_time)
    mlflow.log_metric("model_size", model_size)
    mlflow.log_metric("train_accuracy", train_accuracy)
    mlflow.log_metric("test_accuracy", test_accuracy)

    # Also log dollar error metrics for reference
    mlflow.log_metric("test_rmse", test_rmse)
    mlflow.log_metric("test_mae", test_mae)

    # Log serialized pipeline artifact
    mlflow.sklearn.log_model(
        final_pipeline,
        name=f"{model_name}_car_price_model",
        serialization_format="cloudpickle",
    )
    os.remove(model_path)

    results[model_name] = {
        "best_params": best_params,
        "best_cv_accuracy": study.best_value,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "fit_time": fit_time,
        "test_time": test_time,
        "model_size_bytes": model_size,
    }
    mlflow.end_run()

# 6. Summary
print("\n--- Summary ---")
for model_name, res in results.items():
    print(
        f"{model_name}: CV Acc={res['best_cv_accuracy']:.4f}, "
        f"Train Acc={res['train_accuracy']:.4f}, Test Acc={res['test_accuracy']:.4f}, "
        f"Test RMSE={res['test_rmse']:.2f}, Fit Time={res['fit_time']:.2f}s, "
        f"Model Size={res['model_size_bytes']} bytes"
    )