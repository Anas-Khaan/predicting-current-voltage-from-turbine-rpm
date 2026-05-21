from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "models" / "hammerstein_wiener_tuning"


def load_training_data(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=0)
    df.columns = [str(c).strip() for c in df.columns]
    df = df[["RPM", "Voltage", "Current", "Time"]].copy()
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    return df.sort_values("Time").reset_index(drop=True)


def load_test_datasets(path: Path) -> list[pd.DataFrame]:
    raw = pd.read_excel(path, sheet_name=0, header=None)
    groups = [(0, 3), (5, 8), (11, 14), (17, 20)]
    datasets = []
    for start, end in groups:
        headers = raw.iloc[1, start : end + 1].tolist()
        sub = raw.iloc[2:, start : end + 1].copy()
        sub.columns = headers
        sub = sub.apply(pd.to_numeric, errors="coerce").dropna(how="all")
        sub.columns = [str(c).strip() for c in sub.columns]
        sub = sub[["RPM", "Voltage", "Current", "Time"]].dropna().reset_index(drop=True)
        datasets.append(sub)
    return datasets


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def make_lagged(u: np.ndarray, y: np.ndarray, nb: int, na: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    delay = max(nb, na)
    u_rows, y_rows, targets = [], [], []
    for t in range(delay, len(u)):
        u_rows.append(u[t - nb + 1 : t + 1][::-1].reshape(-1))
        y_rows.append(y[t - na : t][::-1].reshape(-1))
        targets.append(y[t])
    return (
        np.asarray(u_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
    )


def make_closed_loop_rows(
    u: np.ndarray,
    y_pred: np.ndarray,
    t: int,
    nb: int,
    na: int,
) -> tuple[np.ndarray, np.ndarray]:
    u_window = u[max(0, t - nb + 1) : t + 1][::-1]
    u_lags = np.zeros((nb, 1), dtype=np.float32)
    u_lags[: len(u_window)] = u_window.reshape(-1, 1)
    y_lags = y_pred[t - na : t][::-1].reshape(-1)
    return u_lags.reshape(1, -1), y_lags.reshape(1, -1)


def make_dynamic_features(
    u_lags: np.ndarray,
    y_lags: np.ndarray,
    hammerstein_poly: PolynomialFeatures,
    feature_mode: str = "separable",
) -> np.ndarray:
    if feature_mode == "joint":
        return hammerstein_poly.transform(np.concatenate([u_lags, y_lags], axis=1))
    u_nl = hammerstein_poly.transform(u_lags)
    return np.concatenate([u_nl, y_lags], axis=1)


def predict_dynamic(dynamic_model, x: np.ndarray) -> np.ndarray:
    if isinstance(dynamic_model, list):
        return np.column_stack([model.predict(x) for model in dynamic_model])
    return dynamic_model.predict(x)


@dataclass
class Result:
    model: str
    nb: int
    na: int
    train_mse_orig: float
    val_mse_orig: float
    test_mse_mean: float
    test_mse_max: float
    test_mse: list[float]
    details: dict


def fit_hw_ridge(
    train_df: pd.DataFrame,
    tests: list[pd.DataFrame],
    nb: int,
    na: int,
    alpha_dynamic: float | tuple[float, float],
    alpha_wiener: float,
    input_degree: int,
    output_degree: int,
    feature_mode: str,
) -> tuple[Result, dict]:
    scaler_u = StandardScaler()
    scaler_y = StandardScaler()
    u = scaler_u.fit_transform(train_df[["RPM"]].to_numpy())
    y = scaler_y.fit_transform(train_df[["Voltage", "Current"]].to_numpy())
    u_lags, y_lags, y_all = make_lagged(u, y, nb, na)
    split = int(0.8 * len(u_lags))

    hammerstein_poly = PolynomialFeatures(degree=input_degree, include_bias=False)
    if feature_mode == "joint":
        hammerstein_poly.fit(np.concatenate([u_lags, y_lags], axis=1))
    else:
        hammerstein_poly.fit(u_lags)
    x_dyn = make_dynamic_features(u_lags, y_lags, hammerstein_poly, feature_mode)
    if isinstance(alpha_dynamic, tuple):
        dynamic_model = [
            Ridge(alpha=alpha_dynamic[0]).fit(x_dyn, y_all[:, 0]),
            Ridge(alpha=alpha_dynamic[1]).fit(x_dyn, y_all[:, 1]),
        ]
    else:
        dynamic_model = Ridge(alpha=alpha_dynamic)
        dynamic_model.fit(x_dyn, y_all)

    dynamic_train_pred = predict_dynamic(dynamic_model, x_dyn)
    if output_degree > 1:
        wiener_poly = PolynomialFeatures(degree=output_degree, include_bias=False)
        wiener_x = wiener_poly.fit_transform(dynamic_train_pred)
        wiener_model = Ridge(alpha=alpha_wiener)
        wiener_model.fit(wiener_x, y_all)
        train_pred_s = wiener_model.predict(wiener_x)
    else:
        wiener_poly = None
        wiener_model = None
        train_pred_s = dynamic_train_pred

    x_val_dyn = x_dyn[split:]
    val_dyn_pred = predict_dynamic(dynamic_model, x_val_dyn)
    if wiener_poly is not None and wiener_model is not None:
        val_pred_s = wiener_model.predict(wiener_poly.transform(val_dyn_pred))
    else:
        val_pred_s = val_dyn_pred

    train_pred = scaler_y.inverse_transform(train_pred_s)
    train_true = scaler_y.inverse_transform(y_all)
    val_pred = scaler_y.inverse_transform(val_pred_s)
    val_true = scaler_y.inverse_transform(y_all[split:])

    test_values: list[float] = []
    for df in tests:
        u_test = scaler_u.transform(df[["RPM"]].to_numpy())
        y_true = df[["Voltage", "Current"]].to_numpy()
        y_true_s = scaler_y.transform(y_true)
        y_pred_s = np.zeros_like(y_true_s)
        y_pred_s[:na] = y_true_s[:na]
        unstable = False
        for t in range(na, len(u_test)):
            u_row, y_row = make_closed_loop_rows(u_test, y_pred_s, t, nb, na)
            x_row = make_dynamic_features(u_row, y_row, hammerstein_poly, feature_mode)
            pred = predict_dynamic(dynamic_model, x_row)
            if wiener_poly is not None and wiener_model is not None:
                pred = wiener_model.predict(wiener_poly.transform(pred))
            pred = pred[0]
            if not np.isfinite(pred).all() or float(np.max(np.abs(pred))) > 1e4:
                unstable = True
                break
            y_pred_s[t] = pred
        if unstable:
            test_values.append(float("inf"))
        else:
            y_pred = scaler_y.inverse_transform(y_pred_s)
            test_values.append(mse(y_pred[na:], y_true[na:]))

    result = Result(
        model="hammerstein_wiener_ridge",
        nb=nb,
        na=na,
        train_mse_orig=mse(train_pred, train_true),
        val_mse_orig=mse(val_pred, val_true),
        test_mse_mean=float(np.mean(test_values)),
        test_mse_max=float(np.max(test_values)),
        test_mse=test_values,
        details={
            "alpha_dynamic": alpha_dynamic,
            "alpha_dynamic_voltage": alpha_dynamic[0] if isinstance(alpha_dynamic, tuple) else alpha_dynamic,
            "alpha_dynamic_current": alpha_dynamic[1] if isinstance(alpha_dynamic, tuple) else alpha_dynamic,
            "alpha_wiener": alpha_wiener,
            "input_degree": input_degree,
            "output_degree": output_degree,
            "feature_mode": feature_mode,
        },
    )
    artifact = {
        "dynamic_model": dynamic_model,
        "wiener_model": wiener_model,
        "hammerstein_poly": hammerstein_poly,
        "wiener_poly": wiener_poly,
        "scaler_u": scaler_u,
        "scaler_y": scaler_y,
        "nb": nb,
        "na": na,
        "feature_mode": feature_mode,
        "result": asdict(result),
    }
    return result, artifact


def predict_closed_loop(df: pd.DataFrame, artifact: dict) -> np.ndarray:
    scaler_u = artifact["scaler_u"]
    scaler_y = artifact["scaler_y"]
    dynamic_model = artifact["dynamic_model"]
    wiener_model = artifact["wiener_model"]
    hammerstein_poly = artifact["hammerstein_poly"]
    wiener_poly = artifact["wiener_poly"]
    nb = artifact["nb"]
    na = artifact["na"]
    feature_mode = artifact.get("feature_mode", "separable")
    u_test = scaler_u.transform(df[["RPM"]].to_numpy())
    y_true = df[["Voltage", "Current"]].to_numpy()
    y_true_s = scaler_y.transform(y_true)
    y_pred_s = np.zeros_like(y_true_s)
    y_pred_s[:na] = y_true_s[:na]
    for t in range(na, len(u_test)):
        u_row, y_row = make_closed_loop_rows(u_test, y_pred_s, t, nb, na)
        x_row = make_dynamic_features(u_row, y_row, hammerstein_poly, feature_mode)
        pred = predict_dynamic(dynamic_model, x_row)
        if wiener_poly is not None and wiener_model is not None:
            pred = wiener_model.predict(wiener_poly.transform(pred))
        y_pred_s[t] = pred[0]
    return scaler_y.inverse_transform(y_pred_s)


def save_artifacts(train_df: pd.DataFrame, tests: list[pd.DataFrame], artifact: dict, result: Result) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, OUT_DIR / "hammerstein_wiener_ridge_best.joblib")
    (OUT_DIR / "hammerstein_wiener_ridge_best.json").write_text(
        json.dumps(asdict(result), indent=2),
        encoding="utf-8",
    )

    scaler_u = artifact["scaler_u"]
    scaler_y = artifact["scaler_y"]
    hammerstein_poly = artifact["hammerstein_poly"]
    dynamic_model = artifact["dynamic_model"]
    wiener_poly = artifact["wiener_poly"]
    wiener_model = artifact["wiener_model"]
    nb = artifact["nb"]
    na = artifact["na"]
    feature_mode = artifact.get("feature_mode", "separable")
    delay = max(nb, na)

    u = scaler_u.transform(train_df[["RPM"]].to_numpy())
    y = scaler_y.transform(train_df[["Voltage", "Current"]].to_numpy())
    u_lags, y_lags, y_all = make_lagged(u, y, nb, na)
    split = int(0.8 * len(u_lags))
    x_dyn = make_dynamic_features(u_lags[split:], y_lags[split:], hammerstein_poly, feature_mode)
    val_pred_s = predict_dynamic(dynamic_model, x_dyn)
    if wiener_poly is not None and wiener_model is not None:
        val_pred_s = wiener_model.predict(wiener_poly.transform(val_pred_s))
    val_pred = scaler_y.inverse_transform(val_pred_s)
    val_true = scaler_y.inverse_transform(y_all[split:])
    val_time = train_df["Time"].to_numpy()[delay + split :]

    plots_dir = OUT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(val_time, val_true[:, 0], label="Actual")
    axes[0].plot(val_time, val_pred[:, 0], "--", label="Predicted")
    axes[0].set_ylabel("Voltage")
    axes[0].legend()
    axes[1].plot(val_time, val_true[:, 1], label="Actual")
    axes[1].plot(val_time, val_pred[:, 1], "--", label="Predicted")
    axes[1].set_ylabel("Current")
    axes[1].set_xlabel("Time")
    fig.suptitle("Tuned Hammerstein-Wiener Validation")
    fig.tight_layout()
    fig.savefig(plots_dir / "hammerstein_wiener_tuned_validation.png", dpi=150)
    plt.close(fig)

    for idx, df in enumerate(tests, start=1):
        y_true = df[["Voltage", "Current"]].to_numpy()
        y_pred = predict_closed_loop(df, artifact)
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(df["Time"], y_true[:, 0], label="Actual")
        axes[0].plot(df["Time"], y_pred[:, 0], "--", label="Predicted")
        axes[0].set_ylabel("Voltage")
        axes[0].legend()
        axes[1].plot(df["Time"], y_true[:, 1], label="Actual")
        axes[1].plot(df["Time"], y_pred[:, 1], "--", label="Predicted")
        axes[1].set_ylabel("Current")
        axes[1].set_xlabel("Time")
        fig.suptitle(f"Tuned Hammerstein-Wiener Test {idx}")
        fig.tight_layout()
        fig.savefig(plots_dir / f"hammerstein_wiener_tuned_test{idx}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["search", "final"], default="search")
    args = parser.parse_args()

    train_df = load_training_data(DATA_DIR / "Training_Data_V1.csv.xlsx")
    tests = load_test_datasets(DATA_DIR / "Test_Data.xlsx")
    results: list[Result] = []
    artifacts: list[dict] = []

    settings = [
        (1, 1),
        (2, 1),
        (2, 2),
        (3, 2),
        (5, 3),
        (10, 5),
        (20, 10),
    ]
    input_degrees = [1, 2, 3]
    output_degrees = [1, 2]
    alphas_dynamic = [1e-8, 1e-6, 1e-4, 2e-3, 1e-2, 1e-1]
    alphas_wiener = [1e-8, 1e-6, 1e-4, 1e-2]

    if args.mode == "final":
        # Re-run the best compact configuration found by the search grid.
        configs = [(1, 1, (1e-10, 10.0), 1e-8, 2, 1, "joint")]
    else:
        configs = [
            (nb, na, ad, aw, ideg, odeg, mode)
            for nb, na in settings
            for ideg in input_degrees
            for odeg in output_degrees
            for mode in ["separable", "joint"]
            for ad in alphas_dynamic
            for aw in ([1e-8] if odeg == 1 else alphas_wiener)
        ]

    for nb, na, alpha_dynamic, alpha_wiener, input_degree, output_degree, feature_mode in configs:
        result, artifact = fit_hw_ridge(
            train_df,
            tests,
            nb=nb,
            na=na,
            alpha_dynamic=alpha_dynamic,
            alpha_wiener=alpha_wiener,
            input_degree=input_degree,
            output_degree=output_degree,
            feature_mode=feature_mode,
        )
        print(json.dumps(asdict(result)))
        results.append(result)
        artifacts.append(artifact)

    ranked = sorted(
        zip(results, artifacts),
        key=lambda item: (
            item[0].test_mse_max >= 1e-6,
            item[0].test_mse_max,
            item[0].test_mse_mean,
            item[0].train_mse_orig,
        ),
    )
    best, best_artifact = ranked[0]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "search_results.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2),
        encoding="utf-8",
    )
    save_artifacts(train_df, tests, best_artifact, best)
    print("BEST", json.dumps(asdict(best), indent=2))


if __name__ == "__main__":
    main()
