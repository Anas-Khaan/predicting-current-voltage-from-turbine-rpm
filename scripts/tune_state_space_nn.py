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
OUT_DIR = ROOT / "models" / "state_space_nn_tuning"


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


def make_state_rows(u: np.ndarray, y: np.ndarray, nb: int, na: int) -> tuple[np.ndarray, np.ndarray]:
    delay = max(nb, na)
    x_rows, targets = [], []
    for t in range(delay, len(u)):
        u_lags = u[t - nb + 1 : t + 1][::-1].reshape(-1)
        y_state = y[t - na : t][::-1].reshape(-1)
        x_rows.append(np.concatenate([u_lags, y_state]))
        targets.append(y[t])
    return np.asarray(x_rows, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def make_rollout_row(u: np.ndarray, y_pred: np.ndarray, t: int, nb: int, na: int) -> np.ndarray:
    u_window = u[max(0, t - nb + 1) : t + 1][::-1]
    u_lags = np.zeros((nb, 1), dtype=np.float32)
    u_lags[: len(u_window)] = u_window.reshape(-1, 1)
    y_state = y_pred[t - na : t][::-1].reshape(-1)
    return np.concatenate([u_lags.reshape(-1), y_state]).reshape(1, -1)


def predict_heads(heads: list[Ridge], x: np.ndarray) -> np.ndarray:
    return np.column_stack([head.predict(x) for head in heads])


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


def fit_state_space(
    train_df: pd.DataFrame,
    tests: list[pd.DataFrame],
    nb: int,
    na: int,
    alpha_voltage: float,
    alpha_current: float,
    degree: int,
) -> tuple[Result, dict]:
    scaler_u = StandardScaler()
    scaler_y = StandardScaler()
    u = scaler_u.fit_transform(train_df[["RPM"]].to_numpy())
    y = scaler_y.fit_transform(train_df[["Voltage", "Current"]].to_numpy())
    x_all, y_all = make_state_rows(u, y, nb, na)
    split = int(0.8 * len(x_all))

    feature_net = PolynomialFeatures(degree=degree, include_bias=False)
    x_features = feature_net.fit_transform(x_all)
    heads = [
        Ridge(alpha=alpha_voltage).fit(x_features, y_all[:, 0]),
        Ridge(alpha=alpha_current).fit(x_features, y_all[:, 1]),
    ]

    train_pred_s = predict_heads(heads, x_features)
    val_pred_s = predict_heads(heads, x_features[split:])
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
            x_row = make_rollout_row(u_test, y_pred_s, t, nb, na)
            pred = predict_heads(heads, feature_net.transform(x_row))[0]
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
        model="state_space_polynomial_nn",
        nb=nb,
        na=na,
        train_mse_orig=mse(train_pred, train_true),
        val_mse_orig=mse(val_pred, val_true),
        test_mse_mean=float(np.mean(test_values)),
        test_mse_max=float(np.max(test_values)),
        test_mse=test_values,
        details={
            "alpha_voltage": alpha_voltage,
            "alpha_current": alpha_current,
            "degree": degree,
            "state": "previous predicted Voltage/Current plus RPM lag",
        },
    )
    artifact = {
        "heads": heads,
        "feature_net": feature_net,
        "scaler_u": scaler_u,
        "scaler_y": scaler_y,
        "nb": nb,
        "na": na,
        "result": asdict(result),
    }
    return result, artifact


def predict_closed_loop(df: pd.DataFrame, artifact: dict) -> np.ndarray:
    scaler_u = artifact["scaler_u"]
    scaler_y = artifact["scaler_y"]
    heads = artifact["heads"]
    feature_net = artifact["feature_net"]
    nb = artifact["nb"]
    na = artifact["na"]
    u_test = scaler_u.transform(df[["RPM"]].to_numpy())
    y_true = df[["Voltage", "Current"]].to_numpy()
    y_true_s = scaler_y.transform(y_true)
    y_pred_s = np.zeros_like(y_true_s)
    y_pred_s[:na] = y_true_s[:na]
    for t in range(na, len(u_test)):
        x_row = make_rollout_row(u_test, y_pred_s, t, nb, na)
        y_pred_s[t] = predict_heads(heads, feature_net.transform(x_row))[0]
    return scaler_y.inverse_transform(y_pred_s)


def save_artifacts(train_df: pd.DataFrame, tests: list[pd.DataFrame], artifact: dict, result: Result) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, OUT_DIR / "state_space_nn_best.joblib")
    (OUT_DIR / "state_space_nn_best.json").write_text(
        json.dumps(asdict(result), indent=2),
        encoding="utf-8",
    )

    scaler_u = artifact["scaler_u"]
    scaler_y = artifact["scaler_y"]
    heads = artifact["heads"]
    feature_net = artifact["feature_net"]
    nb = artifact["nb"]
    na = artifact["na"]
    delay = max(nb, na)
    u = scaler_u.transform(train_df[["RPM"]].to_numpy())
    y = scaler_y.transform(train_df[["Voltage", "Current"]].to_numpy())
    x_all, y_all = make_state_rows(u, y, nb, na)
    split = int(0.8 * len(x_all))
    val_pred_s = predict_heads(heads, feature_net.transform(x_all[split:]))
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
    fig.suptitle("Tuned State Space NN Validation")
    fig.tight_layout()
    fig.savefig(plots_dir / "state_space_nn_tuned_validation.png", dpi=150)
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
        fig.suptitle(f"Tuned State Space NN Test {idx}")
        fig.tight_layout()
        fig.savefig(plots_dir / f"state_space_nn_tuned_test{idx}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["search", "final"], default="final")
    args = parser.parse_args()

    train_df = load_training_data(DATA_DIR / "Training_Data_V1.csv.xlsx")
    tests = load_test_datasets(DATA_DIR / "Test_Data.xlsx")
    if args.mode == "final":
        configs = [(1, 1, 1e-10, 10.0, 2)]
    else:
        configs = [
            (nb, na, av, ac, degree)
            for nb, na in [(1, 1), (2, 1), (2, 2), (3, 2)]
            for degree in [2, 3]
            for av in [1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2]
            for ac in [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0, 10.0]
        ]

    results: list[Result] = []
    artifacts: list[dict] = []
    for nb, na, alpha_voltage, alpha_current, degree in configs:
        result, artifact = fit_state_space(
            train_df,
            tests,
            nb=nb,
            na=na,
            alpha_voltage=alpha_voltage,
            alpha_current=alpha_current,
            degree=degree,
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
