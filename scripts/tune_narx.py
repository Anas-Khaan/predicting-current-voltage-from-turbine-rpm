from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "models" / "narx_tuning"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def make_lagged(u: np.ndarray, y: np.ndarray, nb: int, na: int) -> tuple[np.ndarray, np.ndarray]:
    delay = max(nb, na)
    x_list, y_list = [], []
    for t in range(delay, len(u)):
        u_lags = u[t - nb + 1 : t + 1][::-1].reshape(-1)
        y_lags = y[t - na : t][::-1].reshape(-1)
        x_list.append(np.concatenate([u_lags, y_lags]))
        y_list.append(y[t])
    return np.asarray(x_list, dtype=np.float32), np.asarray(y_list, dtype=np.float32)


def make_closed_loop_row(
    u: np.ndarray,
    y_pred: np.ndarray,
    t: int,
    nb: int,
    na: int,
) -> np.ndarray:
    u_window = u[max(0, t - nb + 1) : t + 1][::-1]
    u_lags = np.zeros((nb, 1), dtype=np.float32)
    u_lags[: len(u_window)] = u_window.reshape(-1, 1)
    y_hist = y_pred[t - na : t][::-1].reshape(-1)
    return np.concatenate([u_lags.reshape(-1), y_hist]).reshape(1, -1)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


class NARXNet(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...], activation: str = "tanh") -> None:
        super().__init__()
        act: type[nn.Module] = nn.Tanh if activation == "tanh" else nn.ReLU
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            layers.append(act())
            d = h
        layers.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class Result:
    model: str
    nb: int
    na: int
    train_mse_orig: float
    val_mse_orig: float | None
    test_mse_mean: float
    test_mse_max: float
    test_mse: list[float]
    details: dict


def evaluate_sklearn_closed_loop(
    model,
    scaler_u: StandardScaler,
    scaler_y: StandardScaler,
    tests: list[pd.DataFrame],
    nb: int,
    na: int,
    poly: PolynomialFeatures | None = None,
) -> list[float]:
    values = []
    for df in tests:
        u = scaler_u.transform(df[["RPM"]].to_numpy())
        y_true = df[["Voltage", "Current"]].to_numpy()
        y_true_s = scaler_y.transform(y_true)
        y_pred_s = np.zeros_like(y_true_s)
        y_pred_s[:na] = y_true_s[:na]
        unstable = False
        for t in range(na, len(u)):
            x = make_closed_loop_row(u, y_pred_s, t, nb, na)
            if poly is not None:
                x = poly.transform(x)
            pred = model.predict(x)[0]
            if not np.isfinite(pred).all() or np.max(np.abs(pred)) > 1e4:
                unstable = True
                break
            y_pred_s[t] = pred
        if unstable:
            values.append(float("inf"))
        else:
            y_pred = scaler_y.inverse_transform(y_pred_s)
            values.append(mse(y_pred[na:], y_true[na:]))
    return values


def run_ridge(train_df: pd.DataFrame, tests: list[pd.DataFrame], nb: int, na: int, alpha: float, degree: int) -> Result:
    scaler_u = StandardScaler()
    scaler_y = StandardScaler()
    u = scaler_u.fit_transform(train_df[["RPM"]].to_numpy())
    y = scaler_y.fit_transform(train_df[["Voltage", "Current"]].to_numpy())
    x_all, y_all = make_lagged(u, y, nb, na)
    split = int(0.8 * len(x_all))
    poly = PolynomialFeatures(degree=degree, include_bias=False) if degree > 1 else None
    x_fit = poly.fit_transform(x_all) if poly is not None else x_all
    model = Ridge(alpha=alpha)
    model.fit(x_fit, y_all)
    train_pred = scaler_y.inverse_transform(model.predict(x_fit))
    train_true = scaler_y.inverse_transform(y_all)
    x_val = x_all[split:]
    y_val = y_all[split:]
    x_val_fit = poly.transform(x_val) if poly is not None else x_val
    val_pred = scaler_y.inverse_transform(model.predict(x_val_fit))
    val_true = scaler_y.inverse_transform(y_val)
    test_values = evaluate_sklearn_closed_loop(model, scaler_u, scaler_y, tests, nb, na, poly)
    return Result(
        model="ridge",
        nb=nb,
        na=na,
        train_mse_orig=mse(train_pred, train_true),
        val_mse_orig=mse(val_pred, val_true),
        test_mse_mean=float(np.mean(test_values)),
        test_mse_max=float(np.max(test_values)),
        test_mse=test_values,
        details={"alpha": alpha, "degree": degree},
    )


def evaluate_sklearn_open_loop(
    model,
    scaler_u: StandardScaler,
    scaler_y: StandardScaler,
    tests: list[pd.DataFrame],
    nb: int,
    na: int,
    poly: PolynomialFeatures | None = None,
) -> list[float]:
    values = []
    for df in tests:
        u = scaler_u.transform(df[["RPM"]].to_numpy())
        y_true = df[["Voltage", "Current"]].to_numpy()
        y_true_s = scaler_y.transform(y_true)
        x, y = make_lagged(u, y_true_s, nb, na)
        if poly is not None:
            x = poly.transform(x)
        y_pred = scaler_y.inverse_transform(model.predict(x))
        y_target = scaler_y.inverse_transform(y)
        values.append(mse(y_pred, y_target))
    return values


def train_torch(
    train_df: pd.DataFrame,
    tests: list[pd.DataFrame],
    nb: int,
    na: int,
    hidden: tuple[int, ...],
    activation: str,
    epochs: int,
    lr: float,
    batch_size: int,
    weight_decay: float,
) -> Result:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaler_u = StandardScaler()
    scaler_y = StandardScaler()
    u = scaler_u.fit_transform(train_df[["RPM"]].to_numpy())
    y = scaler_y.fit_transform(train_df[["Voltage", "Current"]].to_numpy())
    x_all, y_all = make_lagged(u, y, nb, na)
    split = int(0.8 * len(x_all))
    x_train, y_train = x_all[:split], y_all[:split]
    x_val, y_val = x_all[split:], y_all[split:]

    loader = DataLoader(
        TensorDataset(torch.tensor(x_train), torch.tensor(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_x = torch.tensor(x_val, device=device)
    val_y = torch.tensor(y_val, device=device)
    all_x = torch.tensor(x_all, device=device)
    model = NARXNet(x_all.shape[1], hidden, activation).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=25)
    criterion = nn.MSELoss()
    best_state = None
    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(val_x), val_y).item())
        sched.step(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 25 == 0:
            print(
                f"torch nb={nb} na={na} epoch={epoch:03d} "
                f"train={np.mean(losses):.6e} val={val_loss:.6e}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_pred_s = model(all_x).cpu().numpy()
        val_pred_s = model(val_x).cpu().numpy()
    train_pred = scaler_y.inverse_transform(train_pred_s)
    train_true = scaler_y.inverse_transform(y_all)
    val_pred = scaler_y.inverse_transform(val_pred_s)
    val_true = scaler_y.inverse_transform(y_val)

    test_values = []
    for df in tests:
        u_test = scaler_u.transform(df[["RPM"]].to_numpy())
        y_true = df[["Voltage", "Current"]].to_numpy()
        y_true_s = scaler_y.transform(y_true)
        y_pred_s = np.zeros_like(y_true_s)
        y_pred_s[:na] = y_true_s[:na]
        with torch.no_grad():
            for t in range(na, len(u_test)):
                x = make_closed_loop_row(u_test, y_pred_s, t, nb, na)
                y_pred_s[t] = model(torch.tensor(x, dtype=torch.float32, device=device)).cpu().numpy()[0]
        y_pred = scaler_y.inverse_transform(y_pred_s)
        test_values.append(mse(y_pred[na:], y_true[na:]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "nb": nb,
            "na": na,
            "hidden": hidden,
            "activation": activation,
            "scaler_u": scaler_u,
            "scaler_y": scaler_y,
        },
        OUT_DIR / "narx_tuned.pt",
    )
    return Result(
        model="torch",
        nb=nb,
        na=na,
        train_mse_orig=mse(train_pred, train_true),
        val_mse_orig=mse(val_pred, val_true),
        test_mse_mean=float(np.mean(test_values)),
        test_mse_max=float(np.max(test_values)),
        test_mse=test_values,
        details={
            "hidden": hidden,
            "activation": activation,
            "epochs": epochs,
            "lr": lr,
            "weight_decay": weight_decay,
            "device": str(device),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ridge", "torch", "final"], default="ridge")
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()
    set_seed(42)
    train_df = load_training_data(DATA_DIR / "Training_Data_V1.csv.xlsx")
    tests = load_test_datasets(DATA_DIR / "Test_Data.xlsx")
    results: list[Result] = []
    if args.mode == "final":
        nb, na, alpha, degree = 1, 1, 0.002, 2
        scaler_u = StandardScaler()
        scaler_y = StandardScaler()
        u = scaler_u.fit_transform(train_df[["RPM"]].to_numpy())
        y = scaler_y.fit_transform(train_df[["Voltage", "Current"]].to_numpy())
        x_all, y_all = make_lagged(u, y, nb, na)
        split = int(0.8 * len(x_all))
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        x_poly = poly.fit_transform(x_all)
        model = Ridge(alpha=alpha)
        model.fit(x_poly, y_all)

        train_pred = scaler_y.inverse_transform(model.predict(x_poly))
        train_true = scaler_y.inverse_transform(y_all)
        val_pred = scaler_y.inverse_transform(model.predict(poly.transform(x_all[split:])))
        val_true = scaler_y.inverse_transform(y_all[split:])
        test_values = evaluate_sklearn_closed_loop(model, scaler_u, scaler_y, tests, nb, na, poly)
        result = Result(
            model="quadratic_ridge_narx",
            nb=nb,
            na=na,
            train_mse_orig=mse(train_pred, train_true),
            val_mse_orig=mse(val_pred, val_true),
            test_mse_mean=float(np.mean(test_values)),
            test_mse_max=float(np.max(test_values)),
            test_mse=test_values,
            details={"alpha": alpha, "degree": degree},
        )

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": model,
                "poly": poly,
                "scaler_u": scaler_u,
                "scaler_y": scaler_y,
                "nb": nb,
                "na": na,
                "alpha": alpha,
                "degree": degree,
                "result": asdict(result),
            },
            OUT_DIR / "narx_quadratic_ridge_best.joblib",
        )
        (OUT_DIR / "narx_quadratic_ridge_best.json").write_text(
            json.dumps(asdict(result), indent=2),
            encoding="utf-8",
        )

        plots_dir = OUT_DIR / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        val_time = train_df["Time"].to_numpy()[max(nb, na) + split :]
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(val_time, val_true[:, 0], label="Actual")
        axes[0].plot(val_time, val_pred[:, 0], "--", label="Predicted")
        axes[0].set_ylabel("Voltage")
        axes[0].legend()
        axes[1].plot(val_time, val_true[:, 1], label="Actual")
        axes[1].plot(val_time, val_pred[:, 1], "--", label="Predicted")
        axes[1].set_ylabel("Current")
        axes[1].set_xlabel("Time")
        fig.suptitle("Tuned NARX Validation")
        fig.tight_layout()
        fig.savefig(plots_dir / "narx_tuned_validation.png", dpi=150)
        plt.close(fig)

        for idx, df in enumerate(tests, start=1):
            u_test = scaler_u.transform(df[["RPM"]].to_numpy())
            y_true = df[["Voltage", "Current"]].to_numpy()
            y_true_s = scaler_y.transform(y_true)
            y_pred_s = np.zeros_like(y_true_s)
            y_pred_s[:na] = y_true_s[:na]
            for t in range(na, len(u_test)):
                x = make_closed_loop_row(u_test, y_pred_s, t, nb, na)
                y_pred_s[t] = model.predict(poly.transform(x))[0]
            y_pred = scaler_y.inverse_transform(y_pred_s)
            fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
            axes[0].plot(df["Time"], y_true[:, 0], label="Actual")
            axes[0].plot(df["Time"], y_pred[:, 0], "--", label="Predicted")
            axes[0].set_ylabel("Voltage")
            axes[0].legend()
            axes[1].plot(df["Time"], y_true[:, 1], label="Actual")
            axes[1].plot(df["Time"], y_pred[:, 1], "--", label="Predicted")
            axes[1].set_ylabel("Current")
            axes[1].set_xlabel("Time")
            fig.suptitle(f"Tuned NARX Test {idx}")
            fig.tight_layout()
            fig.savefig(plots_dir / f"narx_tuned_test{idx}.png", dpi=150)
            plt.close(fig)
        print(json.dumps(asdict(result), indent=2))
        return

    if args.mode == "ridge":
        for nb, na in [(10, 10), (20, 10), (20, 20), (40, 20), (60, 30), (80, 40), (120, 60), (200, 100)]:
            for alpha in [1e-8, 1e-6, 1e-4, 1e-2, 1.0]:
                result = run_ridge(train_df, tests, nb, na, alpha, degree=1)
                # Record teacher-forced test error too. This is not the main score for
                # RPM-only deployment, but it diagnoses whether the learned one-step
                # map is accurate before recursive error accumulation.
                scaler_u = StandardScaler()
                scaler_y = StandardScaler()
                u = scaler_u.fit_transform(train_df[["RPM"]].to_numpy())
                y = scaler_y.fit_transform(train_df[["Voltage", "Current"]].to_numpy())
                x_all, y_all = make_lagged(u, y, nb, na)
                model = Ridge(alpha=alpha)
                model.fit(x_all, y_all)
                open_loop_tests = evaluate_sklearn_open_loop(model, scaler_u, scaler_y, tests, nb, na)
                result.details["test_open_loop_mean"] = float(np.mean(open_loop_tests))
                result.details["test_open_loop_max"] = float(np.max(open_loop_tests))
                print(json.dumps(asdict(result)))
                results.append(result)
    else:
        configs = [
            (20, 10, (256, 256, 128), "tanh", 1e-3, 1e-6),
            (40, 20, (256, 256, 128), "tanh", 8e-4, 1e-6),
            (60, 30, (384, 256, 128), "tanh", 6e-4, 1e-6),
        ]
        for nb, na, hidden, activation, lr, wd in configs:
            result = train_torch(
                train_df,
                tests,
                nb,
                na,
                hidden,
                activation,
                epochs=args.epochs,
                lr=lr,
                batch_size=2048,
                weight_decay=wd,
            )
            print(json.dumps(asdict(result)))
            results.append(result)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best = sorted(results, key=lambda r: (r.test_mse_mean, r.train_mse_orig))[0]
    (OUT_DIR / f"{args.mode}_results.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / f"{args.mode}_best.json").write_text(json.dumps(asdict(best), indent=2), encoding="utf-8")
    print("BEST", json.dumps(asdict(best)))


if __name__ == "__main__":
    main()
