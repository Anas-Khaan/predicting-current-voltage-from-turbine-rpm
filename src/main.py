import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_training_data(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=0)
    df.columns = [str(c).strip() for c in df.columns]

    # Keep only needed columns, drop non-numeric rows.
    needed = ["RPM", "Voltage", "Current", "Time"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in training data: {missing}")

    df = df[needed].copy()
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    df = df.sort_values("Time").reset_index(drop=True)
    return df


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
        sub = sub[["RPM", "Voltage", "Current", "Time"]]
        sub = sub.dropna().reset_index(drop=True)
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
    return np.asarray(x_list), np.asarray(y_list)


class NARXNet(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, int], out_dim: int = 2) -> None:
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            layers.append(nn.Tanh())
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    ckpt_dir: Path,
    best_dir: Path,
) -> dict:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val = float("inf")
    history = {"train_mse": [], "val_mse": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                loss = criterion(pred, yb)
                val_losses.append(loss.item())

        train_mse = float(np.mean(train_losses))
        val_mse = float(np.mean(val_losses))
        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)

        if epoch % 10 == 0:
            ckpt_path = ckpt_dir / f"narx_epoch_{epoch:03d}.pt"
            torch.save(model.state_dict(), ckpt_path)

        if val_mse < best_val:
            best_val = val_mse
            best_path = best_dir / "narx_best.pt"
            torch.save(model.state_dict(), best_path)

        print(f"Epoch {epoch:03d} | train MSE {train_mse:.6e} | val MSE {val_mse:.6e}")

    return history


@torch.no_grad()
def predict_open_loop(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    xb = torch.tensor(x, dtype=torch.float32, device=device)
    pred = model(xb).cpu().numpy()
    return pred


@torch.no_grad()
def simulate_closed_loop(
    model: nn.Module,
    u: np.ndarray,
    y_true: np.ndarray,
    nb: int,
    na: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    y_pred = np.zeros_like(y_true)
    y_pred[:na] = y_true[:na]

    for t in range(na, len(u)):
        u_window = u[max(0, t - nb + 1) : t + 1][::-1]
        u_lags = np.zeros((nb, 1))
        u_lags[: len(u_window)] = u_window.reshape(-1, 1)

        y_hist = y_pred[t - na : t][::-1].reshape(-1)
        x = np.concatenate([u_lags.reshape(-1), y_hist])[None, :]
        x_t = torch.tensor(x, dtype=torch.float32, device=device)
        y_t = model(x_t).cpu().numpy()[0]
        y_pred[t] = y_t

    return y_pred


def plot_series(df: pd.DataFrame, out_path: Path, title: str) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(df["Time"], df["RPM"], color="#0b7285")
    axes[0].set_ylabel("RPM")
    axes[1].plot(df["Time"], df["Voltage"], color="#ae3ec9")
    axes[1].set_ylabel("Voltage")
    axes[2].plot(df["Time"], df["Current"], color="#f08c00")
    axes[2].set_ylabel("Current")
    axes[2].set_xlabel("Time")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_scatter(df: pd.DataFrame, out_path: Path, title: str, sample: int = 5000) -> None:
    if len(df) > sample:
        df = df.sample(sample, random_state=7)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(df["RPM"], df["Voltage"], s=6, alpha=0.6)
    axes[0].set_xlabel("RPM")
    axes[0].set_ylabel("Voltage")
    axes[1].scatter(df["RPM"], df["Current"], s=6, alpha=0.6)
    axes[1].set_xlabel("RPM")
    axes[1].set_ylabel("Current")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_predictions(
    time: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
    title: str,
    start: int = 0,
    end: int | None = None,
) -> None:
    if end is None:
        end = len(time)
    time = time[start:end]
    y_true = y_true[start:end]
    y_pred = y_pred[start:end]

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(time, y_true[:, 0], label="True", color="#343a40")
    axes[0].plot(time, y_pred[:, 0], label="Pred", color="#1c7ed6")
    axes[0].set_ylabel("Voltage")
    axes[0].legend()

    axes[1].plot(time, y_true[:, 1], label="True", color="#343a40")
    axes[1].plot(time, y_pred[:, 1], label="Pred", color="#e8590c")
    axes[1].set_ylabel("Current")
    axes[1].set_xlabel("Time")
    axes[1].legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nb", type=int, default=10)
    parser.add_argument("--na", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, nargs=2, default=[64, 64])
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    set_seed(args.seed)

    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    models_dir = root / "models"
    plots_dir = models_dir / "plots"
    ckpt_dir = models_dir / "checkpoints"
    best_dir = models_dir / "best"

    train_df = load_training_data(data_dir / "Training_Data_V1.csv.xlsx")
    plot_series(train_df, plots_dir / "train_series.png", "Training Series")
    plot_scatter(train_df, plots_dir / "train_scatter.png", "Training RPM Relations")

    u = train_df[["RPM"]].to_numpy()
    y = train_df[["Voltage", "Current"]].to_numpy()
    scaler_u = StandardScaler()
    scaler_y = StandardScaler()
    u_s = scaler_u.fit_transform(u)
    y_s = scaler_y.fit_transform(y)

    x_all, y_all = make_lagged(u_s, y_s, args.nb, args.na)
    split = int(0.8 * len(x_all))
    x_train, y_train = x_all[:split], y_all[:split]
    x_val, y_val = x_all[split:], y_all[split:]

    train_ds = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(x_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32),
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NARXNet(in_dim=x_train.shape[1], hidden=tuple(args.hidden)).to(device)

    history = train_model(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        ckpt_dir=ckpt_dir,
        best_dir=best_dir,
    )

    # Open-loop prediction on validation
    val_pred = predict_open_loop(model, x_val, device=device)
    val_pred_orig = scaler_y.inverse_transform(val_pred)
    y_val_orig = scaler_y.inverse_transform(y_val)

    val_mse_orig = np.mean((val_pred_orig - y_val_orig) ** 2)
    val_mse_scaled = np.mean((val_pred - y_val) ** 2)
    print(f"Open-loop val MSE (scaled): {val_mse_scaled:.6e}")
    print(f"Open-loop val MSE (orig):   {val_mse_orig:.6e}")

    val_time = train_df["Time"].to_numpy()[max(args.nb, args.na) + split : max(args.nb, args.na) + split + len(y_val)]
    plot_predictions(
        val_time,
        y_val_orig,
        val_pred_orig,
        plots_dir / "val_open_loop.png",
        "Validation Open-Loop Prediction",
    )

    # Closed-loop evaluation on test datasets
    test_sets = load_test_datasets(data_dir / "Test_Data.xlsx")
    for idx, df in enumerate(test_sets, start=1):
        u_test = df[["RPM"]].to_numpy()
        y_test = df[["Voltage", "Current"]].to_numpy()
        u_test_s = scaler_u.transform(u_test)
        y_test_s = scaler_y.transform(y_test)

        y_pred_s = simulate_closed_loop(
            model=model,
            u=u_test_s,
            y_true=y_test_s,
            nb=args.nb,
            na=args.na,
            device=device,
        )
        y_pred = scaler_y.inverse_transform(y_pred_s)

        test_mse = np.mean((y_pred - y_test) ** 2)
        print(f"Test set {idx} closed-loop MSE (orig): {test_mse:.6e}")

        plot_predictions(
            df["Time"].to_numpy(),
            y_test,
            y_pred,
            plots_dir / f"test{idx}_closed_loop.png",
            f"Test Set {idx} Closed-Loop Prediction",
        )


if __name__ == "__main__":
    main()
