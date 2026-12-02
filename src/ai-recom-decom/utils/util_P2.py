from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .mf_common import (
    build_id_mappings,
    encode_interactions,
    predict_mf,
    predict_mf_indices,
    rmse,
    mae,
)
from .plot_utils import configure_plot_style, save_figure


def train(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
    n_factors: int = 10,
    lr: float = 0.01,
    reg: float = 0.05,
    n_epochs: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """SGD로 편향 포함 행렬분해(r_hat = mu + b_u + b_i + p_u^T q_i)를 학습합니다."""
    idx_to_user, idx_to_item, user_to_idx, item_to_idx = build_id_mappings(train_df)
    tr_u, tr_i, tr_r = encode_interactions(train_df, user_to_idx, item_to_idx)

    te_u = te_i = te_r = None
    if test_df is not None and len(test_df) > 0:
        te_u, te_i, te_r = encode_interactions(test_df, user_to_idx, item_to_idx)

    n_users = len(idx_to_user)
    n_items = len(idx_to_item)
    mu = float(np.mean(tr_r))

    rng = np.random.default_rng(seed)
    P_init = rng.normal(0.0, 0.1, size=(n_users, n_factors))
    Q_init = rng.normal(0.0, 0.1, size=(n_items, n_factors))

    # 94만 건 순회 시 NumPy 단건 디스패치 오버헤드를 줄이기 위해 Python list 버퍼 사용
    P_list = P_init.tolist()
    Q_list = Q_init.tolist()
    bu_list = [0.0] * n_users
    bi_list = [0.0] * n_items

    history: list[dict[str, float | int]] = []
    P = P_init
    Q = Q_init
    b_u = np.zeros(n_users, dtype=np.float64)
    b_i = np.zeros(n_items, dtype=np.float64)

    for epoch in range(1, n_epochs + 1):
        perm = rng.permutation(len(tr_r))
        u_seq = tr_u[perm].tolist()
        i_seq = tr_i[perm].tolist()
        r_seq = tr_r[perm].tolist()

        for u, i, r in zip(u_seq, i_seq, r_seq):
            pu = P_list[u]
            qi = Q_list[i]
            dot = sum(a * b for a, b in zip(pu, qi))
            pred = mu + bu_list[u] + bi_list[i] + dot
            err = r - pred

            bu_list[u] += lr * (err - reg * bu_list[u])
            bi_list[i] += lr * (err - reg * bi_list[i])

            for k in range(n_factors):
                pk = pu[k]
                qk = qi[k]
                pu[k] = pk + lr * (err * qk - reg * pk)
                qi[k] = qk + lr * (err * pk - reg * qk)

        P = np.asarray(P_list, dtype=np.float64)
        Q = np.asarray(Q_list, dtype=np.float64)
        b_u = np.asarray(bu_list, dtype=np.float64)
        b_i = np.asarray(bi_list, dtype=np.float64)

        snapshot = {
            "mu": mu,
            "b_u": b_u,
            "b_i": b_i,
            "P": P,
            "Q": Q,
        }
        train_pred = predict_mf_indices(snapshot, tr_u, tr_i)
        train_rmse = rmse(tr_r, train_pred)

        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_rmse": train_rmse,
        }
        if te_u is not None and te_i is not None and te_r is not None:
            test_pred = predict_mf_indices(snapshot, te_u, te_i)
            row["test_rmse"] = rmse(te_r, test_pred)

        history.append(row)

    return {
        "method": "SGD",
        "mu": mu,
        "b_u": b_u,
        "b_i": b_i,
        "P": P,
        "Q": Q,
        "idx_to_user": idx_to_user,
        "idx_to_item": idx_to_item,
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "n_factors": n_factors,
        "lr": lr,
        "reg": reg,
        "n_epochs": n_epochs,
        "seed": seed,
        "history": history,
    }


def test(model: dict[str, Any], eval_df: pd.DataFrame) -> dict[str, Any]:
    """학습된 SGD MF 모델로 eval_df의 평점을 예측하고 RMSE·MAE를 계산합니다."""
    predictions = predict_mf(model, eval_df)
    y_true = eval_df["rating"].to_numpy(dtype=np.float64)
    return {
        "rmse": rmse(y_true, predictions),
        "mae": mae(y_true, predictions),
        "predictions": predictions,
    }


def plot_sgd_vs_baseline(
    history_df: pd.DataFrame,
    baseline_train_rmse: float,
    baseline_test_rmse: float,
    output_dir: Path | str | None = None,
) -> Path:
    """SGD MF의 epoch별 학습·테스트 RMSE 추이를 편향 베이스라인과 비교한 그래프를 저장합니다."""
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(9.5, 5.2))

    epochs = history_df["epoch"]
    ax.plot(
        epochs,
        history_df["train_rmse"],
        marker="o",
        linewidth=2.2,
        color="#4C72B0",
        label="SGD MF Train RMSE",
    )
    if "test_rmse" in history_df.columns:
        ax.plot(
            epochs,
            history_df["test_rmse"],
            marker="s",
            linewidth=2.2,
            color="#DD8452",
            label="SGD MF Test RMSE",
        )

    ax.axhline(
        baseline_train_rmse,
        color="#4C72B0",
        linestyle="--",
        linewidth=1.5,
        alpha=0.8,
        label=f"Baseline Train RMSE ({baseline_train_rmse:.4f})",
    )
    ax.axhline(
        baseline_test_rmse,
        color="#C44E52",
        linestyle="--",
        linewidth=1.8,
        label=f"Baseline Test RMSE ({baseline_test_rmse:.4f})",
    )

    if "test_rmse" in history_df.columns:
        better = history_df[history_df["test_rmse"] < baseline_test_rmse]
        if len(better) > 0:
            first_row = better.iloc[0]
            ax.annotate(
                f"Epoch {int(first_row['epoch'])} 역전\n({first_row['test_rmse']:.4f})",
                xy=(first_row["epoch"], first_row["test_rmse"]),
                xytext=(first_row["epoch"] + 0.8, first_row["test_rmse"] + 0.012),
                arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.1},
                fontsize=9,
                fontweight="bold",
            )
        last_row = history_df.iloc[-1]
        ax.annotate(
            f"최종 {last_row['test_rmse']:.4f}",
            xy=(last_row["epoch"], last_row["test_rmse"]),
            xytext=(last_row["epoch"] - 1.6, last_row["test_rmse"] - 0.015),
            arrowprops={"arrowstyle": "->", "color": "#DD8452", "lw": 1.1},
            fontsize=9,
            fontweight="bold",
            color="#B85D19",
        )

    ax.set_xticks(epochs)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE")
    ax.set_title("SGD MF Epoch별 학습·테스트 RMSE vs 편향 베이스라인 (η=0.01, λ=0.05)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)

    return save_figure(fig, "p2_sgd_vs_baseline.png", output_dir)
