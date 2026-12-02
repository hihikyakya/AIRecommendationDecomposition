from pathlib import Path
from typing import Any, Sequence
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .mf_common import build_id_mappings, encode_interactions
from .plot_utils import configure_plot_style, save_figure


def _get_density(matrix_or_df: pd.DataFrame | np.ndarray) -> float:
    """유저-영화 행렬의 밀도(|Ω| / (|U| * |I|))를 계산."""
    if isinstance(matrix_or_df, pd.DataFrame):
        # 0이 아니거나 결측치가 아닌 유효 평가 칸 수
        if matrix_or_df.isna().any().any():
            observed = matrix_or_df.notna().sum().sum()
        else:
            observed = (matrix_or_df > 0).sum().sum()
        total_cells = matrix_or_df.shape[0] * matrix_or_df.shape[1]
    else:
        arr = np.array(matrix_or_df)
        observed = np.count_nonzero(~np.isnan(arr) & (arr > 0))
        total_cells = arr.size

    return float(observed / total_cells) if total_cells > 0 else 0.0


def compute_rating_matrix_stats(train_df: pd.DataFrame) -> dict[str, Any]:
    """학습 데이터의 유저 수, 아이템 수, 관측 평점 수, 전체 칸 수, 밀도를 계산합니다."""
    _, _, user_to_idx, item_to_idx = build_id_mappings(train_df)
    n_users = len(user_to_idx)
    n_items = len(item_to_idx)
    total_cells = n_users * n_items

    # [관측 평점 수] (user_id, movie_id) 관측 행렬을 float32로 구성해 get_density로 밀도 계산
    u_idx, i_idx, ratings = encode_interactions(train_df, user_to_idx, item_to_idx)
    rating_matrix = np.zeros((n_users, n_items), dtype=np.float32)
    rating_matrix[u_idx, i_idx] = ratings.astype(np.float32)

    n_ratings = int(len(train_df))
    n_unique_pairs = int(np.count_nonzero(rating_matrix > 0))
    density = _get_density(rating_matrix)

    return {
        "n_users": n_users,
        "n_items": n_items,
        "n_ratings": n_ratings,
        "n_unique_pairs": n_unique_pairs,
        "has_duplicate_pairs": n_ratings != n_unique_pairs,
        "total_cells": total_cells,
        "density": density,
    }


def compare_mf_parameters(
    n_users: int,
    n_items: int,
    n_ratings: int,
    d_values: Sequence[int] = (10, 50, 100),
) -> pd.DataFrame:
    """잠재 차원 d별 MF 파라미터 수를 평점 행렬 칸 수(|U|*|I|) 및 관측 평점 수(|Ω|)와 비교합니다."""
    total_cells = n_users * n_items
    rows = []
    for d in d_values:
        # 순수 잠재요인 행렬 P(|U| x d), Q(|I| x d) 파라미터 수
        mf_params = (n_users + n_items) * d
        # 편향 포함 MF(mu + b_u + b_i + p_u^T q_i) 파라미터 수
        biased_mf_params = mf_params + n_users + n_items + 1
        rows.append(
            {
                "d": int(d),
                "MF 파라미터 수 (P, Q)": mf_params,
                "편향 포함 MF 파라미터 수": biased_mf_params,
                "평점 행렬 칸 수 (|U|*|I|)": total_cells,
                "칸 수 대비 비율(%)": (mf_params / total_cells) * 100.0 if total_cells > 0 else 0.0,
                "압축 배율 (칸 수 / MF)": (total_cells / mf_params) if mf_params > 0 else 0.0,
                "관측 평점 대비 비율(%)": (mf_params / n_ratings) * 100.0 if n_ratings > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def plot_parameter_comparison(
    stats: dict[str, Any],
    param_df: pd.DataFrame,
    output_dir: Path | str | None = None,
) -> Path:
    """d별 MF 파라미터 수를 평점 행렬 칸 수 및 관측 평점 수와 비교한 차트를 저장합니다."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    d_labels = [f"d={int(d)}" for d in param_df["d"]]
    x = np.arange(len(d_labels))
    width = 0.36

    # 좌측: 파라미터 수 vs 행렬 칸 수 / 관측 평점 수 (로그 스케일)
    ax0 = axes[0]
    bars_mf = ax0.bar(
        x - width / 2,
        param_df["MF 파라미터 수 (P, Q)"],
        width=width,
        label="MF (P, Q)",
        color="#4C72B0",
    )
    bars_biased = ax0.bar(
        x + width / 2,
        param_df["편향 포함 MF 파라미터 수"],
        width=width,
        label="편향 포함 MF",
        color="#55A868",
    )
    ax0.axhline(
        stats["n_unique_pairs"],
        color="#DD8452",
        linestyle="--",
        linewidth=1.8,
        label=f"관측 평점 수 |Ω| ({stats['n_unique_pairs']:,})",
    )
    ax0.axhline(
        stats["total_cells"],
        color="#C44E52",
        linestyle=":",
        linewidth=2.0,
        label=f"행렬 전체 칸 수 ({stats['total_cells']:,})",
    )
    ax0.set_yscale("log")
    ax0.set_xticks(x)
    ax0.set_xticklabels(d_labels)
    ax0.set_ylabel("파라미터 / 셀 수 (log scale)")
    ax0.set_title("잠재 차원 d별 MF 파라미터 수 vs 평점 행렬 규모", fontweight="bold")
    ax0.set_ylim(top=max(stats["total_cells"], int(param_df["편향 포함 MF 파라미터 수"].max())) * 3.0)
    ax0.legend(loc="upper left", fontsize=8.5)

    for bar in list(bars_mf) + list(bars_biased):
        h = bar.get_height()
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            h * 1.12,
            f"{int(h):,}",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=15,
        )

    # 우측: 관측 평점(|Ω|) 대비 파라미터 비율(%)
    ax1 = axes[1]
    obs_ratio_pure = (param_df["MF 파라미터 수 (P, Q)"] / stats["n_unique_pairs"]) * 100.0
    obs_ratio_biased = (param_df["편향 포함 MF 파라미터 수"] / stats["n_unique_pairs"]) * 100.0
    y = np.arange(len(d_labels))

    ax1.barh(y + width / 2, obs_ratio_pure, height=width, label="MF (P, Q)", color="#4C72B0")
    ax1.barh(y - width / 2, obs_ratio_biased, height=width, label="편향 포함 MF", color="#55A868")
    ax1.axvline(100.0, color="#C44E52", linestyle="--", linewidth=1.8, label="관측 평점 수 100% 기준선")
    ax1.set_yticks(y)
    ax1.set_yticklabels(d_labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("관측 평점 수(|Ω|) 대비 파라미터 비율 (%)")
    ax1.set_title("관측 평점 수 대비 모델 자유도 비율", fontweight="bold")
    max_ratio = float(max(obs_ratio_biased.max(), 100.0))
    ax1.set_xlim(0, max_ratio * 1.2)
    ax1.legend(loc="upper right", fontsize=8.5)

    for idx, (rp, rb) in enumerate(zip(obs_ratio_pure, obs_ratio_biased)):
        ax1.text(rp + max_ratio * 0.015, idx + width / 2, f"{rp:.1f}%", va="center", fontsize=8.5)
        ax1.text(rb + max_ratio * 0.015, idx - width / 2, f"{rb:.1f}%", va="center", fontsize=8.5)

    return save_figure(fig, "p1_parameter_comparison.png", output_dir)
