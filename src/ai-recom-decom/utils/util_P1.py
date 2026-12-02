from typing import Any, Sequence
import numpy as np
import pandas as pd

from .mf_common import build_id_mappings, encode_interactions


def get_density(matrix_or_df: pd.DataFrame | np.ndarray) -> float:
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

    # (user_id, movie_id) 관측 행렬을 float32로 구성해 get_density로 밀도 계산
    u_idx, i_idx, ratings = encode_interactions(train_df, user_to_idx, item_to_idx)
    rating_matrix = np.zeros((n_users, n_items), dtype=np.float32)
    rating_matrix[u_idx, i_idx] = ratings.astype(np.float32)

    n_ratings = int(len(train_df))
    n_unique_pairs = int(np.count_nonzero(rating_matrix > 0))
    density = get_density(rating_matrix)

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
