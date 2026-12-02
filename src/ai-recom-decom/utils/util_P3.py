from typing import Any
import numpy as np
import pandas as pd

from .mf_common import (
    build_id_mappings,
    encode_interactions,
    mae,
    predict_mf,
    rmse,
)


def _build_csr_groups(
    group_ids: np.ndarray,
    partner_ids: np.ndarray,
    ratings: np.ndarray,
    n_groups: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """엔티티(유저 또는 아이템)별 관측 평점 슬라이스를 CSR 포인터 형태로 정렬·구축합니다."""
    order = np.argsort(group_ids, kind="mergesort")
    sorted_groups = group_ids[order]
    ptr = np.searchsorted(sorted_groups, np.arange(n_groups + 1))
    return ptr, partner_ids[order], ratings[order]


def _als_update_entities(
    ptr: np.ndarray,
    partner_ids: np.ndarray,
    ratings: np.ndarray,
    mu: float,
    fixed_bias: np.ndarray,
    fixed_factors: np.ndarray,
    reg: float,
    eye_d1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """고정된 상대 편향·잠재벡터에 대해 한쪽 엔티티의 (bias, factor) 정규방정식을 풉니다."""
    n_entities = len(ptr) - 1
    d = fixed_factors.shape[1]
    out_bias = np.zeros(n_entities, dtype=np.float64)
    out_factors = np.zeros((n_entities, d), dtype=np.float64)

    for idx in range(n_entities):
        start, end = ptr[idx], ptr[idx + 1]
        if start == end:
            continue
        nbrs = partner_ids[start:end]
        target = ratings[start:end] - mu - fixed_bias[nbrs]
        Q_sub = fixed_factors[nbrs]

        # [1, q_i]로 설계행렬을 구성하여 (b_u, p_u)를 동시에 최소제곱 해로 구함
        X = np.empty((len(nbrs), d + 1), dtype=np.float64)
        X[:, 0] = 1.0
        X[:, 1:] = Q_sub

        gram = X.T @ X
        gram += reg * eye_d1
        rhs = X.T @ target
        sol = np.linalg.solve(gram, rhs)

        out_bias[idx] = sol[0]
        out_factors[idx] = sol[1:]

    return out_bias, out_factors


def train(
    train_df: pd.DataFrame,
    n_factors: int = 10,
    reg: float = 10.0,
    n_iters: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """ALS(Alternating Least Squares)로 편향 포함 행렬분해를 학습합니다."""
    idx_to_user, idx_to_item, user_to_idx, item_to_idx = build_id_mappings(train_df)
    tr_u, tr_i, tr_r = encode_interactions(train_df, user_to_idx, item_to_idx)

    n_users = len(idx_to_user)
    n_items = len(idx_to_item)
    mu = float(np.mean(tr_r))

    u_ptr, u_items, u_ratings = _build_csr_groups(tr_u, tr_i, tr_r, n_users)
    i_ptr, i_users, i_ratings = _build_csr_groups(tr_i, tr_u, tr_r, n_items)

    rng = np.random.default_rng(seed)
    P = rng.normal(0.0, 0.1, size=(n_users, n_factors))
    Q = rng.normal(0.0, 0.1, size=(n_items, n_factors))
    b_u = np.zeros(n_users, dtype=np.float64)
    b_i = np.zeros(n_items, dtype=np.float64)
    eye_d1 = np.eye(n_factors + 1, dtype=np.float64)

    for _ in range(n_iters):
        b_u, P = _als_update_entities(
            u_ptr, u_items, u_ratings, mu, b_i, Q, reg, eye_d1
        )
        b_i, Q = _als_update_entities(
            i_ptr, i_users, i_ratings, mu, b_u, P, reg, eye_d1
        )

    return {
        "method": "ALS",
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
        "reg": reg,
        "n_iters": n_iters,
        "seed": seed,
    }


def test(model: dict[str, Any], eval_df: pd.DataFrame) -> dict[str, Any]:
    """학습된 ALS MF 모델로 eval_df의 평점을 예측하고 RMSE·MAE를 계산합니다."""
    predictions = predict_mf(model, eval_df)
    y_true = eval_df["rating"].to_numpy(dtype=np.float64)
    return {
        "rmse": rmse(y_true, predictions),
        "mae": mae(y_true, predictions),
        "predictions": predictions,
    }
