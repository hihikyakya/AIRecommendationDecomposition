""" 자주 쓰는 모듈 묶음"""
from typing import Any
import numpy as np
import pandas as pd


def rmse(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """NumPy로 RMSE(Root Mean Squared Error)를 직접 계산합니다."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mae(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """NumPy로 MAE(Mean Absolute Error)를 직접 계산합니다."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(yt - yp)))


def build_id_mappings(
    train_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict[int, int], dict[int, int]]:
    """학습 데이터의 user_id, movie_id를 정렬된 0-based 행/열 인덱스로 매핑합니다."""
    idx_to_user = np.sort(train_df["user_id"].unique())
    idx_to_item = np.sort(train_df["movie_id"].unique())
    user_to_idx = {int(uid): idx for idx, uid in enumerate(idx_to_user)}
    item_to_idx = {int(mid): idx for idx, mid in enumerate(idx_to_item)}
    return idx_to_user, idx_to_item, user_to_idx, item_to_idx


def encode_interactions(
    df: pd.DataFrame,
    user_to_idx: dict[int, int],
    item_to_idx: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(user_id, movie_id, rating)을 인덱스 배열과 평점 배열로 변환합니다. 미관측 ID는 -1입니다."""
    u_idx = df["user_id"].map(user_to_idx).fillna(-1).to_numpy(dtype=np.int64)
    i_idx = df["movie_id"].map(item_to_idx).fillna(-1).to_numpy(dtype=np.int64)
    ratings = df["rating"].to_numpy(dtype=np.float64)
    return u_idx, i_idx, ratings


def fit_bias_baseline(train_df: pd.DataFrame) -> dict[str, Any]:
    """편향 베이스라인 모델(r_hat = mu + b_u + b_i)을 학습합니다.

    - mu: 학습 평점 전체 평균
    - b_i: 아이템 i의 (r - mu) 평균
    - b_u: 유저 u의 (r - mu - b_i) 평균
    """
    mu = float(train_df["rating"].mean())
    item_residuals = train_df["rating"] - mu
    b_i = item_residuals.groupby(train_df["movie_id"]).mean() # mu_user_residual

    train_bi = train_df["movie_id"].map(b_i).fillna(0.0)
    user_residuals = train_df["rating"] - mu - train_bi
    b_u = user_residuals.groupby(train_df["user_id"]).mean() # mu_item_residual

    return {"mu": mu, "b_i": b_i, "b_u": b_u}


def predict_bias_baseline(baseline_model: dict[str, Any], eval_df: pd.DataFrame) -> np.ndarray:
    """편향 베이스라인 모델로 평점을 예측합니다. 미관측 유저·아이템 편향은 0입니다."""
    mu = float(baseline_model["mu"])
    user_bias = eval_df["user_id"].map(baseline_model["b_u"]).fillna(0.0).to_numpy(dtype=np.float64)
    item_bias = eval_df["movie_id"].map(baseline_model["b_i"]).fillna(0.0).to_numpy(dtype=np.float64)
    return mu + user_bias + item_bias


def predict_mf_indices(
    model: dict[str, Any],
    u_idx: np.ndarray,
    i_idx: np.ndarray,
) -> np.ndarray:
    """인코딩된 인덱스 배열에 대해 MF 예측 평점(mu + b_u + b_i + p_u^T q_i)을 계산합니다."""
    mu = float(model["mu"])
    b_u = model["b_u"]
    b_i = model["b_i"]
    P = model["P"]
    Q = model["Q"]

    preds = np.full(len(u_idx), mu, dtype=np.float64)
    u_valid = u_idx >= 0
    i_valid = i_idx >= 0
    both_valid = u_valid & i_valid

    if np.any(u_valid):
        preds[u_valid] += b_u[u_idx[u_valid]]
    if np.any(i_valid):
        preds[i_valid] += b_i[i_idx[i_valid]]
    if np.any(both_valid):
        preds[both_valid] += np.sum(P[u_idx[both_valid]] * Q[i_idx[both_valid]], axis=1)

    return preds


def predict_mf(model: dict[str, Any], eval_df: pd.DataFrame) -> np.ndarray:
    """학습된 MF 모델로 DataFrame의 (user_id, movie_id) 평점을 예측합니다."""
    u_idx, i_idx, _ = encode_interactions(eval_df, model["user_to_idx"], model["item_to_idx"])
    return predict_mf_indices(model, u_idx, i_idx)
