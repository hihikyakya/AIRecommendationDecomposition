from typing import Any, Sequence
import numpy as np
import pandas as pd

from .mf_common import predict_mf, rmse


def find_top_similar_movies(
    model: dict[str, Any],
    target_movie_id: int,
    movies_df: pd.DataFrame | None = None,
    top_k: int = 5,
) -> pd.DataFrame:
    """대상 영화와 아이템 잠재 벡터(q_i) 내적이 가장 큰 상위 top_k개 영화를 반환합니다."""
    item_to_idx = model["item_to_idx"]
    if target_movie_id not in item_to_idx:
        raise KeyError(f"대상 movie_id({target_movie_id})가 학습 아이템에 없습니다.")

    target_idx = item_to_idx[target_movie_id]
    Q = model["Q"]
    dots = Q @ Q[target_idx]
    dots = dots.copy()
    dots[target_idx] = -np.inf  # 자기 자신 제외

    top_indices = np.argsort(dots)[::-1][:top_k]
    idx_to_item = model["idx_to_item"]

    title_map: dict[int, str] = {}
    genre_map: dict[int, str] = {}
    if movies_df is not None:
        title_map = dict(zip(movies_df["movie_id"], movies_df["title"]))
        if "genres" in movies_df.columns:
            genre_map = dict(zip(movies_df["movie_id"], movies_df["genres"]))

    rows = []
    for rank, idx in enumerate(top_indices, start=1):
        movie_id = int(idx_to_item[idx])
        rows.append(
            {
                "rank": rank,
                "movie_id": movie_id,
                "title": title_map.get(movie_id, f"Movie {movie_id}"),
                "genres": genre_map.get(movie_id, ""),
                "dot_product": float(dots[idx]),
            }
        )

    return pd.DataFrame(rows)


def generate_orthogonal_matrix(dim: int, seed: int = 99) -> np.ndarray:
    """QR 분해로 무작위 d×d 직교행렬 U (U^T U = I)를 생성합니다."""
    rng = np.random.default_rng(seed)
    random_mat = rng.normal(0.0, 1.0, size=(dim, dim))
    U, R = np.linalg.qr(random_mat)
    # R 대각 부호를 양수로 정규화하여 일관된 직교행렬 생성
    signs = np.sign(np.diag(R))
    signs[signs == 0.0] = 1.0
    U = U * signs
    return U


def rotate_latent_factors(
    model: dict[str, Any],
    orthogonal_matrix: np.ndarray,
) -> dict[str, Any]:
    """P와 Q를 직교행렬 U로 회전(P' = P U, Q' = Q U)한 모델 복사본을 반환합니다."""
    rotated = dict(model)
    rotated["P"] = model["P"] @ orthogonal_matrix
    rotated["Q"] = model["Q"] @ orthogonal_matrix
    return rotated


def procrustes_align(
    source_Q: np.ndarray,
    target_Q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """직교 Procrustes 정렬(min_{R^T R=I} ||source_Q @ R - target_Q||_F)을 수행합니다."""
    U_svd, _, Vt_svd = np.linalg.svd(source_Q.T @ target_Q, full_matrices=False)
    R_opt = U_svd @ Vt_svd
    return source_Q @ R_opt, R_opt


def _align_factor_matrices(
    base_model: dict[str, Any],
    other_model: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """두 모델의 유저·아이템 ID 집합이 동일한지 검증하고, base_model ID 순서에 맞춰 P, Q를 정렬합니다."""
    base_u = np.asarray(base_model["idx_to_user"])
    other_u = np.asarray(other_model["idx_to_user"])
    base_i = np.asarray(base_model["idx_to_item"])
    other_i = np.asarray(other_model["idx_to_item"])

    if len(base_u) != len(other_u) or set(base_u.tolist()) != set(other_u.tolist()):
        raise ValueError("두 모델의 학습 유저 ID 집합이 일치하지 않습니다.")
    if len(base_i) != len(other_i) or set(base_i.tolist()) != set(other_i.tolist()):
        raise ValueError("두 모델의 학습 아이템 ID 집합이 일치하지 않습니다.")

    if np.array_equal(base_u, other_u):
        P_other = other_model["P"]
    else:
        u_order = [other_model["user_to_idx"][int(uid)] for uid in base_u]
        P_other = other_model["P"][u_order]

    if np.array_equal(base_i, other_i):
        Q_other = other_model["Q"]
    else:
        i_order = [other_model["item_to_idx"][int(mid)] for mid in base_i]
        Q_other = other_model["Q"][i_order]

    return P_other, Q_other


def compare_models(
    base_model: dict[str, Any],
    other_model: dict[str, Any],
    eval_df: pd.DataFrame,
    target_movie_ids: Sequence[int] = (1, 260, 2571),
) -> dict[str, Any]:
    """두 모델의 테스트 예측 평점과 잠재 좌표(P, Q) 차이를 정량 비교합니다."""
    y_true = eval_df["rating"].to_numpy(dtype=np.float64)
    pred_base = predict_mf(base_model, eval_df)
    pred_other = predict_mf(other_model, eval_df)

    rmse_base = rmse(y_true, pred_base)
    rmse_other = rmse(y_true, pred_other)

    pred_diff = pred_other - pred_base
    pred_corr = float(np.corrcoef(pred_base, pred_other)[0, 1])

    P_base, Q_base = base_model["P"], base_model["Q"]
    P_other, Q_other = _align_factor_matrices(base_model, other_model)

    Q_norm = float(np.linalg.norm(Q_base, ord="fro"))
    P_norm = float(np.linalg.norm(P_base, ord="fro"))

    Q_aligned, _ = procrustes_align(Q_other, Q_base)
    Q_procrustes_rel = float(np.linalg.norm(Q_aligned - Q_base, ord="fro") / Q_norm)

    sample_coords = {}
    for mid in target_movie_ids:
        idx_base = base_model["item_to_idx"][mid]
        idx_other = other_model["item_to_idx"][mid]
        sample_coords[mid] = {
            "base": Q_base[idx_base].copy(),
            "other": Q_other[idx_other].copy(),
        }

    top5_overlap: dict[int, int] = {}
    for mid in target_movie_ids:
        top_base = set(find_top_similar_movies(base_model, mid, top_k=5)["movie_id"])
        top_other = set(find_top_similar_movies(other_model, mid, top_k=5)["movie_id"])
        top5_overlap[mid] = len(top_base & top_other)

    return {
        "rmse_base": rmse_base,
        "rmse_other": rmse_other,
        "rmse_abs_diff": abs(rmse_other - rmse_base),
        "pred_max_abs_diff": float(np.max(np.abs(pred_diff))),
        "pred_mean_abs_diff": float(np.mean(np.abs(pred_diff))),
        "pred_rmse_diff": float(np.sqrt(np.mean(pred_diff ** 2))),
        "pred_corr": pred_corr,
        "P_frobenius_diff": float(np.linalg.norm(P_other - P_base, ord="fro")),
        "P_rel_diff": float(np.linalg.norm(P_other - P_base, ord="fro") / P_norm),
        "Q_frobenius_diff": float(np.linalg.norm(Q_other - Q_base, ord="fro")),
        "Q_rel_diff": float(np.linalg.norm(Q_other - Q_base, ord="fro") / Q_norm),
        "Q_mean_abs_diff": float(np.mean(np.abs(Q_other - Q_base))),
        "Q_procrustes_rel_error": Q_procrustes_rel,
        "sample_coords": sample_coords,
        "top5_overlap": top5_overlap,
    }
