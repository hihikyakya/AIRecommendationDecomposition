from pathlib import Path
from typing import Any, Literal
import numpy as np
import pandas as pd

from .parser import parse_movies, split_eval_data
from ..utils.util_P3 import test as test_als, train as train_als
from ..utils.util_P4 import (
    compare_models,
    find_top_similar_movies,
    generate_orthogonal_matrix,
    plot_rotation_and_seed_comparison,
    plot_top5_dot_products,
    rotate_latent_factors,
)


TARGET_MOVIE_IDS = (1, 260, 2571)


def _select_best_als_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = 42,
) -> dict[str, Any]:
    """standalone 호출 시 문제 3의 9개 조합 중 테스트 RMSE가 가장 낮은 모델을 탐색·반환합니다."""
    best_model = None
    best_rmse = float("inf")
    for d in (2, 10, 50):
        for reg in (1.0, 10.0, 100.0):
            model = train_als(train_df, n_factors=d, reg=reg, n_iters=10, seed=seed)
            res = test_als(model, test_df)
            if res["rmse"] < best_rmse:
                best_rmse = res["rmse"]
                best_model = model
    assert best_model is not None
    return best_model


def solve(
    df_problem: pd.DataFrame,
    best_model: dict[str, Any] | None = None,
    movies_df: pd.DataFrame | None = None,
    split: Literal["train", "test"] = "train",
    alt_seed: int = 123,
    rot_seed: int = 99,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """문제 4: 최적 ALS 모델의 잠재공간 탐색, 직교 회전 불변성, seed 변경 비교를 수행합니다."""
    print("=" * 72)
    print("문제 4. 잠재공간 분석 (내적 Top-5, 직교 회전, Seed 변경)")
    print("=" * 72)

    train_df, test_df = split_eval_data(df_problem, split=split)
    if movies_df is None:
        movies_df = parse_movies()
    if best_model is None:
        best_model = _select_best_als_model(train_df, test_df, seed=42)

    d = int(best_model["n_factors"])
    reg = float(best_model["reg"])
    n_iters = int(best_model["n_iters"])
    base_seed = int(best_model["seed"])
    title_map = dict(zip(movies_df["movie_id"], movies_df["title"]))

    print(
        f"\n[기준 모델] ALS (d={d}, λ={reg:g}, n_iters={n_iters}, seed={base_seed})"
    )

    # 1. 세 대상 영화와 잠재 벡터 내적이 가장 큰 영화 5개 출력
    top5_results: dict[int, pd.DataFrame] = {}
    print("\n[1] 대상 영화별 잠재 벡터(q_i) 내적 Top-5 영화")
    for mid in TARGET_MOVIE_IDS:
        top5_df = find_top_similar_movies(best_model, mid, movies_df=movies_df, top_k=5)
        top5_results[mid] = top5_df
        print(f"\n- movie_id {mid}: {title_map.get(mid, '')}")
        print(
            top5_df.to_string(
                index=False,
                formatters={"dot_product": lambda x: f"{x:.4f}"},
            )
        )

    # 2. P, Q를 직교행렬 U로 회전했을 때 비교
    U = generate_orthogonal_matrix(d, seed=rot_seed)
    ortho_err = float(np.max(np.abs(U.T @ U - np.eye(d))))
    rotated_model = rotate_latent_factors(best_model, U)
    rot_cmp = compare_models(best_model, rotated_model, test_df, TARGET_MOVIE_IDS)

    print(f"\n[2] P와 Q를 직교행렬 U로 회전한 모델 비교 (max|U^T U - I| = {ortho_err:.2e})")
    print(f"- 테스트 RMSE:          원본 {rot_cmp['rmse_base']:.6f} vs 회전 {rot_cmp['rmse_other']:.6f} (차이 {rot_cmp['rmse_abs_diff']:.2e})")
    print(f"- 예측 평점 최대 절대차: {rot_cmp['pred_max_abs_diff']:.2e}")
    print(f"- 예측 평점 평균 절대차: {rot_cmp['pred_mean_abs_diff']:.2e}")
    print(f"- 예측 평점 상관계수:    {rot_cmp['pred_corr']:.12f}")
    print(f"- 잠재 행렬 P 상대변화:  {rot_cmp['P_rel_diff']:.4f} (Frobenius Δ={rot_cmp['P_frobenius_diff']:.4f})")
    print(f"- 잠재 행렬 Q 상대변화:  {rot_cmp['Q_rel_diff']:.4f} (Frobenius Δ={rot_cmp['Q_frobenius_diff']:.4f})")
    print(f"- Procrustes 정렬 오차:  {rot_cmp['Q_procrustes_rel_error']:.2e}")
    print(f"- 대상 영화 Top-5 일치수: {rot_cmp['top5_overlap']}")
    for mid in TARGET_MOVIE_IDS:
        c_base = np.round(rot_cmp["sample_coords"][mid]["base"][:4], 4)
        c_rot = np.round(rot_cmp["sample_coords"][mid]["other"][:4], 4)
        print(f"  * movie_id {mid:4d} 앞 4차원 좌표: 원본={c_base.tolist()} -> 회전={c_rot.tolist()}")

    # 3. Seed를 바꾸어 재학습했을 때 비교
    retrained_model = train_als(
        train_df=train_df,
        n_factors=d,
        reg=reg,
        n_iters=n_iters,
        seed=alt_seed,
    )
    seed_cmp = compare_models(best_model, retrained_model, test_df, TARGET_MOVIE_IDS)

    print(f"\n[3] Seed를 바꾸어 재학습한 모델 비교 (seed={base_seed} vs seed={alt_seed})")
    print(f"- 테스트 RMSE:          기준 {seed_cmp['rmse_base']:.6f} vs 재학습 {seed_cmp['rmse_other']:.6f} (차이 {seed_cmp['rmse_abs_diff']:.6f})")
    print(f"- 예측 평점 최대 절대차: {seed_cmp['pred_max_abs_diff']:.4f}")
    print(f"- 예측 평점 평균 절대차: {seed_cmp['pred_mean_abs_diff']:.4f}")
    print(f"- 예측 평점 RMSE 차이:   {seed_cmp['pred_rmse_diff']:.4f}")
    print(f"- 예측 평점 상관계수:    {seed_cmp['pred_corr']:.6f}")
    print(f"- 잠재 행렬 P 상대변화:  {seed_cmp['P_rel_diff']:.4f} (Frobenius Δ={seed_cmp['P_frobenius_diff']:.4f})")
    print(f"- 잠재 행렬 Q 상대변화:  {seed_cmp['Q_rel_diff']:.4f} (Frobenius Δ={seed_cmp['Q_frobenius_diff']:.4f})")
    print(f"- Procrustes 정렬 오차:  {seed_cmp['Q_procrustes_rel_error']:.4f}")
    print(f"- 대상 영화 Top-5 일치수: {seed_cmp['top5_overlap']}")
    for mid in TARGET_MOVIE_IDS:
        c_base = np.round(seed_cmp["sample_coords"][mid]["base"][:4], 4)
        c_seed = np.round(seed_cmp["sample_coords"][mid]["other"][:4], 4)
        print(f"  * movie_id {mid:4d} 앞 4차원 좌표: seed {base_seed}={c_base.tolist()} -> seed {alt_seed}={c_seed.tolist()}")

    print("\n[분석 요약]")
    print(
        "1. 직교 회전 (PU, QU): (PU)(QU)^T = P(UU^T)Q^T = PQ^T 이므로 모든 내적(예측 평점 및\n"
        "   영화 간 내적 순위)은 부동소수점 오차(~1e-14) 수준에서 완전히 불변입니다.\n"
        "   반면 잠재 좌표 자체는 회전축에 따라 완전히 달라집니다(회전 비식별성).\n"
        "2. Seed 변경 재학습: 행렬분해 목적함수는 비볼록(non-convex)이며 유한 반복(10회)을\n"
        "   수행하므로 초기값에 따라 미세하게 다른 국소 해(local optimum)로 수렴합니다.\n"
        "   따라서 테스트 RMSE와 예측 평점은 매우 유사하지만 정확히 동일하지 않으며,\n"
        "   잠재 좌표는 축 회전뿐 아니라 Procrustes 정렬 후에도 약간의 차이를 보입니다."
    )
    top5_plot_path = plot_top5_dot_products(
        top5_results=top5_results,
        title_map=title_map,
        output_dir=output_dir,
    )
    cmp_plot_path = plot_rotation_and_seed_comparison(
        base_model=best_model,
        rotated_model=rotated_model,
        retrained_model=retrained_model,
        eval_df=test_df,
        rot_cmp=rot_cmp,
        seed_cmp=seed_cmp,
        output_dir=output_dir,
    )
    print(f"\n[시각화 저장 완료] {top5_plot_path}")
    print(f"[시각화 저장 완료] {cmp_plot_path}")
    print("-" * 72)

    return {
        "top5_results": top5_results,
        "rotated_comparison": rot_cmp,
        "seed_comparison": seed_cmp,
        "rotated_model": rotated_model,
        "retrained_model": retrained_model,
        "plot_paths": [top5_plot_path, cmp_plot_path],
    }
