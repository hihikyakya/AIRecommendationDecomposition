from pathlib import Path
from typing import Any, Literal, Sequence
import pandas as pd

from .parser import split_eval_data
from ..utils.util_P3 import (
    plot_als_grid_heatmaps,
    test as test_als,
    train as train_als,
)


def solve(
    df_problem: pd.DataFrame,
    split: Literal["train", "test"] = "train",
    d_values: Sequence[int] = (2, 10, 50),
    reg_values: Sequence[float] = (1.0, 10.0, 100.0),
    n_iters: int = 10,
    seed: int = 42,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """문제 3: ALS로 d ∈ {2, 10, 50}, λ ∈ {1, 10, 100} (10회 반복) 9개 조합을 비교합니다."""
    print("=" * 72)
    print("문제 3. ALS와 d, λ (10회 반복, 9개 조합)")
    print("=" * 72)

    train_df, test_df = split_eval_data(df_problem, split=split)

    records: list[dict[str, Any]] = []
    best_model: dict[str, Any] | None = None
    best_test_rmse = float("inf")
    best_config: dict[str, Any] | None = None

    for d in d_values:
        for reg in reg_values:
            model = train_als(
                train_df=train_df,
                n_factors=d,
                reg=reg,
                n_iters=n_iters,
                seed=seed,
            )
            train_res = test_als(model, train_df)
            test_res = test_als(model, test_df)

            row = {
                "d": int(d),
                "lambda": float(reg),
                "train_rmse": train_res["rmse"],
                "test_rmse": test_res["rmse"],
                "gap": test_res["rmse"] - train_res["rmse"],
            }
            records.append(row)

            if test_res["rmse"] < best_test_rmse:
                best_test_rmse = test_res["rmse"]
                best_model = model
                best_config = row

    results_df = pd.DataFrame(records)

    print("\n[ALS 9개 조합 학습·테스트 RMSE 비교]")
    print(
        results_df.to_string(
            index=False,
            formatters={
                "lambda": lambda x: f"{x:g}",
                "train_rmse": lambda x: f"{x:.4f}",
                "test_rmse": lambda x: f"{x:.4f}",
                "gap": lambda x: f"{x:+.4f}",
            },
        )
    )

    train_pivot = results_df.pivot(index="d", columns="lambda", values="train_rmse")
    test_pivot = results_df.pivot(index="d", columns="lambda", values="test_rmse")

    print("\n[학습 RMSE 피벗 (행=d, 열=λ)]")
    print(train_pivot.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n[테스트 RMSE 피벗 (행=d, 열=λ)]")
    print(test_pivot.to_string(float_format=lambda x: f"{x:.4f}"))

    assert best_config is not None and best_model is not None
    print(
        f"\n[최적 모델] d = {best_config['d']}, λ = {best_config['lambda']:g} "
        f"(Train RMSE = {best_config['train_rmse']:.4f}, Test RMSE = {best_config['test_rmse']:.4f})"
    )

    best_d = int(best_config["d"])
    best_lam = float(best_config["lambda"])
    min_lam = float(min(reg_values))
    max_lam = float(max(reg_values))

    print("\n[분석]")
    print(
        f"1. 잠재 차원(d)과 표현력: 작은 d는 표현력이 제한되고, 큰 d는 학습 RMSE를 크게 낮추지만\n"
        "   정규화가 약할 경우 테스트 오차가 증가하는 과적합 경향을 보입니다.\n"
        f"2. 정규화(λ) 효과: 최소 λ={min_lam:g}에서는 학습 오차가 가장 낮지만 과적합 위험이 크고,\n"
        f"   최대 λ={max_lam:g}에서는 잠재 요인과 편향이 과도하게 축소되어 과소적합(underfitting)이 됩니다.\n"
        f"3. 균형점: d={best_d}, λ={best_lam:g} 조합이 테스트 RMSE {best_config['test_rmse']:.4f}로\n"
        f"   {len(results_df)}개 조합 중 가장 우수한 일반화 성능을 보입니다."
    )
    plot_path = plot_als_grid_heatmaps(
        train_pivot=train_pivot,
        test_pivot=test_pivot,
        best_config=best_config,
        output_dir=output_dir,
    )
    print(f"\n[시각화 저장 완료] {plot_path}")
    print("-" * 72)

    return {
        "results_df": results_df,
        "train_pivot": train_pivot,
        "test_pivot": test_pivot,
        "best_model": best_model,
        "best_config": best_config,
        "plot_path": plot_path,
    }
