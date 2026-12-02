from pathlib import Path
from typing import Any, Literal
import pandas as pd

from .parser import split_eval_data
from ..utils.mf_common import fit_bias_baseline, predict_bias_baseline, rmse
from ..utils.util_P2 import plot_sgd_vs_baseline, train as train_sgd, test as test_sgd


def solve(
    df_problem: pd.DataFrame,
    split: Literal["train", "test"] = "train",
    n_factors: int = 10,
    lr: float = 0.01,
    reg: float = 0.05,
    n_epochs: int = 15,
    seed: int = 42,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """문제 2: SGD로 MF를 학습하고 epoch별 학습·테스트 RMSE를 편향 베이스라인과 비교합니다."""
    print("=" * 72)
    print("문제 2. SGD로 MF 학습 (η = 0.01, λ = 0.05)")
    print("=" * 72)

    train_df, test_df = split_eval_data(df_problem, split=split)

    # 1. 편향 베이스라인 (mu + b_u + b_i) 학습 및 평가
    baseline_model = fit_bias_baseline(train_df)
    base_train_pred = predict_bias_baseline(baseline_model, train_df)
    base_test_pred = predict_bias_baseline(baseline_model, test_df)
    base_train_rmse = rmse(train_df["rating"], base_train_pred)
    base_test_rmse = rmse(test_df["rating"], base_test_pred)

    # 2. SGD MF 학습 (epoch별 학습·테스트 RMSE 기록)
    model = train_sgd(
        train_df=train_df,
        test_df=test_df,
        n_factors=n_factors,
        lr=lr,
        reg=reg,
        n_epochs=n_epochs,
        seed=seed,
    )
    final_eval = test_sgd(model, test_df)

    history_df = pd.DataFrame(model["history"])
    history_df["baseline_train_rmse"] = base_train_rmse
    history_df["baseline_test_rmse"] = base_test_rmse
    history_df["test_diff_vs_baseline"] = history_df["test_rmse"] - base_test_rmse

    print(f"\n[편향 베이스라인 (r_hat = mu + b_u + b_i)]")
    print(f"- 학습 RMSE:   {base_train_rmse:.4f}")
    print(f"- 테스트 RMSE: {base_test_rmse:.4f}")

    print(
        f"\n[SGD MF 학습 결과 (d={n_factors}, η={lr}, λ={reg}, epochs={n_epochs}, seed={seed})]"
    )
    display_df = history_df.rename(
        columns={
            "epoch": "Epoch",
            "train_rmse": "SGD Train RMSE",
            "test_rmse": "SGD Test RMSE",
            "baseline_train_rmse": "Baseline Train RMSE",
            "baseline_test_rmse": "Baseline Test RMSE",
            "test_diff_vs_baseline": "Test Δ(SGD-Base)",
        }
    )
    print(
        display_df.to_string(
            index=False,
            float_format=lambda x: f"{x:+.4f}" if x < 0 else f"{x:.4f}",
        )
    )

    better_epochs = history_df[history_df["test_rmse"] < base_test_rmse]
    first_beat = int(better_epochs["epoch"].iloc[0]) if len(better_epochs) > 0 else None
    improvement_pct = ((base_test_rmse - final_eval["rmse"]) / base_test_rmse) * 100.0

    print("\n[분석]")
    if first_beat is not None:
        print(
            f"1. 초기 epoch에서는 편향과 잠재 벡터가 충분히 수렴하지 않아 베이스라인보다 오차가 크지만,\n"
            f"   epoch {first_beat}부터 SGD MF 테스트 RMSE가 편향 베이스라인({base_test_rmse:.4f})을 능가합니다."
        )
    print(
        f"2. 최종 epoch {n_epochs} 기준 테스트 RMSE는 {final_eval['rmse']:.4f}로,\n"
        f"   편향 베이스라인 대비 {base_test_rmse - final_eval['rmse']:.4f} ({improvement_pct:.2f}%) 개선되었습니다.\n"
        "3. 이는 전역·유저·아이템 평균 편향(선형 항)으로 설명되지 않는 유저-아이템 간\n"
        "   세부 취향 상호작용(p_u^T q_i)을 잠재 요인이 효과적으로 포착함을 보여줍니다."
    )
    plot_path = plot_sgd_vs_baseline(
        history_df=history_df,
        baseline_train_rmse=base_train_rmse,
        baseline_test_rmse=base_test_rmse,
        output_dir=output_dir,
    )
    print(f"\n[시각화 저장 완료] {plot_path}")
    print("-" * 72)

    return {
        "model": model,
        "baseline_model": baseline_model,
        "history_df": history_df,
        "baseline_train_rmse": base_train_rmse,
        "baseline_test_rmse": base_test_rmse,
        "final_test_rmse": final_eval["rmse"],
        "plot_path": plot_path,
    }
