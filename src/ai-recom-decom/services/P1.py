from pathlib import Path
from typing import Any
import pandas as pd

from ..utils.util_P1 import (
    compare_mf_parameters,
    compute_rating_matrix_stats,
    plot_parameter_comparison,
)


def solve(
    df_problem: pd.DataFrame,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """문제 1: 학습 데이터의 평점 행렬 통계와 d별 MF 파라미터 수를 비교·출력합니다."""
    print("=" * 72)
    print("문제 1. 평점 행렬과 파라미터 수")
    print("=" * 72)

    if "split" in df_problem.columns:
        train_df = df_problem[df_problem["split"] == "train"].copy()
    else:
        train_df = df_problem.copy()

    stats = compute_rating_matrix_stats(train_df)
    param_df = compare_mf_parameters(
        n_users=stats["n_users"],
        n_items=stats["n_items"],
        n_ratings=stats["n_ratings"],
        d_values=(10, 50, 100),
    )

    print("\n[학습 데이터 평점 행렬 요약 (split == 'train')]")
    print(f"- 유저 수 (|U|):       {stats['n_users']:,}")
    print(f"- 아이템 수 (|I|):     {stats['n_items']:,}")
    print(f"- 관측 평점 수 (|Ω|):  {stats['n_ratings']:,} (고유 (유저, 아이템) 쌍: {stats['n_unique_pairs']:,})")
    print(f"- 전체 행렬 칸 수:     {stats['total_cells']:,}")
    print(f"- 밀도 (|Ω|/(|U|*|I|)): {stats['density']:.6f} ({stats['density'] * 100:.4f}%)")

    print("\n[잠재 차원 d별 MF 파라미터 수와 평점 행렬 칸 수 비교]")
    print(
        param_df.to_string(
            index=False,
            formatters={
                "MF 파라미터 수 (P, Q)": lambda x: f"{x:,}",
                "편향 포함 MF 파라미터 수": lambda x: f"{x:,}",
                "평점 행렬 칸 수 (|U|*|I|)": lambda x: f"{x:,}",
                "칸 수 대비 비율(%)": lambda x: f"{x:.4f}%",
                "압축 배율 (칸 수 / MF)": lambda x: f"{x:.2f}x",
                "관측 평점 대비 비율(%)": lambda x: f"{x:.2f}%",
            },
        )
    )

    ratio_desc = ", ".join(
        f"d={int(row['d'])}: {row['칸 수 대비 비율(%)']:.2f}%"
        for _, row in param_df.iterrows()
    )
    over_obs = param_df[param_df["편향 포함 MF 파라미터 수"] > stats["n_unique_pairs"]]

    print("\n[분석]")
    print(
        f"1. 평점 행렬은 전체 칸 수({stats['total_cells']:,}) 중 {stats['density'] * 100:.2f}%만 관측된 행렬입니다.\n"
        f"2. MF는 |U|×|I| 행렬을 P(|U|×d)와 Q(|I|×d)로 저차원 분해하여,\n"
        f"   파라미터 수를 (|U|+|I|)×d로 줄입니다 ({ratio_desc})."
    )
    if len(over_obs) > 0:
        over_str = ", ".join(
            f"d={int(r['d'])}(순수 {int(r['MF 파라미터 수 (P, Q)']):,} / 편향 포함 {int(r['편향 포함 MF 파라미터 수']):,})"
            for _, r in over_obs.iterrows()
        )
        print(
            f"3. {over_str}에서는 파라미터 수가 관측 쌍 수({stats['n_unique_pairs']:,})를 넘어서므로\n"
            "   적절한 L2 정규화(λ)가 없으면 과적합(overfitting) 위험이 커집니다."
        )
    plot_path = plot_parameter_comparison(stats, param_df, output_dir=output_dir)
    print(f"\n[시각화 저장 완료] {plot_path}")
    print("-" * 72)

    return {"stats": stats, "param_df": param_df, "plot_path": plot_path}
