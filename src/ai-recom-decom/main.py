import argparse
import importlib
from pathlib import Path
import sys
from typing import Any, Literal

if __package__ in (None, ""):
    _src_dir = str(Path(__file__).resolve().parents[1])
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)
    importlib.import_module("ai-recom-decom")
    __package__ = "ai-recom-decom"

from .services import P1, P2, P3, P4
from .services.parser import parse_data, parse_movies


def main(
    split: Literal["train", "test"] = "train",
    df_path: Path | str | None = None,
) -> dict[str, Any]:
    """추천시스템 행렬분해 레포트 과제(문제 1~4) 전체 파이프라인을 실행합니다."""
    df_problem = parse_data(df_path)
    movies_df = parse_movies(eval_path=df_path)

    p1_res = P1.solve(df_problem)
    p2_res = P2.solve(df_problem, split)
    p3_res = P3.solve(df_problem, split)
    p4_res = P4.solve(
        df_problem,
        best_model=p3_res["best_model"],
        movies_df=movies_df,
        split=split,
    )
    return {"P1": p1_res, "P2": p2_res, "P3": p3_res, "P4": p4_res}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MovieLens 1M 행렬분해(Matrix Factorization) 과제 실행"
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        default="train",
        help="학습에 사용할 split 값 (기본값: train)",
    )
    parser.add_argument(
        "--df-path",
        type=str,
        default=None,
        help="movielens_1m_eval.csv 경로 (생략 시 기본 dataset 경로 사용)",
    )
    args = parser.parse_args()
    main(split=args.split, df_path=args.df_path)
