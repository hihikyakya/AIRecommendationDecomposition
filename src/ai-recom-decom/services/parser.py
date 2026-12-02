from pathlib import Path
from typing import Literal
import pandas as pd

from ..utils.util_parser import resolve_dataset_path


def parse_eval(df_path: Path | str | None = None) -> pd.DataFrame:
    """MovieLens 1M 평가 데이터셋(movielens_1m_eval.csv)을 로드합니다."""
    path = resolve_dataset_path("movielens_1m_eval.csv", df_path)
    return pd.read_csv(path)


def parse_movies(
    movies_path: Path | str | None = None,
    eval_path: Path | str | None = None,
) -> pd.DataFrame:
    """MovieLens 1M 영화 메타데이터(movielens_1m_movies.csv)를 로드합니다."""
    if movies_path is None and eval_path is not None:
        sibling = Path(eval_path).resolve().parent / "movielens_1m_movies.csv"
        if sibling.exists():
            movies_path = sibling
    path = resolve_dataset_path("movielens_1m_movies.csv", movies_path)
    return pd.read_csv(path)


def split_eval_data(
    df_problem: pd.DataFrame,
    split: Literal["train", "test"] = "train",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """split 열을 기준으로 학습(train)과 평가(test) 데이터프레임으로 분할합니다."""
    if "split" not in df_problem.columns:
        raise ValueError("입력 데이터프레임에 'split' 열이 존재하지 않습니다.")

    eval_split = "test" if split == "train" else "train"
    train_df = df_problem[df_problem["split"] == split].copy()
    test_df = df_problem[df_problem["split"] == eval_split].copy()
    return train_df, test_df
