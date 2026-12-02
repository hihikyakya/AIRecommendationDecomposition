from pathlib import Path
from typing import Literal
import pandas as pd


def _resolve_dataset_path(filename: str, custom_path: Path | str | None = None) -> Path:
    """Resolve dataset file path from an explicit path, project root, or CWD."""
    if custom_path is not None:
        path = Path(custom_path)
        if not path.exists():
            raise FileNotFoundError(f"데이터셋 파일을 찾을 수 없습니다: {path}")
        return path

    project_root = Path(__file__).resolve().parents[3]
    candidates = [
        project_root / "resources" / "dataset" / filename,
        Path.cwd() / "resources" / "dataset" / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"기본 경로에서 데이터셋 파일을 찾을 수 없습니다: {filename} (탐색 경로: {candidates})"
    )


def parse_data(df_path: Path | str | None = None) -> pd.DataFrame:
    """MovieLens 1M 평가 데이터셋(movielens_1m_eval.csv)을 로드합니다."""
    path = _resolve_dataset_path("movielens_1m_eval.csv", df_path)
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
    path = _resolve_dataset_path("movielens_1m_movies.csv", movies_path)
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
