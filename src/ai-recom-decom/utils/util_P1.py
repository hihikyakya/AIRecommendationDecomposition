import pandas as pd
import numpy as np


def get_density(matrix_or_df: pd.DataFrame | np.ndarray) -> float:
    """유저-영화 행렬의 밀도(|Ω| / (|U| * |I|))를 계산."""
    if isinstance(matrix_or_df, pd.DataFrame):
        # 0이 아니거나 결측치가 아닌 유효 평가 칸 수
        if matrix_or_df.isna().any().any():
            observed = matrix_or_df.notna().sum().sum()
        else:
            observed = (matrix_or_df > 0).sum().sum()
        total_cells = matrix_or_df.shape[0] * matrix_or_df.shape[1]
    else:
        arr = np.array(matrix_or_df)
        observed = np.count_nonzero(~np.isnan(arr) & (arr > 0))
        total_cells = arr.size

    return float(observed / total_cells) if total_cells > 0 else 0.0