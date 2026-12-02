from .services.parser import parse_data
from .services import P1, P2, P3, P4

from typing import Literal
from pathlib import Path


def main(split:Literal["train", "test"], df_path: Path | str):
    df_problem=parse_data(df_path)
    P1.solve(df_problem)
    P2.solve(df_problem, split)
    P3.solve(df_problem, split)
    P4.solve(df_problem)


if __name__ == "__main__":
    main(*args)
