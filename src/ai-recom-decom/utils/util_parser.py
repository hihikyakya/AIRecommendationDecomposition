from pathlib import Path


def resolve_dataset_path(filename: str, custom_path: Path | str | None = None) -> Path:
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