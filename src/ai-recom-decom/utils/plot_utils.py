from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def configure_plot_style() -> None:
    """Seaborn 스타일과 OS별 한글 폰트를 설정합니다."""
    sns.set_theme(style="whitegrid", context="notebook")
    system_name = platform.system()
    if system_name == "Windows":
        plt.rcParams["font.family"] = "Malgun Gothic"
    elif system_name == "Darwin":
        plt.rcParams["font.family"] = "AppleGothic"
    else:
        plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


def resolve_output_path(filename: str, output_dir: Path | str | None = None) -> Path:
    """시각화 이미지 저장 경로를 생성·반환합니다. 기본 경로는 프로젝트 루트의 outputs/입니다."""
    if output_dir is None:
        base_dir = Path(__file__).resolve().parents[3] / "outputs"
    else:
        base_dir = Path(output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / filename


def save_figure(fig: plt.Figure, filename: str, output_dir: Path | str | None = None) -> Path:
    """Figure를 고해상도 PNG로 저장하고 리소스를 정리합니다."""
    out_path = resolve_output_path(filename, output_dir)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path
