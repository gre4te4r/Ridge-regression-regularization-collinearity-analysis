"""Ve 4 bieu do chuan cua bao cao tu bang ket qua tong hop."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 12.5,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.8,
        "figure.dpi": 200,
        "savefig.dpi": 300,
    })


def plot_fig1_condition_number(df: pd.DataFrame, out_path: Path) -> None:
    """Hinh 1: Anh huong cua tham so dieu chuan lambda len so dieu kien kappa_2(A) (TN1)."""
    tn1 = (
        df.loc[df["experiment"] == "TN1", ["lambda", "cond_A"]]
        .drop_duplicates(subset=["lambda"])
        .sort_values("lambda")
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.loglog(
        tn1["lambda"],
        tn1["cond_A"],
        marker="o",
        linewidth=1.8,
        markersize=6,
        color="tab:blue",
    )
    ax.set_title("Ảnh hưởng của điều chuẩn lên số điều kiện (TN1)")
    ax.set_xlabel(r"Tham số điều chuẩn $\lambda$")
    ax.set_ylabel(r"Số điều kiện $\kappa_2(A)$")
    ax.grid(True, which="both", linestyle=":", linewidth=0.7, alpha=0.6)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_spectral_radius_tn1(df: pd.DataFrame, out_path: Path) -> None:
    """Hinh 2: Ban kinh pho cua cac ma tran lap theo lambda (TN1)."""
    tn1 = df.loc[df["experiment"] == "TN1"].copy()

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    methods = [
        ("Jacobi", "Jacobi", "tab:blue"),
        ("Gauss-Seidel", "Gauss-Seidel", "tab:orange"),
        ("SOR", "SOR", "tab:green"),
    ]
    for algo, label, color in methods:
        sub = tn1.loc[tn1["algorithm"] == algo].sort_values("lambda")
        ax.semilogx(
            sub["lambda"],
            sub["spectral_radius"],
            marker="o",
            linewidth=1.8,
            markersize=6,
            color=color,
            label=label,
        )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1.1,
        color="tab:blue",
        alpha=0.85,
        label=r"$\rho(M) = 1$",
    )
    ax.set_title(r"Bán kính phổ của ma trận lặp theo $\lambda$ (TN1)")
    ax.set_xlabel(r"Tham số điều chuẩn $\lambda$")
    ax.set_ylabel(r"Bán kính phổ $\rho(M)$")
    ax.grid(True, which="both", linestyle=":", linewidth=0.7, alpha=0.6)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_spectral_radius_tn2(df: pd.DataFrame, out_path: Path) -> None:
    """Hinh 3: Ban kinh pho cua cac ma tran lap theo muc tuong quan r (TN2)."""
    tn2 = df.loc[df["experiment"] == "TN2"].copy()

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    methods = [
        ("Jacobi", "Jacobi", "tab:blue"),
        ("Gauss-Seidel", "Gauss-Seidel", "tab:orange"),
        ("SOR", "SOR", "tab:green"),
    ]
    for algo, label, color in methods:
        sub = tn2.loc[tn2["algorithm"] == algo].sort_values("r")
        ax.plot(
            sub["r"],
            sub["spectral_radius"],
            marker="o",
            linewidth=1.8,
            markersize=6,
            color=color,
            label=label,
        )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1.1,
        color="tab:blue",
        alpha=0.85,
        label=r"$\rho(M) = 1$",
    )
    ax.set_title(r"Bán kính phổ của ma trận lặp theo mức tương quan $r$ (TN2)")
    ax.set_xlabel(r"Mức tương quan đặc trưng $r$")
    ax.set_ylabel(r"Bán kính phổ $\rho(M)$")
    ax.set_xticks([0.10, 0.60, 0.97])
    ax.set_xticklabels(["0.10", "0.60", "0.97"])
    ax.grid(True, which="both", linestyle=":", linewidth=0.7, alpha=0.6)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_sor_stability_tn3(df: pd.DataFrame, out_path: Path) -> None:
    """Hinh 4: Do on dinh cua SOR theo he so thu gian omega (TN3)."""
    tn3_sor = (
        df.loc[(df["experiment"] == "TN3") & (df["algorithm"] == "SOR")]
        .sort_values("omega")
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(
        tn3_sor["omega"],
        tn3_sor["spectral_radius"],
        marker="o",
        linewidth=1.8,
        markersize=6,
        color="tab:blue",
    )
    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1.1,
        color="tab:blue",
        alpha=0.85,
        label=r"$\rho(M) = 1$",
    )
    ax.axvline(
        2.0,
        linestyle=":",
        linewidth=1.2,
        color="tab:blue",
        alpha=0.85,
        label=r"$\omega = 2$",
    )
    ax.set_title("Độ ổn định của SOR theo hệ số thư giãn (TN3)")
    ax.set_xlabel(r"Hệ số thư giãn SOR $\omega$")
    ax.set_ylabel(r"Bán kính phổ $\rho(M_\omega)$")
    ax.grid(True, which="both", linestyle=":", linewidth=0.7, alpha=0.6)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_report_figures(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Ve va luu tron bo 4 bieu do bao cao vao figures_dir."""
    _configure_style()
    figures_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        figures_dir / "hinh1_tn1_condition_number.png",
        figures_dir / "hinh2_tn1_spectral_radius.png",
        figures_dir / "hinh3_tn2_spectral_radius.png",
        figures_dir / "hinh4_tn3_sor_stability.png",
    ]
    plot_fig1_condition_number(df, outputs[0])
    plot_fig2_spectral_radius_tn1(df, outputs[1])
    plot_fig3_spectral_radius_tn2(df, outputs[2])
    plot_fig4_sor_stability_tn3(df, outputs[3])
    return outputs
