from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import pandas as pd

from src.metrics import compute_condition_number, compute_solution_error, solve_reference
from src.ridge import build_ridge_system
from src.sor import sor


ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "result_tv3"
TN3_OMEGAS = (0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 1.95, 2.05)
STATUS_VI = {
    "converged": "Hội tụ",
    "diverged": "Phân kỳ",
    "not_converged": "Chưa hội tụ",
}


def _format_number(value, digits=4):
    if pd.isna(value):
        return "—"
    return f"{value:.{digits}g}"


def _format_scientific(value):
    if pd.isna(value):
        return "—"
    return f"{value:.2e}"


def _markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _result_rows(frame, parameter):
    rows = []
    for _, row in frame.iterrows():
        values = [
            _format_number(row[parameter], 3),
            _format_number(row["cond_A"], 5),
            _format_number(row["spectral_radius"], 6),
            str(int(row["iterations"])),
            STATUS_VI.get(row["status"], row["status"]),
            _format_scientific(row["residual"]),
            _format_scientific(row["solution_error"]),
            _format_number(row["runtime_ms"], 4),
        ]
        rows.append(values)
    return rows


def _plot_results(results):
    tn1 = results.loc[results["experiment"] == "TN1"].sort_values("lambda")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tn1["lambda"], tn1["spectral_radius"], marker="o")
    ax.axhline(1.0, color="tab:red", linestyle="--", label=r"$\rho(M)=1$")
    ax.set_xscale("log")
    ax.set_xlabel(r"Tham số điều chuẩn Ridge $\lambda$")
    ax.set_ylabel(r"Bán kính phổ SOR $\rho(M_\omega)$")
    ax.set_title(r"Ảnh hưởng của $\lambda$ đến bán kính phổ SOR (TN1)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "TN1_sor_spectral_radius.png", dpi=180)
    plt.close(fig)

    tn2 = results.loc[results["experiment"] == "TN2"].sort_values("r")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tn2["r"], tn2["spectral_radius"], marker="o")
    ax.axhline(1.0, color="tab:red", linestyle="--", label=r"$\rho(M)=1$")
    ax.set_xlabel(r"Hệ số tương quan mục tiêu $r$")
    ax.set_ylabel(r"Bán kính phổ SOR $\rho(M_\omega)$")
    ax.set_title(r"Ảnh hưởng của tương quan đến bán kính phổ SOR (TN2)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "TN2_sor_spectral_radius.png", dpi=180)
    plt.close(fig)

    tn3 = results.loc[results["experiment"] == "TN3"].sort_values("omega")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tn3["omega"], tn3["spectral_radius"], marker="o")
    ax.axhline(1.0, color="tab:red", linestyle="--", label=r"$\rho(M)=1$")
    ax.axvline(2.0, color="tab:gray", linestyle=":", label=r"$\omega=2$")
    ax.set_xlabel(r"Hệ số thư giãn SOR $\omega$")
    ax.set_ylabel(r"Bán kính phổ SOR $\rho(M_\omega)$")
    ax.set_title(r"Độ ổn định của SOR theo hệ số thư giãn (TN3)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "TN3_sor_spectral_radius.png", dpi=180)
    plt.close(fig)


def _write_report(results, tv2):
    result_tables = []
    for experiment in ("TN1", "TN2", "TN3"):
        frame = results.loc[results["experiment"] == experiment].copy()
        if experiment == "TN1":
            title = "TN1 — Ảnh hưởng của tham số điều chuẩn (r = 0.97, seed 4201)"
            headers = ["λ", "κ₂(A)", "ρ(M)", "Lặp", "Trạng thái", "ηᵣ", "eᵥ", "ms"]
            rows = _result_rows(frame, "lambda")
        elif experiment == "TN2":
            title = "TN2 — Ảnh hưởng của tương quan (λ = 1)"
            headers = ["r", "κ₂(A)", "ρ(M)", "Lặp", "Trạng thái", "ηᵣ", "eᵥ", "ms"]
            rows = _result_rows(frame, "r")
        else:
            title = "TN3 — SOR theo hệ số thư giãn (r = 0.97, λ = 1, seed 6201)"
            baseline = tv2.loc[
                (tv2["experiment"] == "TN3")
                & tv2["algorithm"].isin(["Jacobi", "Gauss-Seidel"])
            ].copy()
            baseline["omega"] = float("nan")
            comparison = pd.concat([baseline, frame], ignore_index=True)
            comparison["algorithm_order"] = comparison["algorithm"].map(
                {"Jacobi": 0, "Gauss-Seidel": 1, "SOR": 2}
            )
            comparison = comparison.sort_values(
                ["algorithm_order", "omega"], na_position="first", kind="stable"
            )
            headers = ["Phương pháp (ω)", "κ₂(A)", "ρ(M)", "Lặp", "Trạng thái", "ηᵣ", "eᵥ", "ms"]
            rows = []
            for row in comparison.itertuples(index=False):
                method = row.algorithm
                if method == "SOR":
                    method += f" ({row.omega:g})"
                rows.append([
                    method,
                    _format_number(row.cond_A, 5),
                    _format_number(row.spectral_radius, 6),
                    str(int(row.iterations)),
                    STATUS_VI.get(row.status, row.status),
                    _format_scientific(row.residual),
                    _format_scientific(row.solution_error),
                    _format_number(row.runtime_ms, 4),
                ])
        result_tables.append(f"## {title}\n\n{_markdown_table(headers, rows)}")

    omega_rows = results.loc[results["experiment"] == "TN3"]
    best_iterations = omega_rows.loc[omega_rows["status"] == "converged"].sort_values("iterations").iloc[0]
    best_rho = omega_rows.loc[omega_rows["status"] == "converged"].sort_values("spectral_radius").iloc[0]
    tn1 = results.loc[results["experiment"] == "TN1"].sort_values("lambda")
    tn2 = results.loc[results["experiment"] == "TN2"].sort_values("r")

    report = f"""# Kết quả và bàn giao TV3 — Phương pháp SOR

## Phạm vi

TV3 phụ trách cài đặt SOR, chạy TN1–TN3 và kiểm chứng kết quả. Cài đặt dùng cập nhật tuần tự theo công thức SOR; tiêu chuẩn dừng là phần dư tương đối ηᵣ ≤ 10⁻¹⁰, tối đa 20.000 vòng lặp. Nghiệm tham chiếu được tính bằng `scipy.linalg.solve(A, b, assume_a="pos")`. Ma trận lặp dùng để tính ρ(Mω) được tính trực tiếp từ phép tách A = D + L + U.

Dữ liệu đầu vào là các CSV tổng hợp đã có trong `data/raw/`; do đó kết quả tái lập dùng đúng tập dữ liệu và seed của đề tài. Các thời gian chạy là một lượt đo và chỉ mang tính tham khảo.

## Bảng kết quả

{result_tables[0]}

{result_tables[1]}

{result_tables[2]}

## Biểu đồ

- ![TN1 — bán kính phổ SOR theo lambda](TN1_sor_spectral_radius.png)
- ![TN2 — bán kính phổ SOR theo tương quan](TN2_sor_spectral_radius.png)
- ![TN3 — bán kính phổ SOR theo omega](TN3_sor_spectral_radius.png)

## Nhận xét có thể đưa vào báo cáo

- **TN1:** Khi λ tăng từ {_format_number(tn1.iloc[0]["lambda"], 3)} đến {_format_number(tn1.iloc[-1]["lambda"], 3)}, κ₂(A) giảm từ {_format_number(tn1.iloc[0].cond_A, 5)} xuống {_format_number(tn1.iloc[-1].cond_A, 5)}; số vòng SOR giảm từ {int(tn1.iloc[0].iterations)} xuống {int(tn1.iloc[-1].iterations)}.
- **TN2:** Khi r tăng từ {_format_number(tn2.iloc[0].r, 3)} đến {_format_number(tn2.iloc[-1].r, 3)}, κ₂(A) tăng từ {_format_number(tn2.iloc[0].cond_A, 5)} lên {_format_number(tn2.iloc[-1].cond_A, 5)}; SOR vẫn hội tụ ở cả ba trường hợp với ω = 1.2.
- **TN3:** Trong lưới thử, ω = {best_iterations.omega:g} có số vòng lặp ít nhất ({int(best_iterations.iterations)} vòng) trong các cấu hình SOR hội tụ. Giá trị ρ(M) nhỏ nhất trong lưới là {_format_number(best_rho.spectral_radius, 6)} tại ω = {best_rho.omega:g}; hai tiêu chí này không nhất thiết chọn cùng một ω.
- Với ω = 2.05, ρ(M) = {_format_number(omega_rows.loc[omega_rows["omega"] == 2.05, "spectral_radius"].iloc[0], 6)} > 1, phù hợp với trạng thái mất ổn định trong phép chạy. Không suy rộng kết luận này thành tối ưu liên tục của ω vì chỉ khảo sát lưới hữu hạn.

## Tệp bàn giao

- `tv3_sor_results.csv`: toàn bộ kết quả SOR của TN1–TN3.
- `TN1_sor_results.csv`, `TN2_sor_results.csv`, `TN3_sor_results.csv`: dữ liệu theo từng thí nghiệm.
- Ba ảnh PNG ở trên: hình SOR có thể chèn vào báo cáo.
- Mã triển khai ở `src/sor.py`; script tái tạo kết quả là `run_tv3.py` ở thư mục gốc.

Chạy lại từ thư mục gốc dự án bằng `python run_tv3.py`. Lệnh sẽ tái tạo CSV, hình và báo cáo này trong `result_tv3/`.
"""
    (RESULT_DIR / "README.md").write_text(report, encoding="utf-8")


def run_experiments():
    results_dir = ROOT / "results"
    tv2 = pd.read_csv(results_dir / "tv2_full_metrics.csv").rename(
        columns={"runtime": "runtime_ms"}
    )
    configs = tv2[["experiment", "dataset", "r", "lambda"]].drop_duplicates()
    rows = []
    for experiment, dataset, r, lam in configs.itertuples(index=False, name=None):
        data = pd.read_csv(ROOT / "data" / "raw" / f"{dataset}.csv")
        A, b = build_ridge_system(data[["x1", "x2", "x3"]], data["y"], lam)
        reference = solve_reference(A, b)
        condition = compute_condition_number(A)
        omegas = TN3_OMEGAS if experiment == "TN3" else (1.2,)
        for omega in omegas:
            start = perf_counter()
            w, iterations, residual, rho, status, _ = sor(A, b, omega=omega)
            runtime_ms = (perf_counter() - start) * 1000
            rows.append({
                "experiment": experiment, "dataset": dataset, "r": r, "lambda": lam,
                "algorithm": "SOR", "omega": omega, "cond_A": condition,
                "spectral_radius": rho, "iterations": iterations, "residual": residual,
                "solution_error": compute_solution_error(w, reference),
                "status": status, "runtime_ms": runtime_ms,
            })

    tv3 = pd.DataFrame(rows)
    combined = pd.concat([tv2, tv3], ignore_index=True)[tv3.columns]
    combined = combined.sort_values(["experiment", "r", "lambda"], kind="stable")
    tv3.to_csv(results_dir / "tv3_sor_results.csv", index=False)
    combined.to_csv(results_dir / "tv4_combined_results.csv", index=False)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    tv3.to_csv(RESULT_DIR / "tv3_sor_results.csv", index=False)
    for experiment in ("TN1", "TN2", "TN3"):
        tv3.loc[tv3["experiment"] == experiment].to_csv(
            RESULT_DIR / f"{experiment}_sor_results.csv", index=False
        )
    _plot_results(tv3)
    _write_report(tv3, tv2)
    return tv3


if __name__ == "__main__":
    run_experiments()
