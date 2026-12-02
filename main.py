"""
Chuong trinh chinh (main.py) — Pipeline day du TV2 & TV3:
1. Sinh va luu 5 bo du lieu thuc nghiem chuan vao data/raw/.
2. Xay dung 9 he phuong trinh Ridge Aw = b (TN1, TN2, TN3).
3. Chay thuat toan Jacobi, Gauss-Seidel (TV2) va SOR (TV3) voi nguong tol=1e-10, max_iter=20000.
4. Xuat cac bang ket qua chuan hoa vao results/tables/:
   - tv2_results.csv
   - tv3_sor_results.csv
   - tv4_combined_results.csv
5. Ve 4 bieu do bao cao chuan vao results/figures/.
"""

import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.gauss_seidel import gauss_seidel
from src.generate_data import generate_data, save_dataset_to_csv
from src.jacobi import jacobi
from src.metrics import (
    compute_condition_number,
    compute_solution_error,
    solve_reference,
)
from src.plotting import generate_report_figures
from src.ridge import build_ridge_system
from src.sor import sor

ROOT = Path(__file__).resolve().parent
DATA_RAW_DIR = ROOT / "data" / "raw"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

TN3_OMEGAS = (0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 1.95, 2.05)
OUTPUT_COLUMNS = [
    "experiment",
    "dataset",
    "r",
    "lambda",
    "algorithm",
    "omega",
    "cond_A",
    "spectral_radius",
    "iterations",
    "residual",
    "solution_error",
    "status",
    "runtime_ms",
]
ALGO_ORDER = {"Jacobi": 0, "Gauss-Seidel": 1, "SOR": 2}
STATUS_VI = {
    "converged": "Hoi tu",
    "diverged": "Phan ky",
    "not_converged": "Chua hoi tu",
}


def _build_experiment_systems(data_dir: Path) -> List[Dict[str, Any]]:
    data_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "TN1_r0.97_seed4201": (0.97, 4201),
        "TN2_r0.10_seed5201": (0.10, 5201),
        "TN2_r0.60_seed5202": (0.60, 5202),
        "TN2_r0.97_seed5203": (0.97, 5203),
        "TN3_r0.97_seed6201": (0.97, 6201),
    }
    loaded: Dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, (r_val, seed) in datasets.items():
        X, y = generate_data(n=80, p=3, r=r_val, seed=seed)
        save_dataset_to_csv(X, y, data_dir / f"{name}.csv")
        loaded[name] = (X, y)

    systems: List[Dict[str, Any]] = []
    # TN1: thay doi lambda tren bo du lieu tuong quan cao
    for lam in (0.01, 0.1, 1.0, 10.0, 100.0):
        X, y = loaded["TN1_r0.97_seed4201"]
        systems.append({
            "exp": "TN1",
            "dataset": "TN1_r0.97_seed4201",
            "r": 0.97,
            "lam": lam,
            "X": X,
            "y": y,
            "omegas": (1.2,),
        })

    # TN2: thay doi muc tuong quan r, giu lambda = 1.0
    for name, r_val in (
        ("TN2_r0.10_seed5201", 0.10),
        ("TN2_r0.60_seed5202", 0.60),
        ("TN2_r0.97_seed5203", 0.97),
    ):
        X, y = loaded[name]
        systems.append({
            "exp": "TN2",
            "dataset": name,
            "r": r_val,
            "lam": 1.0,
            "X": X,
            "y": y,
            "omegas": (1.2,),
        })

    # TN3: khao sat luoi omega cho SOR tren cung mot he
    X, y = loaded["TN3_r0.97_seed6201"]
    systems.append({
        "exp": "TN3",
        "dataset": "TN3_r0.97_seed6201",
        "r": 0.97,
        "lam": 1.0,
        "X": X,
        "y": y,
        "omegas": TN3_OMEGAS,
    })
    return systems


def _record_row(
    exp: str,
    dataset: str,
    r_val: float,
    lam: float,
    algorithm: str,
    omega: float | None,
    cond_A: float,
    rho: float,
    iterations: int,
    residual: float,
    sol_error: float,
    status: str,
    runtime_ms: float,
) -> Dict[str, Any]:
    return {
        "experiment": exp,
        "dataset": dataset,
        "r": r_val,
        "lambda": lam,
        "algorithm": algorithm,
        "omega": omega,
        "cond_A": cond_A,
        "spectral_radius": rho,
        "iterations": iterations,
        "residual": residual,
        "solution_error": sol_error,
        "status": status,
        "runtime_ms": round(runtime_ms, 3),
    }


def run_pipeline(
    data_dir: Path = DATA_RAW_DIR,
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> pd.DataFrame:
    """Chay tron bo thuc nghiem TV2 & TV3, xuat CSV va ve 4 bieu do bao cao."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    systems = _build_experiment_systems(data_dir)
    records: List[Dict[str, Any]] = []

    print("=" * 116)
    print(
        f"{'Exp':<4} | {'r':<4} | {'lambda':<6} | {'Method':<18} | "
        f"{'kappa2(A)':<9} | {'rho(M)':<8} | {'Iter':<5} | {'Status':<11} | "
        f"{'Residual':<10} | {'Sol Error':<10} | {'Time (ms)':<9}"
    )
    print("=" * 116)

    for item in systems:
        exp = item["exp"]
        ds_name = item["dataset"]
        r_val = item["r"]
        lam = item["lam"]
        A, b = build_ridge_system(item["X"], item["y"], lam=lam)
        cond_A = compute_condition_number(A)
        w_ref = solve_reference(A, b)

        # TV2: Jacobi
        t0 = time.perf_counter()
        w_j, it_j, res_j, rho_j, st_j, _ = jacobi(A, b, tol=1e-10, max_iter=20000)
        t_j = (time.perf_counter() - t0) * 1000.0
        err_j = compute_solution_error(w_j, w_ref)
        records.append(_record_row(exp, ds_name, r_val, lam, "Jacobi", None, cond_A, rho_j, it_j, res_j, err_j, st_j, t_j))
        print(
            f"{exp:<4} | {r_val:<4.2f} | {lam:<6.2f} | {'Jacobi':<18} | "
            f"{cond_A:<9.3f} | {rho_j:<8.4f} | {it_j:<5d} | {STATUS_VI[st_j]:<11} | "
            f"{res_j:<10.2e} | {err_j:<10.2e} | {t_j:<9.3f}"
        )

        # TV2: Gauss-Seidel
        t0 = time.perf_counter()
        w_g, it_g, res_g, rho_g, st_g, _ = gauss_seidel(A, b, tol=1e-10, max_iter=20000)
        t_g = (time.perf_counter() - t0) * 1000.0
        err_g = compute_solution_error(w_g, w_ref)
        records.append(_record_row(exp, ds_name, r_val, lam, "Gauss-Seidel", None, cond_A, rho_g, it_g, res_g, err_g, st_g, t_g))
        print(
            f"{exp:<4} | {r_val:<4.2f} | {lam:<6.2f} | {'Gauss-Seidel':<18} | "
            f"{cond_A:<9.3f} | {rho_g:<8.4f} | {it_g:<5d} | {STATUS_VI[st_g]:<11} | "
            f"{res_g:<10.2e} | {err_g:<10.2e} | {t_g:<9.3f}"
        )

        # TV3: SOR
        for omega in item["omegas"]:
            t0 = time.perf_counter()
            w_s, it_s, res_s, rho_s, st_s, _ = sor(A, b, omega=omega, tol=1e-10, max_iter=20000)
            t_s = (time.perf_counter() - t0) * 1000.0
            err_s = compute_solution_error(w_s, w_ref)
            records.append(_record_row(exp, ds_name, r_val, lam, "SOR", omega, cond_A, rho_s, it_s, res_s, err_s, st_s, t_s))
            label = f"SOR (w={omega:g})"
            print(
                f"{exp:<4} | {r_val:<4.2f} | {lam:<6.2f} | {label:<18} | "
                f"{cond_A:<9.3f} | {rho_s:<8.4f} | {it_s:<5d} | {STATUS_VI[st_s]:<11} | "
                f"{res_s:<10.2e} | {err_s:<10.2e} | {t_s:<9.3f}"
            )

    print("=" * 116)

    df_all = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
    df_all["_algo_order"] = df_all["algorithm"].map(ALGO_ORDER)
    df_all = (
        df_all.sort_values(
            ["experiment", "r", "lambda", "_algo_order", "omega"],
            na_position="first",
            kind="stable",
        )
        .drop(columns=["_algo_order"])
        .reset_index(drop=True)
    )

    df_tv2 = df_all.loc[df_all["algorithm"].isin(["Jacobi", "Gauss-Seidel"])].reset_index(drop=True)
    df_tv3 = df_all.loc[df_all["algorithm"] == "SOR"].reset_index(drop=True)

    df_tv2.to_csv(tables_dir / "tv2_results.csv", index=False)
    df_tv3.to_csv(tables_dir / "tv3_sor_results.csv", index=False)
    df_all.to_csv(tables_dir / "tv4_combined_results.csv", index=False)

    figures = generate_report_figures(df_all, figures_dir)

    print(f"\nDa xuat bang ket qua vao: {tables_dir}")
    print(f"Da xuat {len(figures)} bieu do bao cao vao: {figures_dir}")
    return df_all


if __name__ == "__main__":
    run_pipeline()
