"""Cac module loi cho BTL Phuong phap tinh: hoi quy Ridge va phuong phap lap."""

from src.generate_data import generate_data, save_dataset_to_csv
from src.ridge import build_ridge_system, is_positive_definite, is_symmetric
from src.jacobi import jacobi
from src.gauss_seidel import gauss_seidel
from src.sor import sor
from src.metrics import (
    compute_condition_number,
    compute_relative_residual,
    compute_solution_error,
    compute_spectral_radius,
    solve_reference,
)

__all__ = [
    "generate_data",
    "save_dataset_to_csv",
    "build_ridge_system",
    "is_positive_definite",
    "is_symmetric",
    "jacobi",
    "gauss_seidel",
    "sor",
    "compute_condition_number",
    "compute_relative_residual",
    "compute_solution_error",
    "compute_spectral_radius",
    "solve_reference",
]
