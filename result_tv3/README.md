# Kết quả và bàn giao TV3 — Phương pháp SOR

## Phạm vi

TV3 phụ trách cài đặt SOR, chạy TN1–TN3 và kiểm chứng kết quả. Cài đặt dùng cập nhật tuần tự theo công thức SOR; tiêu chuẩn dừng là phần dư tương đối ηᵣ ≤ 10⁻¹⁰, tối đa 20.000 vòng lặp. Nghiệm tham chiếu được tính bằng `scipy.linalg.solve(A, b, assume_a="pos")`. Ma trận lặp dùng để tính ρ(Mω) được tính trực tiếp từ phép tách A = D + L + U.

Dữ liệu đầu vào là các CSV tổng hợp đã có trong `data/raw/`; do đó kết quả tái lập dùng đúng tập dữ liệu và seed của đề tài. Các thời gian chạy là một lượt đo và chỉ mang tính tham khảo.

## Bảng kết quả

## TN1 — Ảnh hưởng của tham số điều chuẩn (r = 0.97, seed 4201)

| λ | κ₂(A) | ρ(M) | Lặp | Trạng thái | ηᵣ | eᵥ | ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 93.996 | 0.935287 | 301 | Hội tụ | 9.86e-11 | 7.39e-09 | 14 |
| 0.1 | 90.75 | 0.933495 | 293 | Hội tụ | 9.93e-11 | 7.25e-09 | 12.49 |
| 1 | 67.528 | 0.91589 | 232 | Hội tụ | 9.73e-11 | 5.83e-09 | 9.967 |
| 10 | 19.545 | 0.767118 | 79 | Hội tụ | 9.13e-11 | 2.73e-09 | 3.664 |
| 100 | 3.2581 | 0.326767 | 21 | Hội tụ | 3.86e-11 | 1.49e-10 | 1.093 |

## TN2 — Ảnh hưởng của tương quan (λ = 1)

| r | κ₂(A) | ρ(M) | Lặp | Trạng thái | ηᵣ | eᵥ | ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 2.0461 | 0.200121 | 15 | Hội tụ | 3.74e-11 | 9.33e-11 | 1.131 |
| 0.6 | 5.1415 | 0.393925 | 25 | Hội tụ | 3.72e-11 | 2.28e-10 | 1.358 |
| 0.97 | 69.335 | 0.924511 | 257 | Hội tụ | 9.53e-11 | 5.45e-09 | 11.88 |

## TN3 — SOR theo hệ số thư giãn (r = 0.97, λ = 1, seed 6201)

| Phương pháp (ω) | κ₂(A) | ρ(M) | Lặp | Trạng thái | ηᵣ | eᵥ | ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Jacobi | 83.321 | 1.92368 | 42 | Phân kỳ | 8.58e+11 | 1.48e+12 | 0.441 |
| Gauss-Seidel | 83.321 | 0.943304 | 337 | Hội tụ | 9.54e-11 | 7.29e-09 | 3.85 |
| SOR (0.8) | 83.321 | 0.956091 | 431 | Hội tụ | 9.58e-11 | 8.61e-09 | 23.99 |
| SOR (1) | 83.321 | 0.943304 | 337 | Hội tụ | 9.54e-11 | 7.29e-09 | 16.1 |
| SOR (1.1) | 83.321 | 0.938433 | 315 | Hội tụ | 9.67e-11 | 6.17e-09 | 12.89 |
| SOR (1.2) | 83.321 | 0.93561 | 303 | Hội tụ | 9.81e-11 | 5.75e-09 | 13.95 |
| SOR (1.3) | 83.321 | 0.935612 | 299 | Hội tụ | 9.09e-11 | 8.79e-09 | 13.64 |
| SOR (1.4) | 83.321 | 0.938914 | 321 | Hội tụ | 8.84e-11 | 6.74e-09 | 14.87 |
| SOR (1.6) | 83.321 | 0.954653 | 426 | Hội tụ | 9.71e-11 | 1.26e-08 | 19.28 |
| SOR (1.8) | 83.321 | 0.977269 | 877 | Hội tụ | 9.26e-11 | 8.73e-09 | 37.97 |
| SOR (1.95) | 83.321 | 0.994567 | 3636 | Hội tụ | 9.57e-11 | 1.24e-08 | 163.7 |
| SOR (2.05) | 83.321 | 1.14569 | 192 | Phân kỳ | 1.98e+11 | 1.02e+12 | 8.636 |

## Biểu đồ

- ![TN1 — bán kính phổ SOR theo lambda](TN1_sor_spectral_radius.png)
- ![TN2 — bán kính phổ SOR theo tương quan](TN2_sor_spectral_radius.png)
- ![TN3 — bán kính phổ SOR theo omega](TN3_sor_spectral_radius.png)

## Nhận xét có thể đưa vào báo cáo

- **TN1:** Khi λ tăng từ 0.01 đến 100, κ₂(A) giảm từ 93.996 xuống 3.2581; số vòng SOR giảm từ 301 xuống 21.
- **TN2:** Khi r tăng từ 0.1 đến 0.97, κ₂(A) tăng từ 2.0461 lên 69.335; SOR vẫn hội tụ ở cả ba trường hợp với ω = 1.2.
- **TN3:** Trong lưới thử, ω = 1.3 có số vòng lặp ít nhất (299 vòng) trong các cấu hình SOR hội tụ. Giá trị ρ(M) nhỏ nhất trong lưới là 0.93561 tại ω = 1.2; hai tiêu chí này không nhất thiết chọn cùng một ω.
- Với ω = 2.05, ρ(M) = 1.14569 > 1, phù hợp với trạng thái mất ổn định trong phép chạy. Không suy rộng kết luận này thành tối ưu liên tục của ω vì chỉ khảo sát lưới hữu hạn.

## Tệp bàn giao

- `tv3_sor_results.csv`: toàn bộ kết quả SOR của TN1–TN3.
- `TN1_sor_results.csv`, `TN2_sor_results.csv`, `TN3_sor_results.csv`: dữ liệu theo từng thí nghiệm.
- Ba ảnh PNG ở trên: hình SOR có thể chèn vào báo cáo.
- Mã triển khai ở `src/sor.py`; script tái tạo kết quả là `run_tv3.py` ở thư mục gốc.

Chạy lại từ thư mục gốc dự án bằng `python run_tv3.py`. Lệnh sẽ tái tạo CSV, hình và báo cáo này trong `result_tv3/`.
