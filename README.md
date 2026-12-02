# BÀI TẬP LỚN PHƯƠNG PHÁP TÍNH — PHẦN TV2 & TV3
## HỒI QUY RIDGE VÀ CÁC PHƯƠNG PHÁP LẶP JACOBI, GAUSS–SEIDEL, SOR

Dự án này là mã nguồn và kết quả thực nghiệm đầy đủ của **Thành viên 2 (TV2)** và **Thành viên 3 (TV3)** trong đề tài:
> *"Khảo sát ảnh hưởng của tham số điều chuẩn và tính tương quan của dữ liệu đến hiệu quả giải hệ phương trình tuyến tính trong hồi quy Ridge"*

---

## 1. Mục tiêu và Phạm vi

### 1.1. Phần TV2 — Sinh dữ liệu, hệ Ridge, Jacobi & Gauss–Seidel
1. **Sinh dữ liệu thực nghiệm:** Tạo 5 bộ dữ liệu tổng hợp ($n = 80$, $p = 3$) với mức độ tương quan đặc trưng được kiểm soát chặt chẽ ($r \in \{0.10, 0.60, 0.97\}$) cùng các seed xác định nhằm đảm bảo tính tái lập 100%.
2. **Xây dựng hệ phương trình Ridge:** Thiết lập ma trận hệ số $A = X^T X + \lambda I$ và vế phải $b = X^T y$, kiểm tra tính đối xứng và xác định dương (SPD).
3. **Cài đặt thuật toán lặp từ đầu (from scratch bằng NumPy):**
   - Thuật toán **Jacobi** (cập nhật đồng thời các thành phần).
   - Thuật toán **Gauss–Seidel** (cập nhật tuần tự, dùng ngay giá trị mới).
4. **Kiểm thử toàn diện (Unit Tests):** 14 unit tests kiểm thử trên ma trận đường chéo, chéo trội, ma trận SPD phân kỳ ở Jacobi nhưng hội tụ ở Gauss–Seidel, ma trận suy biến/đường chéo bằng 0, và đối chiếu với nghiệm trực tiếp từ `scipy.linalg.solve`.
5. **Thực nghiệm đối chứng (Baseline):** Chạy 9 hệ phương trình cho Jacobi và Gauss–Seidel (18 lượt chạy) và xuất kết quả chuẩn hóa vào `results/tables/tv2_results.csv`.

### 1.2. Phần TV3 — Phương pháp SOR, khảo sát hệ số thư giãn $\omega$ & tổng hợp kết quả
1. **Cài đặt thuật toán SOR (Successive Over-Relaxation):** Tự cài đặt bằng NumPy thuần trong `src/sor.py`, cập nhật tuần tự với hệ số thư giãn $\omega$, tính trực tiếp bán kính phổ $\rho(M_\omega)$ từ phép tách $A = D + L + U$, kèm cơ chế phát hiện phân kỳ (`div_tol = 1e12`).
2. **Kiểm thử SOR:** Kiểm chứng tính tương đương giữa SOR tại $\omega = 1.0$ với Gauss–Seidel và xác nhận mất ổn định khi $\omega = 2.05 > 2$ trên hệ TN3 (`tests/test_sor.py`).
3. **Thực nghiệm SOR trên cả 3 thí nghiệm (TN1–TN3):**
   - **TN1** ($\omega = 1.2$, thay đổi $\lambda \in \{0.01, 0.1, 1, 10, 100\}$): 5 lượt chạy.
   - **TN2** ($\omega = 1.2$, thay đổi $r \in \{0.10, 0.60, 0.97\}$ tại $\lambda = 1$): 3 lượt chạy.
   - **TN3** (quét lưới 10 giá trị $\omega \in \{0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 1.95, 2.05\}$ tại $r = 0.97, \lambda = 1$): 10 lượt chạy.
4. **Tổng hợp dữ liệu & xuất biểu đồ báo cáo:** Gộp toàn bộ 36 lượt chạy theo schema thống nhất vào `results/tables/tv4_combined_results.csv` và vẽ 4 biểu đồ chuẩn của báo cáo vào `results/figures/`.

---

## 2. Cấu trúc thư mục

```text
BTL PPT/
│
├── data/
│   └── raw/                              # 5 bộ dữ liệu chuẩn sinh theo seed cố định
│       ├── TN1_r0.97_seed4201.csv        # TN1 — tương quan cao (dùng chung cho mọi lambda)
│       ├── TN2_r0.10_seed5201.csv        # TN2 — tương quan thấp (r = 0.10)
│       ├── TN2_r0.60_seed5202.csv        # TN2 — tương quan vừa (r = 0.60)
│       ├── TN2_r0.97_seed5203.csv        # TN2 — tương quan cao (r = 0.97)
│       └── TN3_r0.97_seed6201.csv        # TN3 — khảo sát hệ số thư giãn omega
│
├── src/                                  # Mã nguồn module lõi
│   ├── __init__.py                       # Khai báo package src
│   ├── generate_data.py                  # Sinh dữ liệu tổng hợp & lưu CSV (TV2)
│   ├── ridge.py                          # Xây dựng hệ Ridge & kiểm tra SPD (TV2)
│   ├── jacobi.py                         # Thuật toán lặp Jacobi bằng NumPy (TV2)
│   ├── gauss_seidel.py                   # Thuật toán lặp Gauss-Seidel bằng NumPy (TV2)
│   ├── sor.py                            # Thuật toán lặp SOR bằng NumPy (TV3)
│   ├── metrics.py                        # Phần dư, bán kính phổ, số điều kiện, sai số & nghiệm tham chiếu
│   └── plotting.py                       # Vẽ 4 biểu đồ chuẩn của báo cáo (300 DPI)
│
├── tests/                                # Bộ kiểm thử tự động (16 Unit Tests)
│   ├── test_algorithms.py                # 14 unit tests cho hệ Ridge, Jacobi & Gauss-Seidel (TV2)
│   └── test_sor.py                       # 2 unit tests cho SOR: omega=1 vs GS và omega=2.05 phân kỳ (TV3)
│
├── results/
│   ├── tables/                           # Các bảng kết quả CSV đồng nhất schema
│   │   ├── tv2_results.csv               # 18 lượt chạy Jacobi & Gauss-Seidel (TV2)
│   │   ├── tv3_sor_results.csv           # 18 lượt chạy SOR trên TN1-TN3 (TV3)
│   │   └── tv4_combined_results.csv      # Bảng gộp đầy đủ 36 lượt chạy bàn giao TV4
│   └── figures/                          # 4 biểu đồ chuẩn chèn báo cáo
│       ├── hinh1_tn1_condition_number.png    # Hình 1: Số điều kiện kappa_2(A) theo lambda (TN1)
│       ├── hinh2_tn1_spectral_radius.png     # Hình 2: Bán kính phổ Jacobi, GS, SOR theo lambda (TN1)
│       ├── hinh3_tn2_spectral_radius.png     # Hình 3: Bán kính phổ Jacobi, GS, SOR theo mức tương quan r (TN2)
│       └── hinh4_tn3_sor_stability.png       # Hình 4: Bán kính phổ SOR theo omega (TN3)
│
├── main.py                               # Pipeline thống nhất: sinh dữ liệu -> TV2 -> TV3 -> xuất bảng & biểu đồ
├── requirements.txt                      # Danh sách thư viện phụ thuộc (numpy, scipy, pandas, matplotlib)
└── README.md                             # Tài liệu tổng quan hướng dẫn và kết quả TV2 & TV3
```

---

## 3. Cơ sở lý thuyết toán học

### 3.1. Hệ phương trình Ridge Regression
Bài toán tối ưu hồi quy Ridge:
$$\min_{w \in \mathbb{R}^p} \|Xw - y\|_2^2 + \lambda \|w\|_2^2 \quad (\lambda > 0)$$

Lấy đạo hàm theo $w$ và cho bằng không:
$$2X^T(Xw - y) + 2\lambda w = 0 \iff (X^T X + \lambda I) w = X^T y$$

Đặt $A = X^T X + \lambda I$ và $b = X^T y$, ta thu được hệ tuyến tính $Aw = b$. Với mọi $\lambda > 0$ và mọi $v \neq 0$:
$$v^T A v = \|Xv\|_2^2 + \lambda \|v\|_2^2 > 0$$
Do đó $A$ luôn là ma trận **đối xứng xác định dương (SPD)**, kể cả khi các cột của $X$ có đa cộng tuyến mạnh.

### 3.2. Thuật toán Jacobi (TV2)
Phân rã $A = D + L + U$, trong đó $D = \text{diag}(A)$, $L$ là phần tam giác dưới nghiêm ngặt và $U$ là phần tam giác trên nghiêm ngặt:
$$w^{(k+1)} = D^{-1}\left(b - (L + U) w^{(k)}\right)$$
Thành phần tọa độ:
$$w_i^{(k+1)} = \frac{1}{a_{ii}}\left(b_i - \sum_{j \neq i} a_{ij} w_j^{(k)}\right)$$
Ma trận lặp: $M_J = -D^{-1}(L + U)$. Điều kiện hội tụ: $\rho(M_J) < 1$.

### 3.3. Thuật toán Gauss–Seidel (TV2)
Sử dụng ngay các thành phần mới nhất vừa cập nhật:
$$w_i^{(k+1)} = \frac{1}{a_{ii}}\left(b_i - \sum_{j < i} a_{ij} w_j^{(k+1)} - \sum_{j > i} a_{ij} w_j^{(k)}\right)$$
Dạng ma trận:
$$w^{(k+1)} = (D + L)^{-1}\left(b - U w^{(k)}\right)$$
Ma trận lặp: $M_{GS} = -(D + L)^{-1} U$.

### 3.4. Thuật toán SOR — Successive Over-Relaxation (TV3)
Kết hợp giữa giá trị cập nhật kiểu Gauss–Seidel và giá trị cũ ở bước $k$ thông qua hệ số thư giãn $\omega$:
$$w_i^{(k+1)} = (1 - \omega) w_i^{(k)} + \frac{\omega}{a_{ii}}\left(b_i - \sum_{j < i} a_{ij} w_j^{(k+1)} - \sum_{j > i} a_{ij} w_j^{(k)}\right)$$
Dạng ma trận:
$$w^{(k+1)} = (D + \omega L)^{-1}\left[\omega b - \left(\omega U + (\omega - 1)D\right)w^{(k)}\right]$$
Ma trận lặp:
$$M_\omega = (D + \omega L)^{-1}\left[(1 - \omega)D - \omega U\right]$$
- Khi $\omega = 1$, SOR trùng khớp hoàn toàn với **Gauss–Seidel**.
- Khi $0 < \omega < 1$: dưới thư giãn (*under-relaxation*); khi $1 < \omega < 2$: quá thư giãn (*over-relaxation*).

> **Định lý hội tụ cho ma trận SPD:**
> - Với ma trận $A$ đối xứng xác định dương (SPD), **Gauss–Seidel luôn hội tụ** ($\rho(M_{GS}) < 1$).
> - **SOR hội tụ khi và chỉ khi $0 < \omega < 2$** (Định lý Ostrowski). Khi $\omega \ge 2$, $\rho(M_\omega) \ge 1$ và thuật toán mất ổn định/phân kỳ.
> - Tính chất SPD **không** đảm bảo Jacobi hội tụ; khi đặc trưng tương quan cao, $\rho(M_J)$ có thể vượt 1 dẫn đến Jacobi phân kỳ.

### 3.5. Tiêu chí dừng và các chỉ số đánh giá
- **Phần dư tương đối (Relative residual):**
  $$\eta_r = \frac{\|Aw - b\|_2}{\max(\|b\|_2, 10^{-12})}$$
  Tiêu chuẩn dừng: $\eta_r \le 10^{-10}$, giới hạn tối đa $20\,000$ vòng lặp, phát hiện phân kỳ khi $\|w\|_2 \ge 10^{12}$ hoặc $\eta_r \ge 10^{12}$ hoặc xuất hiện `NaN`/`Inf`.
- **Sai số nghiệm (Solution error):**
  $$e_w = \|w_{\text{lặp}} - w_{\text{ref}}\|_2$$
  với nghiệm tham chiếu $w_{\text{ref}} = \text{scipy.linalg.solve}(A, b, \text{assume\_a="pos"})$.
- **Số điều kiện theo chuẩn 2:** $\kappa_2(A) = \sigma_{\max}(A) / \sigma_{\min}(A)$.
- **Bán kính phổ ma trận lặp:** $\rho(M) = \max_i |\mu_i(M)|$.

---

## 4. Hướng dẫn cài đặt và chạy trên Windows

### Bước 1: Cài đặt thư viện
Mở terminal tại thư mục gốc `d:\vs_code\BTL PPT`:
```powershell
pip install -r requirements.txt
```

### Bước 2: Chạy toàn bộ Unit Tests (16 kiểm thử cho TV2 & TV3)
```powershell
python -m unittest discover -s tests -v
```

### Bước 3: Chạy toàn bộ pipeline thực nghiệm & xuất biểu đồ
```powershell
python main.py
```
Một lệnh duy nhất này sẽ tự động:
1. Sinh và lưu 5 bộ dữ liệu chuẩn vào `data/raw/`.
2. Chạy đầy đủ 36 lượt thực nghiệm cho Jacobi, Gauss–Seidel (TV2) và SOR (TV3) trên TN1–TN3.
3. Xuất 3 bảng CSV đồng nhất cột (`tv2_results.csv`, `tv3_sor_results.csv`, `tv4_combined_results.csv`) vào `results/tables/`.
4. Vẽ 4 biểu đồ chuẩn của báo cáo (300 DPI) vào `results/figures/`.

---

## 5. Kết quả thực nghiệm tổng hợp (TV2 & TV3)

Toàn bộ số liệu dưới đây được trích xuất từ `results/tables/tv4_combined_results.csv` và khớp với các bảng trong báo cáo.

### Bảng 1: TN1 — Ảnh hưởng của tham số điều chuẩn $\lambda$ ($r = 0.97$, seed 4201)

| $\lambda$ | Phương pháp | $\kappa_2(A)$ | $\rho(M)$ | Số vòng lặp | Trạng thái | $\eta_r$ | $e_w$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.01 | Jacobi | 94.00 | 1.9233 | 42 | Phân kỳ | $8.52 \times 10^{11}$ | $1.48 \times 10^{12}$ |
| 0.01 | Gauss–Seidel | 94.00 | 0.9430 | 337 | Hội tụ | $9.73 \times 10^{-11}$ | $9.49 \times 10^{-9}$ |
| 0.01 | SOR ($\omega = 1.2$) | 94.00 | 0.9353 | 301 | Hội tụ | $9.86 \times 10^{-11}$ | $7.39 \times 10^{-9}$ |
| 0.10 | Jacobi | 90.75 | 1.9212 | 42 | Phân kỳ | $8.13 \times 10^{11}$ | $1.41 \times 10^{12}$ |
| 0.10 | Gauss–Seidel | 90.75 | 0.9414 | 328 | Hội tụ | $9.70 \times 10^{-11}$ | $9.30 \times 10^{-9}$ |
| 0.10 | SOR ($\omega = 1.2$) | 90.75 | 0.9335 | 293 | Hội tụ | $9.93 \times 10^{-11}$ | $7.25 \times 10^{-9}$ |
| 1.00 | Jacobi | 67.53 | 1.8998 | 43 | Phân kỳ | $9.66 \times 10^{11}$ | $1.67 \times 10^{12}$ |
| 1.00 | Gauss–Seidel | 67.53 | 0.9258 | 259 | Hội tụ | $9.56 \times 10^{-11}$ | $7.58 \times 10^{-9}$ |
| 1.00 | SOR ($\omega = 1.2$) | 67.53 | 0.9159 | 232 | Hội tụ | $9.73 \times 10^{-11}$ | $5.83 \times 10^{-9}$ |
| 10.00 | Jacobi | 19.54 | 1.7099 | 51 | Phân kỳ | $7.60 \times 10^{11}$ | $1.27 \times 10^{12}$ |
| 10.00 | Gauss–Seidel | 19.54 | 0.7905 | 89 | Hội tụ | $8.11 \times 10^{-11}$ | $2.17 \times 10^{-9}$ |
| 10.00 | SOR ($\omega = 1.2$) | 19.54 | 0.7671 | 79 | Hội tụ | $9.13 \times 10^{-11}$ | $2.73 \times 10^{-9}$ |
| 100.00 | Jacobi | 3.258 | 0.8549 | 147 | Hội tụ | $9.85 \times 10^{-11}$ | $1.20 \times 10^{-10}$ |
| 100.00 | Gauss–Seidel | 3.258 | 0.2795 | 18 | Hội tụ | $8.90 \times 10^{-11}$ | $2.31 \times 10^{-10}$ |
| 100.00 | SOR ($\omega = 1.2$) | 3.258 | 0.3268 | 21 | Hội tụ | $3.86 \times 10^{-11}$ | $1.49 \times 10^{-10}$ |

*Nhận xét:* Khi tăng $\lambda$ từ `0.01` lên `100`, số điều kiện $\kappa_2(A)$ giảm mạnh từ `94.00` xuống `3.258`. Jacobi chỉ chuyển sang hội tụ tại $\lambda = 100$ ($\rho(M_J) = 0.8549 < 1$, cần 147 vòng). Gauss–Seidel giảm từ 337 xuống 18 vòng và SOR ($\omega = 1.2$) giảm từ 301 xuống 21 vòng (nhanh hơn Gauss–Seidel ở các mức $\lambda \le 10$, khi hệ còn kém điều kiện).

---

### Bảng 2: TN2 — Ảnh hưởng của mức tương quan $r$ ($\lambda = 1.0$)

| $r$ | Phương pháp | $\kappa_2(A)$ | $\rho(M)$ | Số vòng lặp | Trạng thái | $\eta_r$ | $e_w$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.10 (seed 5201) | Jacobi | 2.046 | 0.3438 | 22 | Hội tụ | $4.00 \times 10^{-11}$ | $6.48 \times 10^{-11}$ |
| 0.10 (seed 5201) | Gauss–Seidel | 2.046 | 0.1177 | 12 | Hội tụ | $1.24 \times 10^{-11}$ | $3.00 \times 10^{-11}$ |
| 0.10 (seed 5201) | SOR ($\omega = 1.2$) | 2.046 | 0.2001 | 15 | Hội tụ | $3.74 \times 10^{-11}$ | $9.33 \times 10^{-11}$ |
| 0.60 (seed 5202) | Jacobi | 5.141 | 1.0706 | 398 | Phân kỳ | $6.21 \times 10^{11}$ | $1.06 \times 10^{12}$ |
| 0.60 (seed 5202) | Gauss–Seidel | 5.141 | 0.3890 | 25 | Hội tụ | $3.74 \times 10^{-11}$ | $1.58 \times 10^{-10}$ |
| 0.60 (seed 5202) | SOR ($\omega = 1.2$) | 5.141 | 0.3939 | 25 | Hội tụ | $3.72 \times 10^{-11}$ | $2.28 \times 10^{-10}$ |
| 0.97 (seed 5203) | Jacobi | 69.34 | 1.9103 | 42 | Phân kỳ | $6.40 \times 10^{11}$ | $1.12 \times 10^{12}$ |
| 0.97 (seed 5203) | Gauss–Seidel | 69.34 | 0.9335 | 285 | Hội tụ | $9.40 \times 10^{-11}$ | $7.34 \times 10^{-9}$ |
| 0.97 (seed 5203) | SOR ($\omega = 1.2$) | 69.34 | 0.9245 | 257 | Hội tụ | $9.53 \times 10^{-11}$ | $5.45 \times 10^{-9}$ |

*Nhận xét:*
- Khi tương quan tăng từ `0.10` lên `0.97`, $\kappa_2(A)$ tăng từ `2.046` lên `69.34`.
- Ở mức tương quan vừa ($r = 0.60$), $\kappa_2(A) = 5.141$ chưa quá lớn nhưng $\rho(M_J) = 1.0706 > 1$, nên Jacobi vẫn phân kỳ — khẳng định phải kiểm tra trực tiếp $\rho(M)$ thay vì chỉ dựa vào $\kappa_2(A)$.
- Gauss–Seidel và SOR ($\omega = 1.2$) hội tụ ở cả 3 mức tương quan; khi tương quan cao ($r = 0.97$), SOR giảm số vòng lặp từ 285 xuống 257 vòng.

---

### Bảng 3: TN3 — Khảo sát hệ số thư giãn $\omega$ của SOR ($r = 0.97$, $\lambda = 1.0$, seed 6201, $\kappa_2(A) = 83.32$)

| $\omega$ | Phương pháp | $\kappa_2(A)$ | $\rho(M)$ | Số vòng lặp | Trạng thái | $\eta_r$ | $e_w$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| – | Jacobi | 83.32 | 1.9237 | 42 | Phân kỳ | $8.58 \times 10^{11}$ | $1.48 \times 10^{12}$ |
| – | Gauss–Seidel | 83.32 | 0.9433 | 337 | Hội tụ | $9.54 \times 10^{-11}$ | $7.29 \times 10^{-9}$ |
| 0.80 | SOR | 83.32 | 0.9561 | 431 | Hội tụ | $9.58 \times 10^{-11}$ | $8.61 \times 10^{-9}$ |
| 1.00 | SOR | 83.32 | 0.9433 | 337 | Hội tụ | $9.54 \times 10^{-11}$ | $7.29 \times 10^{-9}$ |
| 1.10 | SOR | 83.32 | 0.9384 | 315 | Hội tụ | $9.67 \times 10^{-11}$ | $6.17 \times 10^{-9}$ |
| 1.20 | SOR | 83.32 | 0.9356 | 303 | Hội tụ | $9.81 \times 10^{-11}$ | $5.75 \times 10^{-9}$ |
| 1.30 | SOR | 83.32 | 0.9356 | **299** | Hội tụ | $9.09 \times 10^{-11}$ | $8.79 \times 10^{-9}$ |
| 1.40 | SOR | 83.32 | 0.9389 | 321 | Hội tụ | $8.84 \times 10^{-11}$ | $6.74 \times 10^{-9}$ |
| 1.60 | SOR | 83.32 | 0.9547 | 426 | Hội tụ | $9.71 \times 10^{-11}$ | $1.26 \times 10^{-8}$ |
| 1.80 | SOR | 83.32 | 0.9773 | 877 | Hội tụ | $9.26 \times 10^{-11}$ | $8.73 \times 10^{-9}$ |
| 1.95 | SOR | 83.32 | 0.9946 | 3636 | Hội tụ | $9.57 \times 10^{-11}$ | $1.24 \times 10^{-8}$ |
| 2.05 | SOR | 83.32 | 1.1457 | 192 | Phân kỳ | $1.98 \times 10^{11}$ | $1.02 \times 10^{12}$ |

*Nhận xét:*
- Tại $\omega = 1.00$, SOR cho kết quả và số vòng lặp (`337`) trùng khớp hoàn toàn với Gauss–Seidel.
- Trong lưới khảo sát, **$\omega = 1.30$** đạt số vòng lặp ít nhất (`299` vòng, giảm khoảng `11.3%` so với Gauss–Seidel). Xét riêng bán kính phổ, $\omega = 1.20$ có $\rho(M_\omega) = 0.935610$ nhỏ hơn rất ít so với $0.935612$ tại $\omega = 1.30$.
- Khi $\omega$ tiến gần biên 2 (`1.80`, `1.95`), số vòng lặp tăng vọt (`877` và `3636` vòng). Tại $\omega = 2.05 > 2$, $\rho(M_\omega) = 1.1457 > 1$ và thuật toán phân kỳ, nhất quán với điều kiện hội tụ $0 < \omega < 2$ của SOR trên ma trận SPD.

### Biểu đồ báo cáo (`results/figures/`)
- [Hình 1 — Ảnh hưởng của điều chuẩn lên số điều kiện (TN1)](results/figures/hinh1_tn1_condition_number.png)
- [Hình 2 — Bán kính phổ của ma trận lặp theo $\lambda$ (TN1)](results/figures/hinh2_tn1_spectral_radius.png)
- [Hình 3 — Bán kính phổ của ma trận lặp theo mức tương quan $r$ (TN2)](results/figures/hinh3_tn2_spectral_radius.png)
- [Hình 4 — Độ ổn định của SOR theo hệ số thư giãn (TN3)](results/figures/hinh4_tn3_sor_stability.png)

---

## 6. Đóng góp và Bàn giao (TV2 & TV3)

### Sản phẩm bàn giao TV2
1. Module sinh dữ liệu (`src/generate_data.py`), dựng hệ Ridge (`src/ridge.py`), đo lường (`src/metrics.py`) và 5 tập dữ liệu chuẩn trong `data/raw/`.
2. Cài đặt độc lập Jacobi (`src/jacobi.py`) và Gauss–Seidel (`src/gauss_seidel.py`) bằng NumPy thuần cùng bộ 14 unit tests (`tests/test_algorithms.py`).
3. Kết quả baseline TN1–TN3 trong `results/tables/tv2_results.csv`.

### Sản phẩm bàn giao TV3
1. Cài đặt độc lập SOR (`src/sor.py`) bằng NumPy thuần cùng bộ kiểm thử (`tests/test_sor.py`).
2. Tích hợp trọn bộ thực nghiệm TN1–TN3 và module vẽ biểu đồ báo cáo (`src/plotting.py`) vào pipeline thống nhất `main.py`.
3. Bảng dữ liệu tổng hợp 36 lượt chạy (`results/tables/tv4_combined_results.csv`) và 4 biểu đồ báo cáo (`results/figures/`) sẵn sàng bàn giao cho TV4.
