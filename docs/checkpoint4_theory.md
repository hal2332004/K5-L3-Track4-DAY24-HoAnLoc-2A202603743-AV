# Lý thuyết Checkpoint 4 · Chẩn đoán lỗi cảm biến, Bonus & Thí nghiệm C (TODO 8 & B1–B3 · Nhánh AV)

> Tài liệu này giải thích thuật toán chẩn đoán lỗi **TODO 8 (`diagnose`)**, 3 hàm **Bonus (`ci_fuse`, `oosm_reprocess`, `cusum`)** trong [`src/av/av_lab/solution.py`](../src/av/av_lab/solution.py) và quy trình chốt kết quả **Thí nghiệm C** (`C` $\rightarrow$ `all` $\rightarrow$ `commit` $\rightarrow$ `reveal`).

---

## 1. TODO 8 — Chẩn đoán lỗi cảm biến bằng Leave-One-Out & GLR (`diagnose`)

### 1.1. Tại sao phải dùng innovation "bỏ-một-cảm-biến" (Leave-One-Out)?

Nếu ta dùng cả 3 cảm biến (LiDAR, Radar, Camera) để cập nhật cùng một track rồi mới xem NIS của từng cảm biến:
- Khi **Camera bị lệch (bias)** hoặc **trễ (latency)**, chính các phép đo lỗi của Camera sẽ **kéo trạng thái $x$ của track lệch theo Camera**!
- Kết quả là: Camera vẫn có vẻ khớp vừa vừa, còn **LiDAR và Radar lành lại bị tăng NIS oan** ("vạ lây") $\rightarrow$ rất khó chỉ mặt đúng cảm biến hỏng.

Giải pháp trong `scaffold.loo_innovations`:
Với mỗi cảm biến $c \in \{\text{LiDAR}, \text{Radar}, \text{Camera}\}$, ta chạy một tracker riêng chỉ dùng **2 cảm biến còn lại** để dựng track, còn cảm biến $c$ chỉ được **giám sát thụ động** (ghi lại $\nu_k, \text{sd}_k, g_k, \hat{z}_k$ mà không sửa state). Nhờ đó lỗi của $c$ hiện lên nguyên vẹn trên chính chuỗi innovation của $c$!

### 1.2. Phát hiện 3 loại lỗi

Chuẩn hóa innovation và đạo hàm thời gian theo độ lệch chuẩn dự đoán `sd`:

$$nn_k = \frac{\nu_k}{\text{sd}_k}, \qquad gn_k = \frac{g_k}{\text{sd}_k}$$

1. **Dropout (Mất tín hiệu từng đợt):**
   - Kiểm tra trực tiếp luồng thời gian đo `meas["t"]` của từng cảm biến: nếu tồn tại khoảng trống giữa 2 timestamp liên tiếp $> 1{,}0\text{ s}$, cảm biến đó bị dropout tại thời điểm ngay trước khoảng trống đầu tiên.
   - *Giới hạn khi sửa dropout:* Không giống `bias` hay `latency` (có thể trừ độ lệch hoặc lùi timestamp), **dropout không thể bù bằng hiệu chỉnh dữ liệu** vì bản chất là mất hẳn số đo! Tracker chỉ còn cách **coast** (ngoại suy thuần CV dựa vào 2 cảm biến còn lại, hoặc tối đa `max_coast = 1,5 s` nếu mất hoàn toàn). Khi mất LiDAR, mất đo $(x, y)$ trực tiếp; độ bất định $P$ phình to khiến cửa sổ **gating $\chi^2$** mở rộng hoặc nếu mất quá `1,5 s` / `P[0,0] > 100` thì track bị cắt (`prune`), dễ gây đứt gãy ID (`IDSW`) và giảm `MOTA`.

2. **Bias (Lệch hằng số hoặc tỉ lệ tầm xa) — Thống kê GLR:**
   Với giả thuyết lỗi bắt đầu từ chỉ số $i$ ($n = N - i$ mẫu từ $i$ về cuối), tổng tích lũy ngược $S_i = \sum_{k=i}^{N-1} nn_k$ cho thống kê kiểm định tỉ lệ hợp lý tổng quát (**GLR**):
   $$\text{GLR}_{\text{bias}}(i) = \frac{\|S_i\|_2^2}{n}$$
   - Dưới $H_0$ (cảm biến khỏe, $nn_k \sim \mathcal{N}(0, I_m)$), $\text{GLR}_{\text{bias}}(i) \sim \chi^2(m)$. Khi có bias $\mu \ne 0$, tử số tăng theo $n^2 \|\mu\|^2$ nên cả biểu thức tăng tuyến tính theo $n$ ($\propto n \|\mu\|^2$).
   - Lấy $\max_i \text{GLR}_{\text{bias}}(i)$ chia cho ngưỡng báo động giả để ra `score`.
   - Với `estimate` của `bias`: ước lượng `bias` cộng trung bình $\bar{\nu}$, riêng với cảm biến cực (Radar/Camera) so sánh mô hình cộng $z_r \approx \hat{r} + b_r$ với mô hình nhân $z_r \approx s \cdot \hat{r}$ để phát hiện đúng **range scale** (ví dụ Camera lệch tiêu cự/tỉ lệ tầm xa) hay **range bias** cộng tính!

3. **Latency (Trễ thời gian $\tau$) — Chiếu GLR lên đạo hàm thời gian $gn$:**
   Nếu phép đo cũ $\tau$ giây mang timestamp mới $t$, ta có xấp xỉ Taylor bậc 1:
   $$z(t - \tau) \approx \hat{z}(t) + \tau\,g(t) \implies \nu(t) \approx \tau\,g(t) + \varepsilon$$
   Đặt bài toán hồi quy tuyến tính qua gốc tọa độ trên đoạn đuôi từ $i$ tới cuối:
   $$\hat{\tau}(i) = \frac{\sum_{k=i}^{N-1} gn_k \cdot nn_k}{\sum_{k=i}^{N-1} \|gn_k\|^2}, \qquad \text{GLR}_{\text{latency}}(i) = \frac{\left(\sum_{k=i}^{N-1} gn_k \cdot nn_k\right)^2}{\sum_{k=i}^{N-1} \|gn_k\|^2}$$
   - Chỉ nhận giả thuyết khi $\hat{\tau}(i) \in (0{,}1;\, 1{,}0)\text{ s}$ để tránh nhầm nhiễu nhỏ thành trễ.
   - Độ lớn $\text{GLR}_{\text{latency}}$ lộ rõ nhất khi có **xe chạy tốc độ tương đối lớn** (xe vượt ở giây 14–17 hoặc ego lạng nhẹ), vì khi đó $g = \partial \hat{z}/\partial t$ lớn!
   - Khi chạy sửa (`refine_tau = True` trong TN C), `run_fixed` gọi lại **TODO 5 (`estimate_time_offset`)** để quét NIS và tinh chỉnh parabol ra $\hat{\tau}$ chính xác hơn xấp xỉ tuyến tính một bước.

---

## 2. Ba hàm Bonus (B1–B3)

### 2.1. B1 — Covariance Intersection (`ci_fuse`)

Khi hợp nhất hai ước lượng $(x_a, P_a)$ và $(x_b, P_b)$ từ hai tracker/nguồn độc lập về công thức nhưng **không biết tương quan chéo $P_{ab}$** (ví dụ cả hai cùng chia sẻ một phần dữ liệu quá khứ hoặc chung cảm biến):
- Nếu dùng Kalman thông thường ($P^{-1} = P_a^{-1} + P_b^{-1}$), bộ lọc sẽ **quá tự tin** (đếm trùng thông tin), tạo ma trận $P$ nhỏ hơn thực tế.
- **Covariance Intersection (CI)** lấy tổ hợp lồi của ma trận thông tin với $\omega \in [0, 1]$:
  $$P^{-1} = \omega P_a^{-1} + (1 - \omega) P_b^{-1}, \qquad x = P\big(\omega P_a^{-1} x_a + (1 - \omega) P_b^{-1} x_b\big)$$
  và chọn $\omega$ trên lưới cực tiểu hóa $\operatorname{trace}(P)$. CI **đảm bảo tính nhất quán bảo thủ** ($P \succeq P_{\text{thật}}$) bất kể tương quan chéo bằng bao nhiêu.

### 2.2. B2 — Xử lý số đo đến muộn (`oosm_reprocess`)

Thay vì bỏ số đo đến trễ (OOSM – Out-Of-Sequence Measurement) hoặc phải tăng `lag` làm mất độ tươi, `ReprocessTracker` lưu lại lịch sử các lần quét kèm `snapshot` của tracker ngay trước mỗi lần quét. Khi có gói `scan = (t, sensor, z, ego)` cũ hơn thời điểm hiện tại của tracker:
1. Quay lui về bản sao (`copy.deepcopy`) ngay trước mốc $t$.
2. Chèn `scan` vào đúng vị trí theo thứ tự thời gian.
3. Chạy lại (`predict` + `update`) từ đó tới hiện tại và tái tạo lại các snapshot mới.

### 2.3. B3 — Bộ dò trôi CUSUM (`cusum`)

Thống kê **CUSUM một phía** tích lũy phần vượt quá mức trôi cho phép $\nu$ ($\approx 1{,}5$, nhỉnh hơn kỳ vọng $1{,}0$ của `NIS/dof` lúc bình thường):

$$g_k = \max(0,\, g_{k-1} + s_k - \nu)$$

Khi cảm biến bình thường ($s_k \approx 1 < \nu$), $g_k$ bị kéo về $0$. Khi có lỗi nhỏ kéo dài ($s_k > \nu$), $g_k$ tích lũy dần cho tới khi vượt ngưỡng $h$ ($g_k > h$) và phát báo động. So với việc nhìn từng mẫu rời rạc, CUSUM phát hiện **lỗi lệch nhỏ nhưng dai dẳng** nhanh và nhạy hơn hẳn.

---

## 3. Kết quả thực nghiệm C thực tế (trên MSSV `2A202603743`, `lag = 0,10 s`)

Commit chẩn đoán trước reveal: `d22e75f` (`docs: record diagnosis before reveal`).

### 3.1. Chọn phương pháp trên tuning (4 seed × 2 cấu hình `refine_tau`)

| Split | `refine_tau` | Độ đúng chẩn đoán | `rmse_pos` (m) | `mota` | `nis_mean` |
|---|---|---:|---:|---:|---:|
| tuning | `False` | 4 / 4 (1,00) | 0,6876 | 0,8265 | 1,0077 |
| **tuning** | **`True`** | **4 / 4 (1,00)** | **0,6715** | **0,8407** | **1,0067** |

$\rightarrow$ Chọn `{'refine_tau': True}` trên tuning đúng như dự đoán C (dùng TODO 5 tinh chỉnh $\hat{\tau}$ cho lỗi `latency` giảm `rmse_pos` và tăng `mota`).

### 3.2. Đối chiếu chẩn đoán & hiệu năng trên eval (4 seed, sau `reveal`)

| Seed `eval` | Ground truth (lỗi @ onset) | Chẩn đoán của `diagnose` | `correct` | `onset_error` (s) | `tau_hat` (s) | `pre_rmse` $\to$ `rmse` (m) | `pre_mota` $\to$ `mota` | `pre_nis` $\to$ `nis_mean` |
|---|---|---|---|---:|---:|---:|---:|---:|
| `2899207600432317588` | `radar latency` @ 10,07 s (0,40 s) | `radar latency` @ 10,00 s | True | 0,07 | 0,4005 | 0,8192 $\to$ 0,7664 | 0,6727 $\to$ 0,7320 | 1,0648 $\to$ 1,0391 |
| `13173863151568560720` | `camera dropout` @ 9,43 s | `camera dropout` @ 9,35 s | True | 0,08 | — | 0,5854 $\to$ 0,6641 | 0,8048 $\to$ 0,7632 | 1,0380 $\to$ 1,0378 |
| `13542456147149142132` | `lidar bias` @ 10,44 s | `lidar bias` @ 10,60 s | True | 0,16 | — | 0,7741 $\to$ 0,5727 | 0,7078 $\to$ 0,8044 | 0,9777 $\to$ 1,0011 |
| `12894340007103752448` | `camera latency` @ 10,09 s (0,50 s) | `camera latency` @ 10,25 s | True | 0,16 | 0,4633 | 0,6289 $\to$ 0,7356 | 0,7603 $\to$ 0,7468 | 1,0502 $\to$ 1,0285 |

### 3.3. Giải thích các hiện tượng quan trọng sau sửa
1. **Độ chính xác chẩn đoán đạt 4/4 (100%) trên eval** với sai số thời điểm khởi phát (`onset_error`) chỉ từ `0,07` đến `0,16 s`; đặc biệt ở seed `radar latency`, $\hat{\tau} = 0{,}4005\text{ s}$ gần như trùng khớp hoàn toàn với độ trễ thật `0,40 s`.
2. **`lidar bias` và `radar latency` cải thiện rõ rệt cả RMSE lẫn MOTA:**
   - `lidar bias`: trừ đúng độ lệch giúp `rmse_pos` giảm từ `0,7741` xuống `0,5727 m`, `mota` tăng từ `0,7078` lên `0,8044`.
   - `radar latency`: bù $\hat{\tau} = 0{,}4005\text{ s}$ giảm `rmse_pos` từ `0,8192` xuống `0,7664 m`, `mota` tăng từ `0,6727` lên `0,7320`, `nis_mean` về gần 1 (`1,0648 -> 1,0391`).
3. **Tại sao `camera latency` lại tăng `rmse_pos` (`0,6289 -> 0,7356 m`) dù `nis_mean` tốt lên (`1,0502 -> 1,0285`)?**
   Trong `run_fixed`, khi lùi timestamp camera đi $\hat{\tau} = 0{,}4633\text{ s}$, bộ đệm phải tăng `lag` từ `0,10 s` lên `0,10 + 0,4633 = 0,5633 s` để chờ camera khớp đúng khung thời gian. Toàn bộ đầu ra `tracks(t_k)` vì thế phải ngoại suy CV mù suốt `0,5633 s` (chịu sai số động học ở xe chuyển làn/tăng tốc). Đây là đánh đổi tự nhiên giữa **đồng bộ cảm biến** (`nis_mean` giảm) và **độ tươi của đầu ra** (đã thấy ở TN A).
4. **Tại sao `camera dropout` có `rmse_pos` tăng nhẹ (`0,5854 -> 0,6641 m`)?**
   Dropout không có cách bù trực tiếp; khi trong danh sách `candidates` còn một giả thuyết phụ (`radar bias` có `score` nhỉnh trên 1), `run_fixed` chỉ lọc các giả thuyết `bias`/`latency` nên đã thử áp dụng giả thuyết phụ này lên tracker.

### 3.4. Tổng hợp trung vị trên 4 seed eval (so với ngưỡng verifier)

| Chỉ số | Trung vị eval đạt được | Ngưỡng verifier | Trạng thái |
|---|---:|---:|---|
| `rmse_pos` | 0,69981 m | $\le 0{,}894\text{ m}$ | Đạt |
| `mota` | 0,75501 | $\ge 0{,}677$ | Đạt |
| `HOTA` | 0,67232 | $\ge 0{,}560$ | Đạt |
| `IDF1` | 0,85961 | $\ge 0{,}703$ | Đạt |
| `nis_mean` (NIS/dof) | 1,03315 | $[0{,}6;\, 1{,}6]$ | Đạt |
| `nis_in_band` | 0,95973 | $\ge 0{,}762$ | Đạt |
| `nees_in_band` | 0,70373 | $\ge 0{,}540$ | Đạt |
| `fde6` (từ TN B) | 1,3262 m | $\le 1{,}775\text{ m}$ | Đạt |
| `diagnosis_accuracy` | 1,00000 | $\ge 0{,}75$ | Đạt |

