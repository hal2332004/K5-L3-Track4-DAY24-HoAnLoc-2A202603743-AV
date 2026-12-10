# Lý thuyết Checkpoint 2 · Liên kết số đo, Thời gian & Thí nghiệm A (TODO 4–5 · Nhánh AV)

> Tài liệu này giải thích nền tảng toán học và cơ chế hoạt động của **TODO 4–5** trong [`src/av/av_lab/solution.py`](../src/av/av_lab/solution.py) cùng **Thí nghiệm A (Độ tươi và lag)**.

---

## 1. TODO 4 — Gating $\chi^2$ & Ghép tối ưu Hungarian (`gate_and_associate`)

Khi khung hình có $N_{\text{tracks}}$ xe đang theo dõi và $N_{\text{meas}}$ số đo mới từ cảm biến, ta phải trả lời: **số đo nào thuộc về xe nào?**

### 1.1. Tại sao dùng khoảng cách Mahalanobis thay vì khoảng cách Euclid?

Giả sử một track có độ bất định lớn theo chiều sâu (range) nhưng rất chắc chắn theo góc nhìn (bearing). Nếu dùng khoảng cách Euclid $\sqrt{\Delta x^2 + \Delta y^2}$, ta sẽ đối xử với mọi hướng như nhau.

Ngược lại, **khoảng cách Mahalanobis bình phương** (chính là **NIS** giữa cặp track $i$ và số đo $j$) chuẩn hóa sai lệch innovation $\nu_{ij} = z_j - \hat{z}_i$ theo hiệp phương sai $S_{ij} = H_i P_i H_i^T + R_j$:

$$d_{ij}^2 = \nu_{ij}^T S_{ij}^{-1} \nu_{ij}$$

- Nếu cặp $(i, j)$ là ghép đúng, $d_{ij}^2$ tuân theo phân phối $\chi^2(m)$ với $m = \dim(z)$ ($m=2$ cho LiDAR/Camera, $m=3$ cho Radar).

### 1.2. Gating $\chi^2$: Loại bỏ cặp bất khả thi trước khi ghép

Ta đặt ngưỡng cổng `gate` $=\chi^2_{\text{ppf}}(0{,}99, m)$ (ví dụ `9.21` với $m=2$ và `11.34` với $m=3$):
- Mọi cặp có $d_{ij}^2 > \text{gate}$ (hoặc không hữu hạn `inf`) bị coi là **không hợp lệ** (chỉ có $1\%$ xác suất ghép đúng bị loại nhầm).
- Nếu không lọc gate trước, một số đo nhiễu (false alarm) ở rất xa hoặc một xe mới xuất hiện có thể bị thuật toán ghép toàn cục "kéo nhầm" vào một track cũ.

### 1.3. Ghép toàn cục bằng thuật toán Hungarian (`hungarian_numpy`)

Thay vì ghép tham lam (greedy — dễ gây xung đột khi 2 xe ở gần nhau cùng tranh 1 số đo), thuật toán **Hungarian** tìm tập ghép 1–1 sao cho **tổng chi phí $\sum_{(i,j)} c_{ij}$ nhỏ nhất**.

**Lưu ý cài đặt quan trọng với `inf` và các cặp ngoài gate:**
- Hàm `hungarian_numpy` trong [`avsim/assign.py`](../src/av/avsim/assign.py) dùng thuật toán thế vị (Jonker–Volgenant style) nên **không chấp nhận trực tiếp `np.inf`** (phép trừ `inf - inf` sẽ sinh `NaN`).
- Ngoài ra, nếu giữ nguyên giá trị lớn hữu hạn (nhưng $> \text{gate}$) trong ma trận, một cặp ngoài gate có thể ảnh hưởng đến lựa chọn ghép của các cặp hợp lệ khác.
- Vì thế trong `gate_and_associate`:
  1. Đánh dấu `valid = np.isfinite(c) & (c <= gate)`.
  2. Thay các ô không hợp lệ bằng một hằng số phạt rất lớn `big` (lớn hơn hẳn mọi chi phí hợp lệ trong ma trận).
  3. Chạy `hungarian_numpy` trên ma trận đã thay thế.
  4. Chỉ giữ lại những cặp `(i, j)` mà `valid[i, j]` đúng; mọi track/số đo còn lại đưa vào `unmatched_tracks` và `unmatched_meas`.

> **Liên hệ câu hỏi bảo vệ (vì sao NIS sau gating có thể lệch thấp?):**
> Vì gating cắt bỏ đuôi trên của phân phối $\chi^2$ ($d^2 > \text{gate}$). Khi tính trung bình các giá trị NIS còn lại sau gating, phân phối bị **cắt cụt bên phải (right-truncated)** nên kỳ vọng thực tế có thể hơi thấp hơn $\text{dof}$ (hoặc $\text{mean\_per\_dof} < 1$) ngay cả khi bộ lọc chuẩn!

---

## 2. TODO 5 — Ước lượng độ trễ thời gian $\tau$ (`estimate_time_offset`)

### 2.1. Độ trễ chưa biết làm hỏng bộ lọc như thế nào?

Giả sử một cảm biến (ví dụ Camera) bị trễ thêm $\tau$ giây so với đồng hồ hệ thống, tức phép đo được chụp ở thời điểm $t - \tau$ nhưng lại bị gắn timestamp là $t$.
- Ở thời điểm $t$, xe mục tiêu đang đi tới vị trí mới $x(t)$, nhưng phép đo lại phản ánh vị trí cũ $x(t - \tau)$ (lùi lại khoảng $v \cdot \tau$).
- Kết quả: innovation $\nu = z_{\text{cũ}} - h(x(t))$ mang sai lệch hệ thống theo hướng ngược chuyển động $\rightarrow$ **NIS phình to** tỉ lệ với $\tau^2$.

### 2.2. Quét lưới & Giám sát thụ động (Leave-one-out Scan)

Hàm `scaffold.nis_scan_runner` dựng track từ **hai cảm biến lành còn lại**, rồi chỉ **giám sát thụ động** cảm biến đang nghi ngờ (không dùng nó để kéo track, tránh "vạ lây") sau khi lùi timestamp của nó đi $\tau$ giây và tăng bộ đệm lên `lag + tau`.

Với mỗi ứng viên $\tau$ trên lưới mặc định `0, 0.05, ..., 0.60` s:
- Tính trung bình `NIS / dof`.
- Quanh giá trị trễ thật $\tau^*$, sai số vị trí xấp xỉ $v(\tau - \tau^*)$, nên đồ thị `NIS / dof` theo $\tau$ có dạng **hình chữ U (parabol)** với đáy tại $\tau^*$.

### 2.3. Tinh chỉnh parabol 3 điểm (Parabolic Refinement)

Vì lưới bước $0{,}05\text{ s}$ khá thô (ví dụ trễ thật là $0{,}23\text{ s}$ thì điểm lưới gần nhất là $0{,}25\text{ s}$), sau khi tìm chỉ số cực tiểu $i$ trên lưới:
- Nếu $i$ nằm ở **biên** ($i=0$ hoặc $i=n-1$), giữ nguyên $\hat{\tau} = \tau_i$.
- Nếu $0 < i < n - 1$, ta khớp một đường parabol đi qua 3 điểm lân cận $(\tau_{i-1}, y_{i-1}), (\tau_i, y_i), (\tau_{i+1}, y_{i+1})$ và lấy đỉnh cực tiểu giải tích:

$$\tau_{\text{cand}} = x_2 - \frac{1}{2}\,\frac{(x_2 - x_1)^2(y_2 - y_3) - (x_2 - x_3)^2(y_2 - y_1)}{(x_2 - x_1)(y_2 - y_3) - (x_2 - x_3)(y_2 - y_1)}$$

(chỉ nhận $\tau_{\text{cand}}$ nếu parabol ngửa lên và $\tau_{\text{cand}} \in [\tau_{i-1}, \tau_{i+1}]$). Nhờ vậy sai số ước lượng giảm xuống **dưới một bước lưới**.

---

## 3. Thí nghiệm A — Độ tươi (Freshness) và Độ trễ đệm (`lag`)

Trong [`avsim/runner.py`](../src/av/avsim/runner.py), các gói đo từ 3 cảm biến có độ trễ danh định khác nhau:
- **Radar:** 20 Hz, trễ **0,05 s**
- **Camera:** 10 Hz, trễ **0,08 s**
- **LiDAR:** 10 Hz, trễ **0,10 s**

### 3.1. Hai chiến lược thời gian

1. **Dùng giờ đến (`time_source = "arrival"`):** Xem thời điểm gói tin tới bộ lọc $t_{\text{arrive}}$ chính là thời điểm chụp ảnh/quét.
   - *Hệ quả:* Với tốc độ xe ego $v \approx 11\text{ m/s}$ (hoặc xe khác chạy $15\text{–}25\text{ m/s}$), một độ lệch thời gian $\Delta t = 0{,}10\text{ s}$ (LiDAR) gây ra sai số vị trí trực tiếp:
     $$\Delta s = v \cdot \Delta t$$
     Ví dụ tại $v = 11\text{ m/s}$:
     - Với $\Delta t = 0{,}05\text{ s}$ (Radar): $\Delta s = 11 \times 0{,}05 = 0{,}55\text{ m}$.
     - Với $\Delta t = 0{,}08\text{ s}$ (Camera): $\Delta s = 11 \times 0{,}08 = 0{,}88\text{ m}$.
     - Với $\Delta t = 0{,}10\text{ s}$ (LiDAR): $\Delta s = 11 \times 0{,}10 = 1{,}10\text{ m}$.
   - Hơn nữa các cảm biến bị lệch pha nhau, kéo track giật qua lại $\rightarrow$ RMSE cao và NIS xấu.

2. **Dùng `timestamp` kèm bộ đệm sắp xếp lại (Reorder Buffer `lag`):**
   Tại bước mô phỏng $t_k$, bộ lọc chỉ giải phóng và xử lý các số đo có `timestamp <= t_k - lag` (theo thứ tự `timestamp` tăng dần), rồi ngoại suy trạng thái từ `tracker.t` ($\approx t_k - \text{lag}$) lên hiện tại $t_k$ qua `tracker.tracks(t_k)`.

   - **Khi `lag` quá nhỏ (`lag = 0` hoặc `0,05` s):**
     Tại $t_k$, gói **Radar** chụp lúc $t_k - 0{,}05$ đã tới và đẩy đồng hồ bộ lọc lên $t_k - 0{,}05$. Một lát sau gói **LiDAR** chụp lúc $t_k - 0{,}08$ mới tới (vì LiDAR trễ $0{,}10\text{ s}$). Vì $t_{\text{lidar}} < t_{\text{tracker}}$, `Tracker.update` xem đây là số đo quá khứ và **bỏ luôn (`n_late += 1`)**! Kết quả là mất nhiều số đo LiDAR chính xác $\rightarrow$ RMSE tăng, HOTA/MOTA giảm.
   - **Điểm gãy (Breakpoint):** Khi `lag` đủ lớn hơn **chênh lệch trễ lớn nhất** giữa cảm biến nhanh nhất và chậm nhất ($\ge 0{,}10 - 0{,}05 = 0{,}05\text{ s}$, an toàn ở mốc $0{,}10\text{ s}$ khi có jitter), hầu hết số đo đến kịp trước khi đồng hồ bộ lọc trôi qua $\rightarrow$ `n_late` giảm về gần $0$, các cảm biến hợp nhất đồng bộ đúng thứ tự thời gian.
   - **Khi `lag` quá lớn (`lag = 0,25` hoặc `0,40` s):**
     Dù không còn rơi số đo (`n_late = 0`), để xuất trạng thái ở thời điểm hiện tại $t_k$, `tracker.tracks(t_k)` phải **dự đoán mù (coast / CV extrapolation)** suốt một khoảng `lag` giây chưa có số đo mới. Bất kỳ pha tăng tốc, phanh hay cắt làn nào xảy ra trong $0{,}40\text{ s}$ cuối đều bị bỏ lỡ ở đầu ra $\rightarrow$ sai số vị trí `rmse_pos` tăng trở lại (đây là đánh đổi kinh điển giữa **độ đầy đủ của hợp nhất** và **độ tươi của ước lượng**).

---

## 4. Kết quả thực nghiệm A thực tế (trên MSSV `2A202603743`)

Từ [`src/av/results/A.csv`](../src/av/results/A.csv), trung bình trên 4 seed **tuning** (sạch, không lỗi) và 4 seed **eval** (có lỗi ẩn):

| Split | `time_source` | `lag` (s) | `rmse_pos` (m) | `mota` | `HOTA` | `nis_in_band` | `nees_in_band` | `nis_mean` | `n_late` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tuning | `arrival` | 0,15 | 0,6703 | 0,8821 | 0,6849 | 0,9642 | 0,6021 | 1,0640 | 0 |
| tuning | `stamp` | 0,00 | 0,6259 | 0,8845 | 0,7189 | 0,9647 | 0,7377 | 1,0464 | 0 |
| tuning | `stamp` | 0,05 | 0,6144 | 0,8917 | 0,7222 | 0,9647 | 0,7348 | 1,0453 | 0 |
| **tuning** | **`stamp`** | **0,10** | **0,6013** | 0,8830 | **0,7240** | 0,9639 | 0,7293 | **0,9849** | 0 |
| tuning | `stamp` | 0,15 | 0,6266 | 0,8769 | 0,7118 | 0,9635 | 0,7136 | 0,9860 | 0 |
| tuning | `stamp` | 0,25 | 0,6276 | 0,8654 | 0,7024 | 0,9638 | 0,7024 | 0,9853 | 0 |
| tuning | `stamp` | 0,40 | 0,6753 | 0,8553 | 0,6768 | 0,9635 | 0,6967 | 0,9863 | 0 |
| **eval** | **`stamp`** | **0,10** | **0,7019** | **0,7364** | **0,6667** | **0,9574** | **0,6508** | **1,0327** | 0 |

### Đối chiếu dự đoán và giải thích chi tiết (rất hữu ích khi bảo vệ miệng):
1. **Cấu hình được chọn trên tuning:** `{'time_source': 'stamp', 'lag': 0.10}` (vì đạt `rmse_pos = 0,6013 m` và `HOTA = 0,7240` tốt nhất). TN B và TN C sẽ tự động dùng `lag = 0,10 s` này.
2. **Tại sao `n_late = 0` ngay cả khi `lag = 0`?**
   Trong mô phỏng sạch này, độ trễ của Radar (0,05 s), Camera (0,08 s), LiDAR (0,10 s) là hằng số theo chu kỳ 20 Hz ($\Delta t = 0{,}05\text{ s}$). Ví dụ tại $t_k = 1{,}05\text{ s}$, Radar chụp lúc $1{,}00\text{ s}$ tới nơi đẩy `tracker.t = 1,00`; đến $t_k = 1{,}10\text{ s}$, LiDAR chụp lúc $1{,}00\text{ s}$ mới tới nơi, lúc này `t = 1,00 == tracker.t` nên không bị tính là đi ngược quá khứ (`t < tracker.t - 1e-9` là False).
3. **Vậy tại sao điểm gãy vẫn nằm đúng ở `lag = 0,10 s`?**
   - Với `lag < 0,10 s` (`0,00` và `0,05`), Radar tại $t = 1{,}00\text{ s}$ cập nhật *trước*, còn LiDAR/Camera tại $t = 1{,}00\text{ s}$ phải đợi đến nhịp sau ($1{,}10\text{ s}$) mới cập nhật — làm đảo thứ tự cảm biến trong cùng mốc thời gian (`nis_mean` nhảy từ `0,985` lên `1,046`) và làm khung hình trung gian thiếu thông tin LiDAR/Camera.
   - Từ `lag >= 0,10 s`, mọi cảm biến ở cùng timestamp $t$ đều vào đủ cùng lúc (theo thứ tự chuẩn `LiDAR -> Radar -> Camera`), nên `nis_mean` ổn định hẳn quanh `0,985`. Nhưng khi tăng `lag` lên `0,15 -> 0,40 s`, `tracker.tracks(t_k)` phải ngoại suy CV mù xa hơn $\rightarrow$ `rmse_pos` tăng đều từ `0,6013 m` lên `0,6753 m` và `HOTA` giảm từ `0,7240` xuống `0,6768`.
4. **So với `arrival` (`lag = 0,15 s`):** `arrival` bị lệch thời gian $0{,}05\text{–}0{,}10\text{ s}$ tương ứng dịch vị trí $v \cdot \Delta t \approx 0{,}55\text{–}1{,}10\text{ m}$ ở $v = 11\text{ m/s}$, khiến `rmse_pos` tăng lên `0,6703 m` và `nees_in_band` tụt xuống `0,6021` (so với `0,7293` của `stamp` tại `lag = 0,10 s`).

