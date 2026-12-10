# Lý thuyết Checkpoint 3 · Dự đoán quỹ đạo, Đa mode & Luật phanh (TODO 6–7 · Nhánh AV)

> Tài liệu này giải thích nền tảng toán học, thiết kế mô hình và ý nghĩa quyết định cho **TODO 6–7** trong [`src/av/av_lab/solution.py`](../src/av/av_lab/solution.py) cùng **Thí nghiệm B (Quỹ đạo và cảnh báo phanh)**.

---

## 1. TODO 6 — Mô hình dự đoán đơn mode: CV & CTRV tắt dần

### 1.1. Dự đoán CV (`predict_cv`)

Ngoại suy thẳng từ trạng thái hiện tại $x = [p_x, p_y, v_x, v_y]^T$ trên các mốc thời gian `HORIZONS` $= \{0{,}5; 1{,}0; \dots; 6{,}0\}\text{ s}$:

$$\hat{p}(t) = \begin{bmatrix} p_x + v_x\,t \\ p_y + v_y\,t \end{bmatrix}$$

- **Ưu điểm:** đơn giản, ổn định khi xe đi thẳng đều.
- **Nhược điểm:** ở chân trời dài ($3\text{–}6\text{ s}$), chỉ cần một sai lệch nhỏ trong vận tốc ngang $v_y$ khi xe đang cắt làn hoặc lắc nhẹ vô-lăng, đường thẳng ngoại suy sẽ **trôi vọt ra khỏi mặt đường**!

### 1.2. Ước lượng tốc độ quay $\omega$ (`estimate_turn_rate`)

Từ lịch sử vận tốc $(v_x, v_y)$ cách nhau bước `dt`, lấy góc hướng chuyển động tại hai thời điểm cách nhau `window`:

$$\theta_1 = \operatorname{atan2}(v_{y,1}, v_{x,1}), \quad \theta_2 = \operatorname{atan2}(v_{y,2}, v_{x,2}), \quad \omega = \frac{\operatorname{wrap}(\theta_2 - \theta_1)}{k \cdot dt}$$

> **Tại sao phải kiểm tra tốc độ $\ge 1\text{ m/s}$?**
> Khi xe gần đứng yên ($v < 1\text{ m/s}$), nhiễu đo nhỏ của $(v_x, v_y)$ làm góc $\operatorname{atan2}(v_y, v_x)$ quay loạn $360^\circ$, tạo ra $\omega$ giả rất lớn. Vì thế ta bắt buộc trả $\omega = 0$ khi lịch sử ngắn hoặc một trong hai mẫu có tốc độ $< 1\text{ m/s}$.

### 1.3. CTRV tắt dần (`predict_ctrv`)

Trong **CTRV sách giáo khoa** ($\tau = \infty$), xe giữ nguyên tốc độ $v = \sqrt{v_x^2 + v_y^2}$ và tốc độ quay $\omega$ mãi mãi ($\text{yaw}(t) = \text{yaw}_0 + \omega t$), tức đi theo **đường tròn khép kín**. Trên cao tốc, nếu một xe đang đánh lái nhẹ để chuyển làn mà ta dự đoán nó quay vòng tròn suốt 6 giây, quỹ đạo dự đoán sẽ rẽ ngoặt quá đà.

Do đó bài lab dùng **CTRV có $\omega$ tắt dần theo hàm mũ** với hằng số thời gian $\tau = 3{,}0\text{ s}$:

$$\omega(t) = \omega\,e^{-t/\tau} \implies \text{yaw}(t) = \text{yaw}_0 + \int_0^t \omega\,e^{-u/\tau}\,du = \text{yaw}_0 + \omega\tau\left(1 - e^{-t/\tau}\right)$$

Khi $t \to \infty$, góc hướng tiệm cận một độ đổi hướng hữu hạn $\text{yaw}_0 + \omega\tau$ rồi đi thẳng tiếp. Ta tích phân số bằng **quy tắc điểm giữa (midpoint)** với bước tối đa $0{,}05\text{ s}$:

$$p_{k+1} = p_k + v \begin{bmatrix} \cos(\text{yaw}(t_k + h/2)) \\ \sin(\text{yaw}(t_k + h/2)) \end{bmatrix} h$$

Phương pháp điểm giữa có sai số bậc hai $\mathcal{O}(h^2)$, rất chính xác trên cung tròn lẫn đoạn chuyển tiếp.

---

## 2. TODO 7 — Dự đoán đa mode bám làn & `brier-minFDE`

### 2.1. Ý tưởng cốt lõi: Tại sao một quỹ đạo duy nhất là không đủ?

Khi một xe chạy làn bên có hơi hướng nhích sang trái/phải, tương lai có **nhiều khả năng rời rạc** (tiếp tục giữ làn hoặc chuyển hẳn sang làn cạnh). Nếu một mô hình chỉ xuất ra **trung bình** của hai khả năng đó, quỹ đạo trung bình sẽ đi ngay trên **vạch kẻ đường** — sai với cả hai kịch bản!

### 2.2. Chiếu Frenet & Tạo 3 mode (`predict_multimodal`)

1. **Chuyển sang hệ tọa độ gắn theo đường (Frenet):**
   Dùng `road.project(x, y)` để lấy $(s_0, d_0, \text{ryaw})$, trong đó $s$ là tọa độ dọc tim đường, $d$ là độ lệch ngang (dương về bên trái), $\text{ryaw}$ là hướng tiếp tuyến đường. Tách vận tốc thành phần dọc và ngang:
   $$v_s = v_x \cos(\text{ryaw}) + v_y \sin(\text{ryaw}), \quad v_d = -v_x \sin(\text{ryaw}) + v_y \cos(\text{ryaw})$$

2. **Ba giả thuyết quỹ đạo:**
   - **Mode 0 (Giữ làn):** hướng về tâm làn hiện tại $d_{\text{target}} = \text{lane\_d}(\text{lane})$ với thời gian chuyển tiếp $T = 2{,}0\text{ s}$.
   - **Mode 1 (Đổi làn trái):** hướng về tâm làn `lane + 1` với $T = t_{\text{change}} = 3{,}5\text{ s}$ (nếu tồn tại).
   - **Mode 2 (Đổi làn phải):** hướng về tâm làn `lane - 1` với $T = t_{\text{change}} = 3{,}5\text{ s}$ (nếu tồn tại).

   Dọc đường đi đều $s(t) = s_0 + v_s t$; ngang đường chuyển mượt bằng **đa thức bậc 5 (smoothstep)** sao cho vị trí, vận tốc và gia tốc ngang tại $u = 0$ và $u = 1$ liên tục trơn tru:
   $$d(t) = d_0 + (d_{\text{target}} - d_0)\,\big(u^3(10 - 15u + 6u^2)\big), \quad u = \min\left(\frac{t}{T}, 1\right)$$

3. **Cập nhật xác suất kiểu Bayes từ $v_d$:**
   Từ phân bố tiền nghiệm `prior = (0.8, 0.1, 0.1)`, nhân với hợp lý Gauss của vận tốc ngang $v_d$ ứng với các vận tốc ngang đặc trưng $\mu = (0, +v_{\text{lat}}, -v_{\text{lat}})$ và độ lệch chuẩn $\sigma_{v_d} = 0{,}4\text{ m/s}$:
   $$p_m \propto \text{prior}_m \cdot \exp\left(-\frac{(v_d - \mu_m)^2}{2\sigma_{v_d}^2}\right)$$
   Làn không tồn tại (vd đã ở làn ngoài cùng bên trái hoặc bên phải) bị gán xác suất $0$ và quỹ đạo trùng mode giữ làn, rồi chuẩn hóa $\sum p_m = 1$.

### 2.3. Thước đo `brier-minFDE` (`brier_min_fde`)

- **`minFDE`:** sai số điểm cuối ($t = 6\text{ s}$) của mode tốt nhất: $\min_m \|\hat{p}_m(T) - p_{\text{gt}}(T)\|_2$.
  *Hạn chế của `minFDE` thuần:* chỉ cần sinh thật nhiều mode phủ kín mặt đường thì `minFDE` sẽ rất nhỏ, ngay cả khi xác suất gán cho mode đúng gần bằng $0$!
- **`brier-minFDE`:** cộng thêm phạt Brier cho xác suất $p_{\text{best}}$ của mode gần ground truth nhất:
  $$\text{brier-minFDE} = \text{minFDE} + (1 - p_{\text{best}})^2$$
  - Nếu đổi xác suất các mode (nhưng giữ nguyên quỹ đạo), `minFDE` không đổi, nhưng `brier-minFDE` thay đổi.
  - Để đạt `brier-minFDE` thấp, mô hình phải vừa dự đoán đúng hình học quỹ đạo, vừa **tự tin đúng lúc (calibrated probability)** vào mode xảy ra thật.

---

## 3. Thí nghiệm B — Đánh đổi giữa Sai số quỹ đạo & Quyết định phanh

Trong [`av_lab/experiments.py`](../src/av/av_lab/experiments.py):
- **Đánh giá quỹ đạo:** `ADE` trung bình trên 12 mốc ($0{,}5\dots 6\text{ s}$), `FDE@1/3/6 s`, tỉ lệ bỏ lỡ `miss_rate` ($\text{FDE@6 s} > 2\text{ m}$), `minFDE@6 s` và `brier-minFDE@6 s`.
- **Luật cảnh báo phanh khẩn cấp:** Phát cảnh báo khi có *bất kỳ* mode $m$ nào thỏa mãn đồng thời:
  1. Xác suất $p_m \ge p^*$ (ngưỡng quét `p* ∈ {0.05, 0.1, 0.2, 0.3, 0.5}`),
  2. Tâm xe ở mode đó đi vào hành lang làn ego trong $3\text{ s}$ tới,
  3. Thời gian tới va chạm $\text{TTC} = \text{gap} / v_{\text{ego}} < 3\text{ s}$ (loại xe vốn đã ở trong làn ego).
- **Hàm chi phí bất đối xứng:**
  $$\text{Cost} = 4 \times \text{Bỏ sót (Missed)} + 1 \times \text{Báo giả (False Alarm)}$$
  Bỏ sót một cú cắt làn nguy hiểm hơn báo nhầm gấp 4 lần! Nhưng nếu hạ $p^*$ quá thấp, nhiễu ước lượng $v_d$ ở các xe đi song song bình thường sẽ liên tục kích hoạt mode đổi làn vượt ngưỡng $p^*$, làm số báo giả bùng nổ.

---

## 4. Kết quả thực nghiệm B thực tế (trên MSSV `2A202603743`, `lag = 0,10 s`)

Từ [`src/av/results/B.csv`](../src/av/results/B.csv):

### 4.1. So sánh ba mô hình dự đoán (trung bình trên 4 seed mỗi split)

| Split | Mô hình | `ADE` (m) | `FDE@1s` (m) | `FDE@3s` (m) | `FDE@6s` (m) | `Miss` (`>2 m`) | `minFDE@6s` (m) | `brier-minFDE` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tuning | `cv` | 1,2818 | 0,6126 | 1,1831 | 2,1593 | 0,3269 | 2,1593 | 2,1593 |
| tuning | `ctrv` | 2,4072 | 0,6842 | 1,9942 | 4,9587 | 0,6000 | 4,9587 | 4,9587 |
| **tuning** | **`multi`** | **0,7279** | **0,3857** | **0,6727** | **1,1877** | **0,1837** | **0,7812** | **0,9284** |
| eval | `cv` | 1,5020 | 0,7196 | 1,3844 | 2,5273 | 0,3713 | 2,5273 | 2,5273 |
| eval | `ctrv` | 2,5627 | 0,7911 | 2,1599 | 5,1490 | 0,6099 | 5,1490 | 5,1490 |
| **eval** | **`multi`** | **0,8491** | **0,4816** | **0,7997** | **1,3248** | **0,2215** | **0,8523** | **1,0260** |

*(Trung vị `FDE@6s` của `multi` trên eval là `1,3262 m`, đạt chuẩn tốt dưới ngưỡng `1,775 m` của verifier.)*

### 4.2. Quét ngưỡng phanh $p^*$ của đa mode trên tuning (và eval tại $p^* = 0{,}10$)

| Split | $p^*$ | Cảnh báo đúng (`warned`) | Tổng báo giả (`FA`) | Chi phí TB (`4·Miss + FA`) | Thời gian báo trước TB (`lead`) |
|---|---:|---:|---:|---:|---:|
| tuning | 0,05 | 4 / 4 | 42 | 10,500 | 2,050 s |
| **tuning** | **0,10** | **4 / 4** | **16** | **4,000** | **0,300 s** |
| tuning | 0,20 | 3 / 4 | 13 | 4,250 | 0,267 s |
| tuning | 0,30 | 3 / 4 | 13 | 4,250 | 0,267 s |
| tuning | 0,50 | 1 / 4 | 12 | 6,000 | 0,250 s |
| **eval** | **0,10** | **3 / 4** | **17** | **5,250** | **0,317 s** |

### 4.3. Giải thích & Đối chiếu dự đoán
1. **Tại sao `ctrv` tệ hơn `cv` rất nhiều (`FDE@6s = 4,96 m` vs `2,16 m`)?**
   Ước lượng $\omega$ từ lịch sử vận tốc 1 giây của EKF rất nhạy với nhiễu đo ngang; chỉ cần một $\omega$ giả nhỏ cũng khiến quỹ đạo bẻ cong mạnh trong 6 s tiếp theo. Ngược lại `multi` đưa chuyển động vào đúng hình học làn đường (smoothstep bám tâm làn) nên giữ `FDE@6s` còn `1,19 m` (tuning) / `1,32 m` (eval).
2. **Ý nghĩa của `minFDE` vs `brier-minFDE` và độ hiệu chỉnh xác suất:**
   Trên tuning, `FDE@6s` của mode cao nhất là `1,1877 m`, nhưng `minFDE@6s` giảm xuống `0,7812 m` $\rightarrow$ chứng tỏ trong các tình huống xe bắt đầu chuyển làn, mode đổi làn đã nằm đúng quỹ đạo thật dù chưa phải mode có xác suất cao nhất. Phần chênh lệch `brier_min_fde - min_fde` $= 0{,}9284 - 0{,}7812 \approx 0{,}147$ (trên eval: $1{,}0260 - 0{,}8523 \approx 0{,}174$) phản ánh phạt bình phương $(1 - p_{\text{best}})^2$: xác suất viết tay với `prior = (0,8; 0,1; 0,1)` hơi bảo thủ khi xe mới chớm đổi làn.
3. **So sánh $p^* = 0{,}10$ (được chọn) với mốc $0{,}20$:**
   Tăng ngưỡng từ `0,10` lên `0,20` giúp giảm được 3 lần báo giả (`16 -> 13`), nhưng lại khiến 1/4 seed tuning bị bỏ sót cú cắt làn (phạt $+4$), đẩy chi phí trung bình từ `4,000` lên `4,250`. Ở chiều ngược lại, giảm xuống `0,05` cho `lead_mean = 2,05 s` nhưng báo giả vọt lên `42` lần (`cost = 10,500`). Chọn `p* = 0,10` đạt cân bằng tốt nhất theo hàm chi phí `4·Miss + FA`.
4. **Liên hệ giữa `ADE` và chi phí phanh:** `ADE` đo sai số quỹ đạo trung bình của *một* mode thắng cuộc trên toàn thời gian, không phản ánh hết chất lượng quyết định phanh; trong khi quyết định phanh lại phụ thuộc vào **xác suất đuôi** của các mode rủi ro ($p_m \ge p^*$) và thời điểm giao cắt làn trong 3 s tới.

