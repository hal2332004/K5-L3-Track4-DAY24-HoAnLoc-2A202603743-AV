# Lý thuyết Checkpoint 1 · EKF & Kiểm định nhất quán (TODO 1–3 · Nhánh AV)

> Tài liệu này giải thích toàn bộ nền tảng toán học, trực giác vật lý và lý do thiết kế code cho 3 nhóm TODO đầu tiên trong [`src/av/av_lab/solution.py`](../src/av/av_lab/solution.py).

---

## 1. Bức tranh lớn: Vòng lặp EKF trong bài toán theo dõi xe

Mỗi chiếc xe mục tiêu được biểu diễn bằng vector trạng thái 4 chiều trong hệ tọa độ thế giới:

$$x = \begin{bmatrix} p_x \\ p_y \\ v_x \\ v_y \end{bmatrix}$$

Kèm theo ma trận hiệp phương sai $P \in \mathbb{R}^{4\times 4}$ thể hiện **độ bất định** (bộ lọc "tự tin" hay "mơ hồ" đến đâu về vị trí và vận tốc hiện tại).

Bộ lọc Kalman mở rộng (**EKF – Extended Kalman Filter**) chạy theo vòng lặp 2 bước mỗi khi có thời gian trôi qua hoặc có số đo mới từ LiDAR / Radar / Camera:

1. **Predict (TODO 1):** Đẩy $(x, P)$ về phía trước $\Delta t$ giây bằng mô hình động học. Độ bất định $P$ **tăng lên** vì ta không biết chắc xe kia có tăng tốc hay đánh lái không.
2. **Update (TODO 2):** Khi có phép đo $z$, đối chiếu với phép đo dự đoán $\hat{z} = h(x)$, tính sai lệch (innovation) $\nu = z - \hat{z}$, rồi kéo trạng thái về gần thực tế hơn. Độ bất định $P$ **giảm xuống**.
3. **Health Check (TODO 3):** Kiểm tra xem độ bất định lý thuyết mà EKF tự tính ($S$) có khớp với sai số thực tế ($\nu$) hay không, và phần dư có còn "trắng" không.

---

## 2. TODO 1 — Mô hình vận tốc không đổi (CV) & Nhiễu quá trình

### 2.1. Ma trận chuyển trạng thái $F$ (`cv_transition`)

Giả sử trong khoảng $\Delta t$ rất ngắn (vài chục mili-giây), vận tốc $(v_x, v_y)$ gần như không đổi (**Constant Velocity – CV**):

$$\begin{aligned}
p_x(t + \Delta t) &= p_x(t) + v_x(t)\,\Delta t \\
p_y(t + \Delta t) &= p_y(t) + v_y(t)\,\Delta t \\
v_x(t + \Delta t) &= v_x(t) \\
v_y(t + \Delta t) &= v_y(t)
\end{aligned}$$

Viết dưới dạng ma trận $x_{k+1} = F x_k$:

$$F(\Delta t) = \begin{bmatrix}
1 & 0 & \Delta t & 0 \\
0 & 1 & 0 & \Delta t \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1
\end{bmatrix}$$

Khi dự đoán hiệp phương sai:

$$P_{k+1|k} = F P_{k|k} F^T + Q$$

### 2.2. Nhiễu quá trình $Q$ từ mô hình gia tốc trắng rời rạc (`process_noise`)

Xe ngoài thực tế không bao giờ đi đều tuyệt đối — tài xế luôn có thể nhấn ga, rà phanh hoặc lắc nhẹ vô-lăng. Ta mô hình hóa phần "chưa biết" đó như một gia tốc ngẫu nhiên $(a_x, a_y)$ giữ không đổi trong khoảng $\Delta t$, độc lập giữa trục $x$ và trục $y$, với phương sai $q = \sigma_a^2$.

Trên một trục (ví dụ trục $x$), ảnh hưởng của gia tốc $a_x \sim \mathcal{N}(0, \sigma_a^2)$ lên trạng thái $[p_x, v_x]^T$ là:

$$\Delta x_{\text{nhiễu}} = \underbrace{\begin{bmatrix} \frac{1}{2}\Delta t^2 \\ \Delta t \end{bmatrix}}_{G} a_x$$

Do đó ma trận hiệp phương sai nhiễu trên một trục là:

$$Q_{1\text{D}} = \mathbb{E}[(G a_x)(G a_x)^T] = G q G^T = q \begin{bmatrix}
\frac{\Delta t^4}{4} & \frac{\Delta t^3}{2} \\
\frac{\Delta t^3}{2} & \Delta t^2
\end{bmatrix}$$

Vì trục $x$ và $y$ độc lập, khi ghép về vector $[p_x, p_y, v_x, v_y]^T$, ta đặt khối $Q_{1\text{D}}$ vào các cặp chỉ số `(0, 2)` và `(1, 3)`, còn các phần tử chéo giữa $x$ và $y$ bằng $0$.

> **Tính chất bắt buộc của $Q$:** Ma trận $Q = G q G^T$ luôn **đối xứng** ($Q = Q^T$) và **nửa xác định dương** (Positive Semidefinite — mọi trị riêng $\ge 0$). Nếu không, hiệp phương sai $P$ sẽ mất ý nghĩa hình học (phương sai âm!).

---

## 3. TODO 2 — Mô hình đo cực, Jacobian & Cập nhật Joseph

### 3.1. Tại sao cần mô hình phi tuyến `h_polar`?

LiDAR cho tọa độ Descartes $(x, y)$ nên tuyến tính theo $x_{\text{state}}$. Ngược lại, **Radar** và **Camera** gắn trên xe ego ở tư thế $(e_x, e_y, e_{\text{yaw}}, e_{vx}, e_{vy})$ lại đo trong hệ **tọa độ cực tương đối**:

Đặt vị trí và vận tốc tương đối của mục tiêu so với ego:

$$\Delta x = p_x - e_x, \quad \Delta y = p_y - e_y, \quad \Delta v_x = v_x - e_{vx}, \quad \Delta v_y = v_y - e_{vy}$$

1. **Khoảng cách (Range):**
   $$r = \sqrt{\Delta x^2 + \Delta y^2}$$
2. **Góc phương vị (Bearing) trong hệ quy chiếu xe ego:**
   $$\theta = \operatorname{wrap}\big(\operatorname{atan2}(\Delta y, \Delta x) - e_{\text{yaw}}\big) \in [-\pi, \pi)$$
3. **Vận tốc xuyên tâm (Range rate – riêng Radar, $m=3$):** là hình chiếu của vector vận tốc tương đối lên tia ngắm đơn vị $\hat{u} = \left(\frac{\Delta x}{r}, \frac{\Delta y}{r}\right)$:
   $$\dot{r} = \frac{\Delta x\,\Delta v_x + \Delta y\,\Delta v_y}{r}$$

> **Gói góc (`wrap_angle`):** Nếu mục tiêu ở góc $+179^\circ$ ($+\pi - 0{,}01$) còn dự đoán ở $-179^\circ$ ($-\pi + 0{,}01$), phép trừ thông thường $z - \hat{z}$ ra gần $+2\pi$ thay vì $+0{,}02\text{ rad}$! Bộ lọc không gói góc sẽ tưởng mục tiêu nhảy vọt sang hướng ngược lại và làm hỏng quỹ đạo ngay lập tức.

### 3.2. Jacobian giải tích $H = \frac{\partial h}{\partial x}$ (`H_polar`)

Vì $h(x)$ phi tuyến, EKF xấp xỉ tuyến tính cục bộ quanh điểm dự đoán bằng đạo hàm riêng bậc 1 (ma trận Jacobian $H \in \mathbb{R}^{m \times 4}$):

- **Hàng 0 ($r$):**
  $$\frac{\partial r}{\partial p_x} = \frac{\Delta x}{r}, \quad \frac{\partial r}{\partial p_y} = \frac{\Delta y}{r}, \quad \frac{\partial r}{\partial v_x} = 0, \quad \frac{\partial r}{\partial v_y} = 0$$

- **Hàng 1 ($\theta$):** Nhớ công thức $\frac{d}{du}\arctan(u) = \frac{1}{1+u^2}$ với $u = \frac{\Delta y}{\Delta x}$:
  $$\frac{\partial \theta}{\partial p_x} = -\frac{\Delta y}{r^2}, \quad \frac{\partial \theta}{\partial p_y} = \frac{\Delta x}{r^2}, \quad \frac{\partial \theta}{\partial v_x} = 0, \quad \frac{\partial \theta}{\partial v_y} = 0$$

- **Hàng 2 ($\dot{r} = \frac{\Delta x\,\Delta v_x + \Delta y\,\Delta v_y}{r}$):** Dùng quy tắc đạo hàm thương $\left(\frac{u}{r}\right)' = \frac{u' r - u r'}{r^2}$ với $r^2 = \Delta x^2 + \Delta y^2$:
  $$\frac{\partial \dot{r}}{\partial p_x} = \frac{\Delta v_x (\Delta x^2 + \Delta y^2) - \Delta x(\Delta x\,\Delta v_x + \Delta y\,\Delta v_y)}{r^3} = \frac{\Delta y(\Delta y\,\Delta v_x - \Delta x\,\Delta v_y)}{r^3}$$
  $$\frac{\partial \dot{r}}{\partial p_y} = \frac{\Delta x(\Delta x\,\Delta v_y - \Delta y\,\Delta v_x)}{r^3}$$
  $$\frac{\partial \dot{r}}{\partial v_x} = \frac{\Delta x}{r}, \quad \frac{\partial \dot{r}}{\partial v_y} = \frac{\Delta y}{r}$$

*Kiểm tra trực giác:* $\dot{r}$ chỉ thay đổi theo $p_x, p_y$ khi tia ngắm xoay (tức thành phần vận tốc vuông góc tia ngắm $\Delta y\,\Delta v_x - \Delta x\,\Delta v_y \ne 0$). Khi mục tiêu đi thẳng dọc theo tia ngắm, xoay nhẹ vị trí ngang không làm thay đổi ngay lập tức $\dot{r}$, phù hợp với công thức trên!

### 3.3. Cập nhật EKF dạng Joseph (`joseph_update`)

Các bước cập nhật chuẩn:
1. **Innovation (sai số dự đoán phép đo):**
   $$\nu = z - \hat{z} \quad (\text{gói góc tại } \text{angle\_index})$$
2. **Hiệp phương sai của innovation:**
   $$S = H P H^T + R$$
   $S$ chính là tổng bất định dự đoán của phép đo (bất định từ trạng thái chiếu qua $H$ + nhiễu đo của cảm biến $R$).
3. **Kalman Gain:**
   $$K = P H^T S^{-1}$$
   *Lưu ý code:* Thay vì tính nghịch đảo `np.linalg.inv(S)`, ta giải hệ tuyến tính $S^T K^T = (P H^T)^T$ bằng `np.linalg.solve` để chính xác và ổn định số hơn.
4. **Cập nhật trạng thái:**
   $$x_{\text{new}} = x + K \nu$$
5. **Cập nhật hiệp phương sai dạng Joseph:**
   $$P_{\text{new}} = (I - KH) P (I - KH)^T + K R K^T$$

> **Tại sao dùng công thức Joseph thay vì $P_{\text{new}} = (I - KH)P$?**
> Về mặt đại số lý thuyết, hai công thức cho kết quả **y hệt nhau** khi $K = P H^T S^{-1}$. Nhưng trên máy tính dấu phẩy động:
> - Công thức ngắn $(I - KH)P$ là phép trừ hai ma trận, dễ bị mất đối xứng hoặc tạo trị riêng âm nhỏ do sai số làm tròn, khiến bộ lọc "nổ" sau nhiều bước.
> - Công thức Joseph là **tổng của hai dạng toàn phương đối xứng nửa xác định dương** ($A P A^T + K R K^T$), nên $P_{\text{new}}$ luôn được bảo toàn tính đối xứng và xác định dương.

---

## 4. TODO 3 — Kiểm định nhất quán bộ lọc (NIS & Whiteness)

Làm sao biết EKF đang hoạt động đúng, chứ không phải "ảo tưởng tự tin" (hiệp phương sai $P$ quá nhỏ so với sai số thật) hay có cảm biến bị hỏng? Ta dựa vào **chuỗi innovation $\nu_k$** (vì ngoài đời thực ta không có ground truth để tính sai số trạng thái, chỉ có phép đo!).

### 4.1. Thống kê NIS (`nis_statistic`)

**NIS (Normalized Innovation Squared)** là khoảng cách Mahalanobis bình phương của innovation:

$$\text{NIS} = \nu^T S^{-1} \nu$$

- **Ý nghĩa:** Nếu mô hình $F, Q, h, R$ đều chuẩn và không có lỗi cảm biến, thì $\nu \sim \mathcal{N}(0, S)$. Khi chuẩn hóa bởi $S$, đại lượng vô hướng $\nu^T S^{-1} \nu$ tuân theo phân phối **Chi-bình phương với $m$ bậc tự do**: $\chi^2(\text{dof} = m)$ (ví dụ Camera $m=2$, Radar $m=3$).
- **Mẹo tính trong code:** Giải $S y = \nu$ bằng `np.linalg.solve(S, nu)` rồi lấy $\nu^T y$, tránh tính `inv(S)`.

### 4.2. Kiểm định phân phối NIS (`nis_consistency`)

Với chuỗi nhiều mẫu NIS qua thời gian:
- Kỳ vọng lý thuyết của biến $\chi^2(\text{dof})$ đúng bằng $\text{dof}$, do đó:
  $$\mathbb{E}\left[\frac{\text{NIS}}{\text{dof}}\right] = 1$$
  - Nếu `mean_per_dof` $\gg 1$: bộ lọc **quá tự tin** ($P$ hoặc $R$ quá nhỏ) hoặc cảm biến bị **bias / trễ** làm $\nu$ phình to.
  - Nếu `mean_per_dof` $\ll 1$: bộ lọc **quá bi quan** ($Q$ hoặc $R$ chỉnh quá lớn) — *hoặc trong tracking thực tế: hiện tượng gating $\chi^2$ cắt mất các mẫu đuôi phân phối!* (Đây chính là một câu hỏi bảo vệ miệng mẫu trong [`src/av/RUBRIC.md`](../src/av/RUBRIC.md)).
- Biên hai phía mức ý nghĩa $\alpha = 0{,}05$: lấy phân vị $\text{lo} = \chi^2_{\text{ppf}}(0{,}025, \text{dof})$ và $\text{hi} = \chi^2_{\text{ppf}}(0{,}975, \text{dof})$. Với một bộ lọc nhất quán, tỉ lệ mẫu rơi trong $[\text{lo}, \text{hi}]$ (`frac_inside`) sẽ xấp xỉ $1 - \alpha = 95\%$.

### 4.3. Kiểm tra độ trắng của innovation (`innovation_whiteness`)

Thống kê NIS chỉ kiểm tra **độ lớn** tại từng thời điểm, chưa kiểm tra xem các sai số liên tiếp có **tương quan với nhau theo thời gian** hay không.

Ví dụ: nếu cảm biến bị lệch $+0{,}5\text{ m}$ (bias) hoặc trễ thời gian (latency), innovation $\nu_t$ sẽ liên tục cùng dấu dương hoặc cùng dấu âm qua nhiều bước liên tiếp — tức là không còn "trắng".

Với chuỗi sai lệch chuẩn hóa một chiều (đã trừ trung bình: $e_t \leftarrow e_t - \bar{e}$), tự tương quan mẫu tại độ trễ $k \in \{1, \dots, \text{max\_lag}\}$ là:

$$\rho[k] = \frac{\sum_{t=1}^{N-k} e_t\,e_{t+k}}{\sum_{t=1}^{N} e_t^2}$$

- Với chuỗi nhiễu trắng độ dài $N$, sai số chuẩn của $\rho[k]$ xấp xỉ $1/\sqrt{N}$, nên khoảng tin cậy 95% là:
  $$|\rho[k]| \le \frac{1{,}96}{\sqrt{N}}$$
- Theo quy ước của bài, nếu có ít nhất $\lceil 0{,}2 \cdot \text{max\_lag} \rceil$ (tức $\ge 4$ trên 20 lag) vượt ra ngoài biên này $\rightarrow$ innovation **không trắng** (`white = False`), dấu hiệu mạnh cho thấy mô hình thiếu động học (ví dụ xe đang rẽ mà dùng CV) hoặc cảm biến đang gặp lỗi hệ thống (bias/latency).
