"""Day 24 · Nhánh AV · Phần bạn tự viết (TODO 1–8 và BONUS).

Mỗi TODO nằm giữa hai dòng ``# BEGIN TODO n`` / ``# END TODO n``. Chỉ sửa phần thân giữa hai dòng
đó; chữ ký hàm, docstring và tên hàm giữ nguyên vì ``scaffold.py``, ``experiments.py`` và bộ test gọi
đúng các tên này.

Quy ước dùng chung:

* trạng thái mục tiêu ``x4 = [x, y, vx, vy]`` trong hệ toạ độ thế giới (mô hình vận tốc không đổi, CV);
* tư thế xe ego ``ego = (ex, ey, eyaw, evx, evy)`` (vị trí, hướng, vận tốc trong hệ thế giới);
* radar đo ``[r, bearing, range_rate]``, camera đo ``[r, bearing]``; bearing đo so với hướng xe ego,
  dương ngược chiều kim đồng hồ, luôn gói về ``[-pi, pi)``;
* dự đoán quỹ đạo cho 12 thời điểm 0.5, 1.0, …, 6.0 s (``HORIZONS``).

Chỉ dùng NumPy (và các hàm tiện ích có sẵn trong ``avsim``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from avsim.assign import hungarian_numpy
from avsim.metrics import chi2_ppf

__all__ = [
    "HORIZONS", "wrap_angle",
    "cv_transition", "process_noise",
    "h_polar", "H_polar", "joseph_update",
    "nis_statistic", "nis_consistency", "innovation_whiteness",
    "gate_and_associate",
    "estimate_time_offset",
    "predict_cv", "estimate_turn_rate", "predict_ctrv",
    "predict_multimodal", "brier_min_fde",
    "diagnose",
    "ci_fuse", "oosm_reprocess", "cusum",
]

HORIZONS = np.arange(1, 13) * 0.5  # 0.5 … 6.0 s


def wrap_angle(a):
    """Gói góc (rad) về ``[-pi, pi)``; nhận số hoặc mảng."""
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


# =============================================================================== TODO 1
def cv_transition(dt: float) -> np.ndarray:
    """Ma trận chuyển trạng thái F (4×4) của mô hình vận tốc không đổi sau bước ``dt`` giây.

    ``x_{k+1} = F x_k`` với ``x = [x, y, vx, vy]``.
    """
    # BEGIN TODO 1
    dt = float(dt)
    return np.array([
        [1.0, 0.0, dt,  0.0],
        [0.0, 1.0, 0.0, dt],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)
    # END TODO 1


def process_noise(dt: float, sigma_a: float) -> np.ndarray:
    """Nhiễu quá trình Q (4×4) của mô hình gia tốc trắng rời rạc.

    Gia tốc là nhiễu trắng độ lệch chuẩn ``sigma_a`` (m/s²) trên mỗi trục, giữ không đổi trong bước
    ``dt``. Với ``q = sigma_a²``: khối vị trí ``q dt⁴/4``, khối chéo vị trí–vận tốc ``q dt³/2``,
    khối vận tốc ``q dt²``; hai trục x, y độc lập. Q phải đối xứng và nửa xác định dương.
    """
    # BEGIN TODO 1
    dt = float(dt)
    q = float(sigma_a) ** 2
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2
    p_pos = q * dt4 / 4.0
    p_cross = q * dt3 / 2.0
    p_vel = q * dt2
    return np.array([
        [p_pos,   0.0,     p_cross, 0.0],
        [0.0,     p_pos,   0.0,     p_cross],
        [p_cross, 0.0,     p_vel,   0.0],
        [0.0,     p_cross, 0.0,     p_vel],
    ], dtype=float)
    # END TODO 1


# =============================================================================== TODO 2
def h_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Phép đo dự đoán của radar (``m = 3``) hoặc camera (``m = 2``) cho trạng thái ``x4``.

    Returns:
        ``[r, bearing, range_rate][:m]`` với ``r`` khoảng cách ego–mục tiêu, ``bearing`` góc nhìn so với
        hướng xe ego (đã gói về ``[-pi, pi)``), ``range_rate`` vận tốc tương đối chiếu lên đường ngắm.
    """
    # BEGIN TODO 2
    x, y, vx, vy = np.asarray(x4, dtype=float)
    ex, ey, eyaw, evx, evy = ego
    dx = x - ex
    dy = y - ey
    r = math.hypot(dx, dy)
    bearing = float(wrap_angle(math.atan2(dy, dx) - eyaw))
    if m == 2:
        return np.array([r, bearing], dtype=float)
    dvx = vx - evx
    dvy = vy - evy
    r_safe = max(r, 1e-9)
    range_rate = (dx * dvx + dy * dvy) / r_safe
    return np.array([r, bearing, range_rate][:m], dtype=float)
    # END TODO 2


def H_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Jacobian ``∂h/∂x`` (m×4) của :func:`h_polar` tại ``x4`` (đạo hàm giải tích, không sai phân)."""
    # BEGIN TODO 2
    x, y, vx, vy = np.asarray(x4, dtype=float)
    ex, ey, _, evx, evy = ego
    dx = x - ex
    dy = y - ey
    r2 = max(dx * dx + dy * dy, 1e-12)
    r = math.sqrt(r2)
    H = np.zeros((3, 4), dtype=float)
    H[0, 0] = dx / r
    H[0, 1] = dy / r
    H[1, 0] = -dy / r2
    H[1, 1] = dx / r2
    if m >= 3:
        dvx = vx - evx
        dvy = vy - evy
        r3 = r * r2
        H[2, 0] = dy * (dy * dvx - dx * dvy) / r3
        H[2, 1] = dx * (dx * dvy - dy * dvx) / r3
        H[2, 2] = dx / r
        H[2, 3] = dy / r
    return H[:m]
    # END TODO 2


def joseph_update(x, P, z, z_hat, H, R, angle_index=1):
    """Một bước cập nhật EKF dạng Joseph.

    Args:
        x: Trạng thái trước cập nhật ``(n,)``.
        P: Hiệp phương sai trước cập nhật ``(n, n)``.
        z: Phép đo ``(m,)``.
        z_hat: Phép đo dự đoán ``h(x)`` ``(m,)``.
        H: Jacobian ``(m, n)``.
        R: Hiệp phương sai nhiễu đo ``(m, m)``.
        angle_index: Chỉ số thành phần góc trong phép đo cần gói về ``[-pi, pi)`` (``None`` nếu không có).

    Returns:
        ``(x_new, P_new, nu, S)``: trạng thái và hiệp phương sai sau cập nhật, innovation ``nu = z − z_hat``
        (đã gói góc) và hiệp phương sai innovation ``S = H P Hᵀ + R``. ``P_new`` phải đối xứng.
    """
    # BEGIN TODO 2
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    z_hat = np.asarray(z_hat, dtype=float)
    H = np.asarray(H, dtype=float)
    R = np.asarray(R, dtype=float)

    nu = z - z_hat
    if angle_index is not None:
        nu[angle_index] = float(wrap_angle(nu[angle_index]))

    S = H @ P @ H.T + R
    S = 0.5 * (S + S.T)
    K = np.linalg.solve(S.T, H @ P.T).T
    x_new = x + K @ nu
    I_KH = np.eye(len(x), dtype=float) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new, nu, S
    # END TODO 2


# =============================================================================== TODO 3
def nis_statistic(nu, S) -> float:
    """Normalised innovation squared ``nuᵀ S⁻¹ nu`` (giải hệ, không nghịch đảo ma trận)."""
    # BEGIN TODO 3
    nu = np.asarray(nu, dtype=float)
    S = np.asarray(S, dtype=float)
    return float(nu @ np.linalg.solve(S, nu))
    # END TODO 3


def nis_consistency(nis, dof: int, alpha: float = 0.05) -> dict:
    """Kiểm tra một chuỗi NIS có phù hợp phân phối χ²(``dof``) không.

    Returns:
        dict ``mean`` (trung bình NIS), ``mean_per_dof`` (= mean/dof, kỳ vọng ≈ 1), ``lo``/``hi`` (biên
        hai phía mức ``alpha`` cho MỘT giá trị NIS, ví dụ dof = 2: [0.051, 7.378]), ``frac_inside`` (tỉ lệ
        giá trị nằm trong ``[lo, hi]``, kỳ vọng ≈ 1 − alpha) và ``n``. Bỏ qua giá trị NaN.
    """
    # BEGIN TODO 3
    arr = np.asarray(nis, dtype=float)
    arr = arr[~np.isnan(arr)]
    lo = float(chi2_ppf(alpha / 2.0, dof))
    hi = float(chi2_ppf(1.0 - alpha / 2.0, dof))
    n = int(arr.size)
    if n == 0:
        return {"mean": float("nan"), "mean_per_dof": float("nan"), "lo": lo, "hi": hi, "frac_inside": float("nan"), "n": 0}
    mean = float(np.mean(arr))
    mean_per_dof = float(mean / dof)
    frac_inside = float(np.mean((arr >= lo) & (arr <= hi)))
    return {"mean": mean, "mean_per_dof": mean_per_dof, "lo": lo, "hi": hi, "frac_inside": frac_inside, "n": n}
    # END TODO 3


def innovation_whiteness(nu, max_lag: int = 20) -> dict:
    """Kiểm tra innovation (chuẩn hoá, một chiều, theo thứ tự thời gian của MỘT track) có trắng không.

    Tự tương quan mẫu chuẩn hoá ``rho[k] = Σ e_t e_{t+k} / Σ e_t²`` (sau khi trừ trung bình) cho
    ``k = 1..max_lag``; với chuỗi trắng dài ``N``, mỗi ``rho[k]`` nằm trong ``±1.96/√N`` với xác suất ≈ 95 %.

    Returns:
        dict ``rho (max_lag,)``, ``bound``, ``n_outside`` (số lag vượt biên), ``white`` (``False`` khi
        ``n_outside >= 4`` trên 20 lag; tổng quát: ``n_outside >= ceil(0.2 · max_lag)``).
    """
    # BEGIN TODO 3
    e = np.asarray(nu, dtype=float).ravel()
    e = e[~np.isnan(e)]
    n = int(e.size)
    rho = np.zeros(max_lag, dtype=float)
    if n == 0:
        return {"rho": rho, "bound": 0.0, "n_outside": 0, "white": True}
    e = e - np.mean(e)
    denom = float(np.dot(e, e))
    if denom > 0.0:
        for k in range(1, min(max_lag, n - 1) + 1):
            rho[k - 1] = float(np.dot(e[:-k], e[k:]) / denom)
    bound = 1.96 / math.sqrt(n)
    n_outside = int(np.sum(np.abs(rho) > bound))
    white = bool(n_outside < math.ceil(0.2 * max_lag))
    return {"rho": rho, "bound": float(bound), "n_outside": n_outside, "white": white}
    # END TODO 3


# =============================================================================== TODO 4
def gate_and_associate(cost, gate: float):
    """Gating χ² rồi ghép tối ưu (Hungarian) giữa track và phép đo.

    Args:
        cost: ``(n_tracks, n_meas)`` khoảng cách Mahalanobis bình phương (có thể chứa ``inf``).
        gate: Ngưỡng chấp nhận, ví dụ ``chi2_ppf(0.99, m)`` (9.21 với m = 2, 11.34 với m = 3).

    Returns:
        ``(pairs, unmatched_tracks, unmatched_meas)``: ``pairs`` là list ``(i_track, j_meas)``, chỉ gồm cặp
        có ``cost <= gate``; một cặp bị loại vì gate thì cả hai phía đều thành "chưa ghép". Ma trận có thể
        không vuông hoặc rỗng. Dùng ``avsim.assign.hungarian_numpy`` (không cần SciPy).
    """
    # BEGIN TODO 4
    c = np.asarray(cost, dtype=float)
    n_tracks, n_meas = c.shape
    if n_tracks == 0 or n_meas == 0:
        return [], list(range(n_tracks)), list(range(n_meas))

    valid = np.isfinite(c) & (c <= gate)
    if not np.any(valid):
        return [], list(range(n_tracks)), list(range(n_meas))

    max_valid = float(np.max(c[valid]))
    big = max_valid + max(float(gate) if np.isfinite(gate) else max_valid, 1.0) * 1e6 + 1e6
    c_work = np.where(valid, c, big)
    rows, cols = hungarian_numpy(c_work)

    pairs = []
    matched_t = set()
    matched_m = set()
    for i, j in zip(rows, cols):
        i_int, j_int = int(i), int(j)
        if valid[i_int, j_int]:
            pairs.append((i_int, j_int))
            matched_t.add(i_int)
            matched_m.add(j_int)

    unmatched_tracks = [i for i in range(n_tracks) if i not in matched_t]
    unmatched_meas = [j for j in range(n_meas) if j not in matched_m]
    return pairs, unmatched_tracks, unmatched_meas
    # END TODO 4


# =============================================================================== TODO 5
def estimate_time_offset(run, taus=None) -> dict:
    """Ước lượng độ trễ thêm ``tau`` (s) của một cảm biến bằng cách quét NIS.

    Args:
        run: Hàm ``run(tau) -> array`` trả về các giá trị NIS/dof của cảm biến cần kiểm tra (được giám sát
            thụ động, không kéo track) sau khi đã trừ ``tau`` khỏi time stamp của nó. ``scaffold.nis_scan_runner``
            tạo sẵn hàm này từ dữ liệu.
        taus: Các giá trị thử (s); mặc định 0, 0.05, …, 0.6.

    Returns:
        dict ``tau`` (ước lượng), ``taus`` và ``score`` (thống kê đã dùng cho từng ``tau``).

    Ý tưởng: dữ liệu cũ nhưng mang time stamp hiện tại làm mục tiêu trông như ở vị trí cũ, nên NIS lớn;
    trừ đúng ``tau`` thì innovation nhỏ nhất. Chọn ``tau`` cực tiểu hoá thống kê, rồi tinh chỉnh bằng
    parabol qua ba điểm quanh cực tiểu.
    """
    # BEGIN TODO 5
    taus_arr = np.arange(13, dtype=float) * 0.05 if taus is None else np.asarray(taus, dtype=float)
    scores = np.empty(len(taus_arr), dtype=float)
    for idx, tau in enumerate(taus_arr):
        vals = np.asarray(run(float(tau)), dtype=float)
        vals = vals[np.isfinite(vals)]
        scores[idx] = float(np.mean(vals)) if vals.size else float("inf")

    i = int(np.argmin(scores))
    tau_est = float(taus_arr[i])
    if 0 < i < len(taus_arr) - 1 and np.all(np.isfinite(scores[i - 1 : i + 2])):
        x1, x2, x3 = float(taus_arr[i - 1]), float(taus_arr[i]), float(taus_arr[i + 1])
        y1, y2, y3 = float(scores[i - 1]), float(scores[i]), float(scores[i + 1])
        # Độ cong dương (parabol ngửa lên) quanh cực tiểu
        denom = (x2 - x1) * (y2 - y3) - (x2 - x3) * (y2 - y1)
        if denom < -1e-15:
            num = ((x2 - x1) ** 2) * (y2 - y3) - ((x2 - x3) ** 2) * (y2 - y1)
            tau_cand = x2 - 0.5 * num / denom
            if x1 <= tau_cand <= x3:
                tau_est = float(tau_cand)

    return {"tau": tau_est, "taus": taus_arr, "score": scores}
    # END TODO 5


# =============================================================================== TODO 6
def predict_cv(x4, times=HORIZONS) -> np.ndarray:
    """Dự đoán vận tốc không đổi: vị trí ``(H, 2)`` tại các thời điểm ``times``."""
    # BEGIN TODO 6
    x, y, vx, vy = np.asarray(x4, dtype=float)
    t = np.asarray(times, dtype=float)
    return np.stack([x + vx * t, y + vy * t], axis=-1)
    # END TODO 6


def estimate_turn_rate(vel_hist, dt: float, window: float = 1.0) -> float:
    """Tốc độ quay ω (rad/s) từ lịch sử vận tốc ``(n, 2)`` cách nhau ``dt`` giây.

    Lấy thay đổi hướng (đã gói góc) giữa mẫu cuối và mẫu cách đó ``window`` giây, chia cho thời gian.
    Trả 0 khi lịch sử quá ngắn hoặc một trong hai tốc độ < 1 m/s (hướng không xác định).
    """
    # BEGIN TODO 6
    vel = np.asarray(vel_hist, dtype=float)
    steps = int(round(float(window) / float(dt)))
    if steps < 1 or len(vel) <= steps:
        return 0.0
    v_start = vel[-1 - steps]
    v_end = vel[-1]
    if math.hypot(v_start[0], v_start[1]) < 1.0 or math.hypot(v_end[0], v_end[1]) < 1.0:
        return 0.0
    ang1 = math.atan2(v_start[1], v_start[0])
    ang2 = math.atan2(v_end[1], v_end[0])
    return float(wrap_angle(ang2 - ang1)) / (steps * float(dt))
    # END TODO 6


def predict_ctrv(x4, omega: float, tau: float = 3.0, times=HORIZONS) -> np.ndarray:
    """Dự đoán tốc độ quay và vận tốc không đổi (CTRV), ω giảm dần với hằng số thời gian ``tau``.

    Hướng ``yaw(t) = yaw0 + ω·tau·(1 − e^{−t/tau})`` (``tau = inf`` là CTRV sách giáo khoa), tốc độ giữ
    nguyên; tích phân số bước 0.05 s (điểm giữa). Với ω = 0 kết quả trùng :func:`predict_cv`.

    Returns:
        ``(H, 2)`` vị trí.
    """
    # BEGIN TODO 6
    x, y, vx, vy = np.asarray(x4, dtype=float)
    t_arr = np.asarray(times, dtype=float)
    if omega == 0.0:
        return predict_cv(x4, t_arr)
    v = math.hypot(vx, vy)
    if v == 0.0:
        return np.tile(np.array([x, y], dtype=float), (len(t_arr), 1))
    yaw0 = math.atan2(vy, vx)

    def yaw_at(t_val: float) -> float:
        if math.isinf(tau):
            return yaw0 + omega * t_val
        return yaw0 + omega * tau * (1.0 - math.exp(-t_val / tau))

    order = np.argsort(t_arr, kind="stable")
    out = np.empty((len(t_arr), 2), dtype=float)
    px, py, t_cur = x, y, 0.0
    step_max = 0.05
    for idx in order:
        t_target = float(t_arr[idx])
        if t_target > t_cur:
            n_sub = max(1, int(math.ceil((t_target - t_cur) / step_max - 1e-12)))
            h = (t_target - t_cur) / n_sub
            for s in range(n_sub):
                ym = yaw_at(t_cur + (s + 0.5) * h)
                px += v * math.cos(ym) * h
                py += v * math.sin(ym) * h
            t_cur = t_target
        out[idx, 0] = px
        out[idx, 1] = py
    return out
    # END TODO 6


# =============================================================================== TODO 7
def predict_multimodal(x4, road, times=HORIZONS, t_change: float = 3.5, prior=(0.8, 0.1, 0.1),
                       v_lat: float = 0.6, sigma_vd: float = 0.4):
    """Ba mode bám làn: giữ làn, đổi sang làn trái, đổi sang làn phải.

    Chiếu ``x4`` lên đường (``road.project`` → ``s, d, ryaw``), tách vận tốc dọc ``vs`` và ngang ``vd``.
    Mỗi mode đi dọc đường với ``s + vs·t`` và dịch ngang theo đa thức bậc 5 (smoothstep
    ``u³(10 − 15u + 6u²)``, ``u = min(t/T, 1)``) từ ``d`` hiện tại tới tâm làn đích:

    * mode 0 giữ làn: tâm làn hiện tại, ``T = 2`` s;
    * mode 1 đổi trái (làn chỉ số lớn hơn, ``d`` dương hơn), ``T = t_change``;
    * mode 2 đổi phải, ``T = t_change``.

    Xác suất: ``prior`` nhân với hợp lý Gauss của ``vd`` (trung bình 0, ``+v_lat``, ``−v_lat``; độ lệch
    ``sigma_vd``), rồi chuẩn hoá. Làn không tồn tại có xác suất 0 (mode đó trùng mode giữ làn).

    Returns:
        ``(modes (3, H, 2), prob (3,))`` với ``prob.sum() == 1``.
    """
    # BEGIN TODO 7
    x, y, vx, vy = np.asarray(x4, dtype=float)
    t_arr = np.asarray(times, dtype=float)
    s0, d0, ryaw = road.project(x, y)
    c_r, s_r = math.cos(ryaw), math.sin(ryaw)
    vs = vx * c_r + vy * s_r
    vd = -vx * s_r + vy * c_r

    lane = int(road.lane_index(d0))
    s_traj = s0 + vs * t_arr

    def make_traj(target_lane: int, T: float) -> np.ndarray:
        d_target = float(road.lane_d(target_lane))
        u = np.clip(t_arr / T, 0.0, 1.0)
        smooth = (u ** 3) * (10.0 - 15.0 * u + 6.0 * u * u)
        d_traj = d0 + (d_target - d0) * smooth
        wx, wy, _ = road.to_xy(s_traj, d_traj)
        return np.stack([wx, wy], axis=-1)

    keep_traj = make_traj(lane, 2.0)
    has_left = (lane + 1) < road.lanes
    has_right = (lane - 1) >= 0
    left_traj = make_traj(lane + 1, t_change) if has_left else keep_traj.copy()
    right_traj = make_traj(lane - 1, t_change) if has_right else keep_traj.copy()
    modes = np.stack([keep_traj, left_traj, right_traj], axis=0)

    means = np.array([0.0, v_lat, -v_lat], dtype=float)
    likes = np.exp(-0.5 * ((vd - means) / sigma_vd) ** 2)
    prob = np.asarray(prior, dtype=float) * likes
    if not has_left:
        prob[1] = 0.0
    if not has_right:
        prob[2] = 0.0
    total = float(np.sum(prob))
    prob = prob / total if total > 0.0 else np.array([1.0, 0.0, 0.0], dtype=float)
    return modes, prob
    # END TODO 7


def brier_min_fde(modes, prob, gt) -> dict:
    """minFDE và brier-minFDE của một dự đoán đa mode.

    Args:
        modes: ``(M, H, 2)``.
        prob: ``(M,)`` xác suất các mode.
        gt: ``(H, 2)`` quỹ đạo thật.

    Returns:
        dict ``min_fde`` (sai số điểm cuối nhỏ nhất qua các mode), ``best`` (chỉ số mode đó) và
        ``brier_min_fde = min_fde + (1 − p_best)²``. Đổi xác suất thì brier đổi, minFDE không đổi.
    """
    # BEGIN TODO 7
    modes_arr = np.asarray(modes, dtype=float)
    prob_arr = np.asarray(prob, dtype=float)
    gt_arr = np.asarray(gt, dtype=float)
    fdes = np.linalg.norm(modes_arr[:, -1, :] - gt_arr[-1, :], axis=-1)
    best = int(np.argmin(fdes))
    min_fde = float(fdes[best])
    p_best = float(prob_arr[best])
    return {
        "min_fde": min_fde,
        "best": best,
        "brier_min_fde": float(min_fde + (1.0 - p_best) ** 2),
    }
    # END TODO 7


# =============================================================================== TODO 8
def diagnose(meas: dict, rows: dict) -> dict:
    """Tìm cảm biến lỗi, loại lỗi và thời điểm bắt đầu.

    Args:
        meas: Luồng đo (``t``, ``sensor`` …) từ ``Scenario.measurements()``.
        rows: Innovation "bỏ-một-cảm-biến" (leave-one-out) theo mã cảm biến 0/1/2, do
            ``scaffold.loo_innovations`` tạo: mỗi phần tử là dict ``t (n,)`` (đã sắp xếp), ``nu (n, m)``
            innovation thô, ``sd (n, m)`` độ lệch chuẩn dự đoán, ``g (n, m)`` đạo hàm theo thời gian của
            phép đo dự đoán (dữ liệu cũ ``tau`` giây ≈ ``z_hat + tau·g``), ``z_hat (n, m)``.

    Returns:
        dict ``sensor`` (``'lidar' | 'radar' | 'camera'``), ``type`` (``'bias' | 'latency' | 'dropout'``),
        ``onset`` (s), ``score`` (> 1 là có lỗi), ``code`` (0/1/2), ``estimate`` (bias: dict ``bias (3,)``
        + ``scale``; latency: ``tau`` giây; dropout: ``None``) và ``candidates`` (mọi giả thuyết vượt ngưỡng,
        điểm giảm dần).

    Gợi ý thuật toán:

    1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến;
    2. với từng cảm biến, chuẩn hoá ``nn = nu/sd`` và ``gn = g/sd``; với mỗi onset ứng viên ``i`` (dùng
       tổng tích luỹ ngược) tính thống kê GLR "bias" ``|Σ nn|²/n`` và "latency" ``(Σ gn·nn)²/Σ|gn|²``
       (chỉ khi ``tau = Σ gn·nn / Σ|gn|²`` nằm trong (0.1, 1) s); chia cho ngưỡng báo động giả để được
       ``score``; lấy giả thuyết điểm cao nhất.
    """
    # BEGIN TODO 8
    names = ("lidar", "radar", "camera")
    t_all = np.asarray(meas.get("t", []), dtype=float)
    s_all = np.asarray(meas.get("sensor", []), dtype=int)

    # Ngưỡng báo động giả GLR hiệu chỉnh theo số mẫu (~chi2 extreme-value)
    bias_thr = {2: 24.0, 3: 28.0}
    lat_thr = 22.0
    candidates = []

    # 1. Dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp
    for code, sname in enumerate(names):
        ts = np.sort(t_all[s_all == code])
        if ts.size >= 2:
            gaps = np.diff(ts)
            idx = np.nonzero(gaps > 1.0)[0]
            if idx.size > 0:
                max_gap = float(np.max(gaps[idx]))
                candidates.append({
                    "sensor": sname,
                    "type": "dropout",
                    "onset": float(ts[int(idx[0])]),
                    "score": max_gap,
                    "code": code,
                    "estimate": None,
                })

    # 2. GLR cho bias và latency dựa trên innovation leave-one-out
    for code, sname in enumerate(names):
        row = rows.get(code)
        if not row:
            continue
        t = np.asarray(row["t"], dtype=float)
        nu = np.asarray(row["nu"], dtype=float)
        sd = np.asarray(row["sd"], dtype=float)
        g = np.asarray(row["g"], dtype=float)
        z_hat = np.asarray(row["z_hat"], dtype=float)
        n_total = len(t)
        if n_total < 5:
            continue

        m = nu.shape[1]
        sd_safe = np.maximum(sd, 1e-6)
        nn = nu / sd_safe
        gn = g / sd_safe

        # Tổng tích lũy ngược từ cuối về đầu
        rev_nn = np.cumsum(nn[::-1], axis=0)[::-1]
        n_tail = np.arange(n_total, 0, -1, dtype=float)

        gn_nn = np.sum(gn * nn, axis=1)
        gn_sq = np.sum(gn * gn, axis=1)
        rev_gn_nn = np.cumsum(gn_nn[::-1])[::-1]
        rev_gn_sq = np.cumsum(gn_sq[::-1])[::-1]

        # Chỉ xét onset có ít nhất 5 mẫu phía sau để tránh nhiễu đầu/cuối
        valid_end = n_total - 4

        # 2a. Giả thuyết bias
        glr_bias = np.sum(rev_nn[:valid_end] ** 2, axis=1) / n_tail[:valid_end]
        i_bias = int(np.argmax(glr_bias))
        score_bias = float(glr_bias[i_bias]) / bias_thr.get(m, 28.0)
        if score_bias > 1.0:
            nu_seg = nu[i_bias:]
            zh_seg = z_hat[i_bias:]
            b_vec = np.zeros(3, dtype=float)
            b_vec[:m] = np.mean(nu_seg, axis=0)
            scale = 1.0
            if code != 0 and len(nu_seg) >= 5:
                r_hat = zh_seg[:, 0]
                r_meas = r_hat + nu_seg[:, 0]
                ok_r = r_hat > 1.0
                if np.sum(ok_r) >= 5:
                    mse_add = float(np.mean((nu_seg[ok_r, 0] - b_vec[0]) ** 2))
                    s_cand = float(np.median(r_meas[ok_r] / r_hat[ok_r]))
                    mse_mul = float(np.mean((r_meas[ok_r] - s_cand * r_hat[ok_r]) ** 2))
                    if mse_mul < 0.85 * mse_add:
                        scale = s_cand
                        b_vec[0] = 0.0
            candidates.append({
                "sensor": sname,
                "type": "bias",
                "onset": float(t[i_bias]),
                "score": score_bias,
                "code": code,
                "estimate": {"bias": b_vec, "scale": float(scale)},
            })

        # 2b. Giả thuyết latency
        denom = np.maximum(rev_gn_sq[:valid_end], 1e-12)
        taus = rev_gn_nn[:valid_end] / denom
        glr_lat = (rev_gn_nn[:valid_end] ** 2) / denom
        mask_lat = (rev_gn_sq[:valid_end] > 1e-6) & (taus > 0.1) & (taus < 0.75)
        if np.any(mask_lat):
            masked_scores = np.where(mask_lat, glr_lat, -1.0)
            i_lat = int(np.argmax(masked_scores))
            score_lat = float(glr_lat[i_lat]) / lat_thr
            if score_lat > 1.0:
                candidates.append({
                    "sensor": sname,
                    "type": "latency",
                    "onset": float(t[i_lat]),
                    "score": score_lat,
                    "code": code,
                    "estimate": float(taus[i_lat]),
                })

    candidates.sort(key=lambda c: c["score"], reverse=True)
    if not candidates:
        return {
            "sensor": None,
            "type": None,
            "onset": None,
            "score": 0.0,
            "code": None,
            "estimate": None,
            "candidates": [],
        }

    top = candidates[0]
    return {
        "sensor": top["sensor"],
        "type": top["type"],
        "onset": top["onset"],
        "score": top["score"],
        "code": top["code"],
        "estimate": top["estimate"],
        "candidates": candidates,
    }
    # END TODO 8


# =============================================================================== BONUS
def ci_fuse(xa, Pa, xb, Pb, n_grid: int = 101):
    """Covariance intersection (B1): hợp nhất hai ước lượng có tương quan chưa biết.

    ``P⁻¹ = ω Pa⁻¹ + (1 − ω) Pb⁻¹``, ``x = P (ω Pa⁻¹ xa + (1 − ω) Pb⁻¹ xb)``, chọn ``ω ∈ [0, 1]`` cực tiểu
    ``trace(P)`` (lưới ``n_grid`` điểm).

    Returns:
        ``(x, P, omega)``.
    """
    # BEGIN BONUS
    xa = np.asarray(xa, dtype=float)
    xb = np.asarray(xb, dtype=float)
    Pa_inv = np.linalg.inv(np.asarray(Pa, dtype=float))
    Pb_inv = np.linalg.inv(np.asarray(Pb, dtype=float))
    inf_a = Pa_inv @ xa
    inf_b = Pb_inv @ xb

    best_tr = float("inf")
    best_w = 0.5
    best_P = None
    for w in np.linspace(0.0, 1.0, int(n_grid)):
        P_inv = w * Pa_inv + (1.0 - w) * Pb_inv
        P_cand = np.linalg.inv(P_inv)
        tr = float(np.trace(P_cand))
        if tr < best_tr:
            best_tr = tr
            best_w = float(w)
            best_P = P_cand

    best_P = 0.5 * (best_P + best_P.T)
    x_fused = best_P @ (best_w * inf_a + (1.0 - best_w) * inf_b)
    return x_fused, best_P, best_w
    # END BONUS


def oosm_reprocess(history: list, scan: tuple):
    """Xử lý phép đo đến muộn (B2) bằng cách sắp xếp lại và chạy lại.

    Args:
        history: List các mục ``(t, sensor, z, ego, snapshot)`` đã xử lý, tăng dần theo ``t``;
            ``snapshot`` là bản sao tracker NGAY TRƯỚC khi xử lý mục đó.
        scan: ``(t, sensor, z, ego)`` của phép đo đến muộn (``t`` nhỏ hơn thời điểm hiện tại của tracker).

    Returns:
        ``(tracker, new_history)``: tracker sau khi đã chạy lại từ snapshot trước ``t`` với ``scan`` chèn
        đúng thứ tự, và lịch sử mới (snapshot được tạo lại cho các mục đã chạy lại). Dùng
        ``copy.deepcopy`` để sao tracker; mỗi mục chạy bằng ``tracker.predict(t)`` rồi
        ``tracker.update(sensor, t, z, ego)``.
    """
    # BEGIN BONUS
    t_late, s_late, z_late, ego_late = scan
    if not history or t_late >= history[-1][0] - 1e-12 or t_late < history[0][0] - 1e-12:
        raise ValueError("Thời điểm scan đến muộn không hợp lệ so với lịch sử tracker")

    idx = 0
    while idx < len(history) and history[idx][0] <= t_late:
        idx += 1

    tracker = copy.deepcopy(history[idx][4])
    new_history = list(history[:idx])
    to_replay = [(t_late, s_late, z_late, ego_late)] + [
        (h[0], h[1], h[2], h[3]) for h in history[idx:]
    ]
    for ti, si, zi, ei in to_replay:
        snap = copy.deepcopy(tracker)
        new_history.append((ti, si, zi, ei, snap))
        tracker.predict(ti)
        tracker.update(si, ti, zi, ei)
    return tracker, new_history
    # END BONUS


def cusum(s, nu: float = 1.5, h: float = 4.5):
    """CUSUM một phía (B3): ``g_k = max(0, g_{k-1} + s_k − nu)``, báo động khi ``g_k > h``.

    Args:
        s: Chuỗi thống kê (ví dụ NIS/dof theo thời gian).
        nu: Độ trôi cho phép (lớn hơn trung bình lúc bình thường, ≈ 1).
        h: Ngưỡng báo động (≈ 4–5).

    Returns:
        ``(g (n,), alarm_index)``; ``alarm_index`` là ``None`` nếu không báo động.
    """
    # BEGIN BONUS
    arr = np.asarray(s, dtype=float)
    g = np.zeros(len(arr), dtype=float)
    gk = 0.0
    alarm_index = None
    for k, sk in enumerate(arr):
        gk = max(0.0, gk + float(sk) - float(nu))
        g[k] = gk
        if alarm_index is None and gk > h:
            alarm_index = k
    return g, alarm_index
    # END BONUS
