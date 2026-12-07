"""[MỚI 2026-12-01] Các bộ lọc làm mượt theo thời gian: phép quay (khớp SMPL) và vị trí.

Phép quay lọc dạng quaternion, cả 4 thành phần cùng lúc (không lọc từng góc Euler riêng lẻ: lần trước ở COMETH lọc
từng DOF làm hỏng sự bù trừ giữa các khớp). Quaternion q và -q là cùng một phép quay, nên trước khi lọc phải đổi dấu
cho liên tục theo thời gian (make_continuous), nếu không bộ lọc sẽ "trung bình" q với -q ra phép quay sai.

Hai bước cho mỗi khớp:
1. Đột biến (spike): frame lệch hơn spike_deg so với trung vị cửa sổ 5 frame -> bỏ, nội suy SLERP từ hai bên.
   Bắt được đột biến 1–2 frame (khuỷu tay WHAM nhảy rồi về).
2. Lọc thông thấp Butterworth bậc 2 hai chiều (filtfilt: không trễ pha) trên 4 thành phần, rồi chuẩn hoá lại.

Vị trí khung chậu (hệ camera) lọc theo (u = x/z, v = y/z, log z): u, v là vị trí trên ảnh (WHAM khá chính xác),
log z là độ sâu (WHAM rung mạnh, vì độ sâu chỉ suy được từ kích thước người). Lọc độ sâu mạnh hơn thì mesh không
"phình / co" nhưng vẫn nằm đúng chỗ trên ảnh.
"""
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as R, Slerp


def make_continuous(q):
    """Đổi dấu quaternion (N, 4) cho liên tục: dot(q_t, q_{t-1}) >= 0. Trả mảng mới."""
    q = q.copy()
    for t in range(1, len(q)):
        if np.dot(q[t], q[t - 1]) < 0:
            q[t] = -q[t]
    return q


def quat_angle_deg(q1, q2):
    """Góc (°) giữa hai phép quay, quaternion đơn vị (..., 4)."""
    d = np.abs(np.sum(q1 * q2, -1)).clip(0, 1)
    return np.degrees(2 * np.arccos(d))


def spike_mask(q, spike_deg=20.0, win=5):
    """Frame đột biến của một khớp. q (N, 4) đã liên tục.

    Tham chiếu = trung vị từng thành phần trong cửa sổ `win` frame (chuẩn hoá lại). Frame lệch tham chiếu
    > spike_deg là đột biến. Trả (mask (N,) bool, lệch (N,) °).
    """
    n = len(q)
    h = win // 2
    ref = np.empty_like(q)
    for t in range(n):
        a, b = max(0, t - h), min(n, t + h + 1)
        ref[t] = np.median(q[a:b], 0)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    dev = quat_angle_deg(q, ref)
    return dev > spike_deg, dev


def fill_slerp(q, bad):
    """Thay các frame `bad` bằng SLERP giữa hai frame tốt gần nhất (ở mép thì lấy frame tốt gần nhất)."""
    good = np.flatnonzero(~bad)
    if bad.sum() == 0 or len(good) < 2:
        return q.copy()
    t = np.arange(len(q))
    tt = np.clip(t, good[0], good[-1]).astype(float)
    out = Slerp(good, R.from_quat(q[good]))(tt).as_quat()
    out[~bad] = q[~bad]
    return make_continuous(out)


def lowpass(x, cutoff_hz, fps, order=2):
    """Butterworth hai chiều theo trục 0. Track quá ngắn (<= 3 * bậc lọc * 2 frame) thì trả nguyên."""
    if cutoff_hz is None or cutoff_hz <= 0 or cutoff_hz >= fps / 2:
        return x.copy()
    b, a = butter(order, cutoff_hz / (fps / 2))
    if len(x) <= 3 * max(len(a), len(b)):
        return x.copy()
    return filtfilt(b, a, x, axis=0)


def smooth_rotations(rotvec, fps, cutoff_hz=6.0, spike_deg=20.0):
    """Làm mượt chuỗi phép quay của nhiều khớp.

    rotvec (N, K, 3) axis-angle. Trả (rotvec mới (N, K, 3), spike (N, K) bool frame đã thay, đổi (N, K) ° so với cũ).
    """
    n, k, _ = rotvec.shape
    out = np.empty_like(rotvec)
    spikes = np.zeros((n, k), bool)
    change = np.zeros((n, k))
    for j in range(k):
        q0 = make_continuous(R.from_rotvec(rotvec[:, j]).as_quat())
        bad, _ = spike_mask(q0, spike_deg) if spike_deg else (np.zeros(n, bool), None)
        q = fill_slerp(q0, bad)
        q = lowpass(q, cutoff_hz, fps)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        out[:, j] = R.from_quat(q).as_rotvec()
        spikes[:, j] = bad
        change[:, j] = quat_angle_deg(q, q0)
    return out, spikes, change


def smooth_position(p, fps, cutoff_hz=6.0, cutoff_depth_hz=2.0):
    """Làm mượt vị trí (N, 3) hệ camera theo (x/z, y/z, log z). Độ sâu lọc riêng với cutoff_depth_hz."""
    z = p[:, 2]
    u, v, lz = p[:, 0] / z, p[:, 1] / z, np.log(z)
    u, v = lowpass(np.stack([u, v], 1), cutoff_hz, fps).T
    lz = lowpass(lz, cutoff_depth_hz, fps)
    z = np.exp(lz)
    return np.stack([u * z, v * z, z], 1)
