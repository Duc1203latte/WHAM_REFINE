"""Các dấu hiệu "nhìn camera hay quay lưng" và cách chia đoạn để bỏ phiếu.

Quy ước dấu: s = +1 nhìn về camera, s = -1 quay lưng. Mỗi dấu hiệu cho một "phiếu" mỗi frame trong [-1, 1].

Dấu hiệu (đều đo được từ silhouette / WHAM, trừ info):
1. Hướng đi (walk_vote): đi lại gần camera thì thường đang nhìn về camera; đi ra xa thì thường quay lưng.
   Có thể sai khi người đi lùi.
2. Bàn chân (foot_vote): camera nhìn chếch xuống, phần chân gần camera nằm thấp hơn trong ảnh. Nhìn về camera thì
   mũi chân gần camera, quay lưng thì gót chân gần. So "điểm thấp nhất - cổ chân" (pixel, theo chiều dọc ảnh)
   của silhouette với mesh của từng giả thuyết.
3. Info (info_vote): hướng mặt front / back trong <clip>_info.json (lấy từ RGB), nhân độ tin.

Chia đoạn: người chỉ đổi từ nhìn thẳng sang quay lưng bằng cách xoay qua tư thế nghiêng, nơi 2 giả thuyết gần trùng
nhau. Nên cắt track thành đoạn tại các frame nghiêng (segments), mỗi đoạn chọn MỘT hướng bằng tổng phiếu, rồi gán
hướng cho cả track (assign).
"""
import numpy as np
import pandas as pd

from core.geometry import horiz

COCO_ANKLES = [15, 16]     # cổ chân trái / phải trong keypoint COCO (ViTPose của WHAM)
SMPL_ANKLES = [7, 8]       # cổ chân trái / phải trong 24 khớp SMPL


def walk_vote(track, low_uv, K, verts0, up, fps, half_win, v_min):
    """Phiếu hướng đi (N,) và vận tốc theo tia nhìn u (N,) m/s (> 0 là đi ra xa camera).

    Vị trí trên mặt đất lấy từ điểm thấp nhất của silhouette: chiếu ngược pixel lên mặt đất. Mặt đất là mặt phẳng
    X·up = g, g = trung vị độ cao (theo up) của đỉnh thấp nhất mesh WHAM (verts0). Chỉ cần chiều đi nên sai số tỉ
    lệ của g không quan trọng. Điểm thấp nhất nhảy giữa hai chân khi bước, nên lọc trung vị 0.2 s và lấy vận tốc
    qua cửa sổ ±half_win giây.
    Phiếu = -sign(u) · min(1, (|u| - v_min) / v_min), bằng 0 khi |u| <= v_min.
    """
    n = track.n
    win = max(1, int(round(0.2 * fps)))
    uv = pd.DataFrame(low_uv[track.frame_ids]).rolling(win, center=True, min_periods=1).median().to_numpy()
    g = np.median((verts0 @ up).min(1))
    rays = np.c_[uv, np.ones(n)] @ np.linalg.inv(K).T
    du = rays @ up
    ok = du / np.linalg.norm(rays, axis=1) < -0.02                    # tia phải chúc xuống dưới chân trời
    X = rays * (g / np.where(ok, du, np.nan))[:, None]                 # giao điểm tia - mặt đất
    k = max(1, int(round(half_win * fps)))
    vel = np.full((n, 3), np.nan)
    vel[k:n - k] = (X[2 * k:] - X[:n - 2 * k]) / (2 * k / fps)
    r = horiz(np.where(np.isnan(X), 1.0, X), up)                       # tia nhìn nằm ngang tới chân
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    u = np.einsum('ni,ni->n', horiz(vel, up), r)
    vote = -np.sign(u) * np.clip((np.abs(u) - v_min) / v_min, 0, 1)
    return np.nan_to_num(vote), u


def foot_vote(track, low_uv, kp, verts, joints, K, s_hyp, side, height_px, sigma_rel, min_sep_px):
    """Phiếu bàn chân (N,).

    E = (hàng pixel của điểm thấp nhất) - (hàng pixel của cổ chân thấp hơn): silhouette dùng keypoint 2D (kp,
    (N, 17, 3)), mesh dùng khớp cổ chân SMPL chiếu lên ảnh (verts / joints của 2 giả thuyết). Độ lệch cố định
    giữa keypoint và khớp SMPL (bias) ước lượng ở các frame nghiêng (`side`, 2 giả thuyết trùng nhau nên không
    thiên về bên nào); cần ít nhất 5 frame, không đủ thì bias = 0.
    Phiếu cho giả thuyết 1 = clip((|e0| - |e1|) / sigma, -1, 1), sigma = sigma_rel · chiều cao bóng; đổi sang dấu s
    bằng hướng mặt của giả thuyết 1 (s_hyp[1]). Bằng 0 khi 2 giả thuyết chênh nhau < min_sep_px (không có thông
    tin) hoặc thiếu keypoint / silhouette.
    Trả (phiếu, E_sil (N,), E (2, N), bias).
    """
    v_sil = low_uv[track.frame_ids, 1]
    a = np.where(kp[:, COCO_ANKLES, 2] > 0.5, kp[:, COCO_ANKLES, 1], np.nan)   # keypoint tin cậy thấp -> NaN
    E_sil = v_sil - np.fmax(a[:, 0], a[:, 1])                          # fmax bỏ qua NaN
    E = []
    for v, j in zip(verts, joints):                                    # hàng pixel = fy·y/z + cy
        y_low = (K[1, 1] * v[..., 1] / v[..., 2] + K[1, 2]).max(1)
        y_ank = (K[1, 1] * j[:, SMPL_ANKLES, 1] / j[:, SMPL_ANKLES, 2] + K[1, 2]).max(1)
        E.append(y_low - y_ank)
    E = np.array(E)
    side_ok = side & ~np.isnan(E_sil)
    bias = np.median(E[0, side_ok] - E_sil[side_ok]) if side_ok.sum() >= 5 else 0.0
    e = E - bias - E_sil[None]
    x = np.clip((np.abs(e[0]) - np.abs(e[1])) / (sigma_rel * height_px), -1, 1)
    x[np.abs(E[1] - E[0]) < min_sep_px] = 0.0
    return np.nan_to_num(x * s_hyp[1]), E_sil, E, bias


def info_vote(info):
    """Phiếu info (N,) = độ tin w · dấu hướng mặt (+1 front / -1 back / 0 side). info: core.info.load_info."""
    return info['w'] * info['facing']


def segments(clear):
    """Các đoạn liên tục của frame rõ hướng (clear, không nghiêng). Trả list (đầu, cuối + 1)."""
    d = np.diff(np.r_[0, clear.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def assign(n, segs, seg_s, s_wham):
    """Hướng chọn s (N,) cho mọi frame.

    Frame trong đoạn: s của đoạn. Frame nghiêng giữa hai đoạn: nửa đầu theo đoạn trước, nửa sau theo đoạn sau
    (đổi hướng ở giữa vùng nghiêng). Trước đoạn đầu / sau đoạn cuối: theo đoạn gần nhất. Không có đoạn: theo WHAM.
    """
    s = s_wham.copy()
    if not segs:
        return s
    for (a, b), v in zip(segs, seg_s):
        s[a:b] = v
    s[:segs[0][0]] = seg_s[0]
    s[segs[-1][1]:] = seg_s[-1]
    for (a0, b0), v0, (a1, b1), v1 in zip(segs[:-1], seg_s[:-1], segs[1:], seg_s[1:]):
        mid = (b0 + a1) // 2
        s[b0:mid] = v0
        s[mid:a1] = v1
    return s
