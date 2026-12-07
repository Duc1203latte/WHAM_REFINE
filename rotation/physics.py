"""Vật lý của chuyển động xoay quanh trục dọc: quán tính, mô-men động lượng, độ cao chân, pha bay.

Coi cơ thể là khối đặc, khối lượng riêng đều, giới hạn bởi mesh SMPL (core/mass.py), betas cố định (trung vị
cả track) để khối lượng không đổi theo frame. Tính trong hệ camera (camera đứng yên nên là hệ quán tính):
    I_v  quán tính quanh trục dọc qua khối tâm (kg·m²)
    L_v  mô-men động lượng quanh trục dọc qua khối tâm (kg·m²/s)
Lúc bay không có mô-men ngoài nên L_v không đổi; lúc chạm đất τ = dL_v/dt là mô-men mặt đất tạo ra.

Pha bay suy từ silhouette + WHAM (detect_flight):
    1. đoạn dài nhất mà độ cao khối tâm khớp parabol rơi tự do (gia tốc -g);
    2. nới hai đầu khi điểm thấp nhất của silhouette còn cao hơn mức mặt đất gần đó và khối tâm còn bám parabol.
"""
import numpy as np

from core.mass import angular_momentum, mass_properties
from core.wham_io import verts_at_pelvis

G = 9.81   # gia tốc trọng trường (m/s²)


def median_betas(track):
    """Betas cố định (trung vị cả track) lặp cho mọi frame, (N, 10). WHAM cho betas đổi theo frame."""
    return np.repeat(np.median(track.betas, 0, keepdims=True), track.n, 0)


def body_physics(smpl, faces, pose, betas, pelvis, up, fps, density=1000.0):
    """Khối lượng, khối tâm, quán tính và mô-men động lượng quanh trục dọc của chuỗi pose.

    pose (N, 72) hệ camera, betas (N, 10), pelvis (N, 3) vị trí khung chậu (giữ như WHAM), up (3,) trục dọc.
    Trả (mass (N,) kg, com (N, 3) m, I_v (N,) kg·m², L_v (N,) kg·m²/s).
    Vận tốc để tính L lấy sai phân giữa các frame, nên cần fps.
    """
    v = verts_at_pelvis(smpl, pose, betas, pelvis).astype(np.float64)
    mass, com, inertia = mass_properties(v, faces, density)
    L = angular_momentum(v, faces, com, fps, density)
    I_v = np.einsum('i,nij,j->n', up, inertia, up)       # upᵀ · I · up
    return mass, com, I_v, L @ up


def foot_height(track, low_uv, K, pelvis, up):
    """Độ cao (m, theo trục up, gốc tuỳ ý) của điểm thấp nhất silhouette, từng frame của track.

    Lấy điểm trên tia nhìn qua pixel đó, ở cùng độ sâu với khung chậu (mặt phẳng qua khung chậu vuông góc tia
    nhìn). Phụ thuộc độ sâu của WHAM nên có thể trôi chậm theo thời gian.
    low_uv: kết quả core.silhouette.lowest_points (đánh số theo frame video).
    """
    Kinv = np.linalg.inv(K)
    uv = low_uv[track.frame_ids]
    rays = np.c_[uv, np.ones(len(uv))] @ Kinv.T
    depth = np.einsum('ni,ni->n', pelvis, rays) / np.einsum('ni,ni->n', rays, rays)
    return np.einsum('ni,i->n', rays * depth[:, None], up)


def detect_flight(com_h, foot_h, fps, rms_max=0.02, min_dur=0.2, clearance=0.15, ice_dur=0.5, ext_tol=0.04):
    """Pha bay (mask (N,) bool) từ độ cao khối tâm com_h và độ cao chân foot_h (m).

    Bước 1: tìm đoạn dài nhất (ít nhất min_dur giây) mà com_h + g t²/2 tuyến tính (tức khối tâm rơi tự do),
            sai số RMS < rms_max.
    Bước 2: nới hai đầu chừng nào CẢ HAI còn đúng:
        - chân còn cao hơn mức mặt đất (trung vị ice_dur giây ngoài đoạn) + clearance;
        - khối tâm còn bám parabol của đoạn lõi (lệch < ext_tol), tức chưa có lực từ mặt đất.
    Ngưỡng thời gian tính bằng giây, đổi sang frame theo fps (ở 60 fps: 12 và 30 frame).
    """
    min_frames = max(3, int(round(min_dur * fps)))
    ice_window = max(1, int(round(ice_dur * fps)))
    n = len(com_h)
    t = np.arange(n) / fps
    best = None
    for a in range(n):
        for b in range(a + min_frames, n):
            x = t[a:b + 1] - t[a]
            y = com_h[a:b + 1] + 0.5 * G * x ** 2
            A = np.c_[np.ones_like(x), x]
            r = A @ np.linalg.lstsq(A, y, rcond=None)[0] - y
            if np.sqrt(np.mean(r ** 2)) < rms_max and (best is None or b - a > best[1] - best[0]):
                best = (a, b)
    flight = np.zeros(n, bool)
    if best is None:
        return flight
    a, b = best
    # parabol của đoạn lõi, kéo dài ra cả clip
    x = t - t[a]
    A = np.c_[np.ones(b - a + 1), x[a:b + 1]]
    c = np.linalg.lstsq(A, com_h[a:b + 1] + 0.5 * G * x[a:b + 1] ** 2, rcond=None)[0]
    ballistic = np.abs(com_h - (c[0] + c[1] * x - 0.5 * G * x ** 2)) < ext_tol
    after = foot_h[b + 1:b + 1 + ice_window]
    before = foot_h[max(0, a - ice_window):a]
    ice = np.median(after if len(after) else before)
    airborne = (foot_h > ice + clearance) & ballistic
    while a > 0 and airborne[a - 1]:
        a -= 1
    while b < n - 1 and airborne[b + 1]:
        b += 1
    flight[a:b + 1] = True
    return flight
