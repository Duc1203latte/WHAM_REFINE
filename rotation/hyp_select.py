"""[MỚI 2026-12-01] Chọn giả thuyết (WHAM / soi gương) cho cả chuỗi frame bằng Viterbi, có phạt đổi giả thuyết.

Vấn đề của cách cũ (chọn từng frame giả thuyết gần hướng mục tiêu nhất):
    Khi người đứng nghiêng (hướng ~ ±90°), hai giả thuyết có hướng gần như nhau, nên chỉ cần nhiễu nhỏ là cách cũ
    nhảy qua lại giữa chúng. Mà đổi giả thuyết = soi gương cơ thể: tay chân trái <-> phải đổi chỗ, chân gần camera
    thành chân xa camera. Kết quả là mesh giật mạnh dù hướng thân vẫn mượt (video_5 track 1: 75 lần đổi; phần lớn
    các frame khớp giật > 30°/frame² nằm ngay chỗ đổi).

Cách mới: mỗi frame t có 2 trạng thái h ∈ {0 = wham, 1 = quay ngược}. Pose cuối của (h, t) là giả thuyết h xoay
thêm quanh trục dọc cho sát hướng mục tiêu (kẹp như cũ). Chi phí:
    U[h, t]     = (lệch hướng mục tiêu - giả thuyết h / σ_hyp)²            muốn đi gần hướng mục tiêu
    P[a, b, t]  = (trung bình ||khớp(a, t-1) - khớp(b, t)|| / σ_switch)²    tay chân không được nhảy chỗ
Khớp = 24 khớp SMPL của pose cuối, tính tương đối với khung chậu, hệ camera (gồm cả hướng gốc).
Đường có tổng chi phí nhỏ nhất là giả thuyết chọn. Đổi giả thuyết chỉ xảy ra khi hướng mục tiêu thật sự cần
(ví dụ WHAM lật trước / sau làm giả thuyết cũ lệch tới ~180°), không còn đổi vì nhiễu lúc đứng nghiêng.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

from core.geometry import wrap
from core.wham_io import smpl_forward


def final_poses(poses, obs, target, limit, up):
    """Pose cuối của cả 2 giả thuyết sau khi xoay thêm cho sát mục tiêu.

    poses (2, M, 72), obs (2, M) °, target (M,) °, limit (M,) ° góc xoay thêm tối đa, up (3,) trục dọc.
    Trả (final (2, M, 72), raw (2, M) góc cần xoay °, extra (2, M) góc xoay thêm sau kẹp °).
    """
    raw = wrap(target[None] - obs)
    extra = np.clip(raw, -limit[None], limit[None])
    final = poses.copy()
    for h in range(2):
        turn = R.from_rotvec(np.radians(extra[h])[:, None] * up[None])
        final[h, :, :3] = (turn * R.from_rotvec(poses[h, :, :3])).as_rotvec()
    return final, raw, extra


def viterbi_select(final, raw, smpl, betas, sigma_hyp=30.0, sigma_switch=0.05, chunk=256):
    """Chọn giả thuyết cho M frame liên tiếp.

    final (2, M, 72): pose cuối của 2 giả thuyết (final_poses). raw (2, M): góc cần xoay tới mục tiêu (°).
    betas (10,) hoặc (M, 10). sigma_hyp (°), sigma_switch (m).
    Trả (hyp (M,) int, joints (2, M, 24, 3) khớp tương đối khung chậu để tham khảo).
    """
    M = final.shape[1]
    b = np.broadcast_to(betas, (M, 10)) if np.ndim(betas) == 1 else betas
    J = np.stack([smpl_forward(smpl, final[h], b, chunk)[1] for h in range(2)])   # (2, M, 24, 3)
    J = J - J[:, :, :1]                                                            # tương đối khung chậu
    U = (raw / sigma_hyp) ** 2                                                     # (2, M)
    # P[a, b, t]: từ giả thuyết a ở t-1 sang b ở t
    P = np.empty((2, 2, M))
    P[:, :, 0] = 0
    for a in range(2):
        for bb in range(2):
            d = np.linalg.norm(J[a, :-1] - J[bb, 1:], axis=-1).mean(-1)            # (M-1,) m
            P[a, bb, 1:] = (d / sigma_switch) ** 2
    cost = U[:, 0].copy()
    back = np.zeros((2, M), int)
    for t in range(1, M):
        tot = cost[:, None] + P[:, :, t]                                           # (2 trước, 2 sau)
        back[:, t] = tot.argmin(0)
        cost = tot.min(0) + U[:, t]
    hyp = np.zeros(M, int)
    hyp[-1] = int(cost.argmin())
    for t in range(M - 1, 0, -1):
        hyp[t - 1] = back[hyp[t], t]
    return hyp, J
