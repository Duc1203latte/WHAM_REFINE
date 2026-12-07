"""[MỚI 2026-12-01] Chỉ số độ giật của một track (dùng chung cho stabilize/ và report/eval_rgb.py).

- Gia tốc góc của khớp: với mỗi khớp, bước quay giữa hai frame d_t = log(R_t⁻¹ R_{t+1}) (axis-angle, °), gia tốc
  = ||d_{t+1} - d_t|| (°/frame²). Chuyển động đều thì ~0; khớp giật (nhảy rồi về) cho giá trị lớn.
- Bước quay của gốc (khung chậu, hệ camera): góc giữa R_t và R_{t+1} (°/frame).
- Gia tốc khung chậu (hệ camera, m/s²): tổng và riêng độ sâu z.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R


def joint_accel(pose):
    """pose (N, 72) -> gia tốc góc (N-2, 24) °/frame²."""
    p = pose.reshape(len(pose), 24, 3)
    acc = np.zeros((len(p) - 2, 24))
    for j in range(24):
        r = R.from_rotvec(p[:, j])
        d = (r[:-1].inv() * r[1:]).as_rotvec()
        acc[:, j] = np.degrees(np.linalg.norm(np.diff(d, axis=0), axis=1))
    return acc


def jitter_stats(pose, pelvis, betas, fps, thr=30.0):
    """Các chỉ số độ giật. pose (N, 72), pelvis (N, 3) hệ camera, betas (N, 10). Trả dict."""
    out = {}
    if len(pose) < 3:
        return out
    acc = joint_accel(pose)[:, 1:]                      # 23 khớp thân (bỏ gốc)
    r = R.from_rotvec(pose[:, :3])
    step = np.degrees((r[:-1].inv() * r[1:]).magnitude())
    a = np.diff(pelvis, 2, axis=0) * fps ** 2
    out['khop_acc_p99'] = float(np.percentile(acc, 99))
    out['khop_o_gt%d' % thr] = int((acc > thr).sum())
    out['goc_buoc_p99'] = float(np.percentile(step, 99))
    out['goc_buoc_max'] = float(step.max())
    out['chau_acc_tv'] = float(np.median(np.linalg.norm(a, axis=1)))
    out['chau_acc_z_tv'] = float(np.median(np.abs(a[:, 2])))
    out['betas_ptp'] = float(np.ptp(betas, 0).max())
    return out


def format_stats(st):
    """Một dòng chữ cho dict của jitter_stats."""
    return (f'khớp gia tốc p99 {st["khop_acc_p99"]:5.1f}°, ô > 30°: {st["khop_o_gt30"]:4d} | '
            f'gốc bước p99 {st["goc_buoc_p99"]:5.1f}° max {st["goc_buoc_max"]:5.1f}° | '
            f'khung chậu gia tốc tv {st["chau_acc_tv"]:5.1f} m/s² (độ sâu {st["chau_acc_z_tv"]:5.1f}) | '
            f'betas ptp {st["betas_ptp"]:.2f}')
