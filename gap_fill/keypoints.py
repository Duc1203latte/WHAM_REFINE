"""[MỚI 2026-12-01] Sắp lại nhãn trái / phải của keypoint info (RGB) cho cả một khoảng trống.

Vấn đề: lúc người đứng nghiêng, bộ dò keypoint hay đổi nhãn trái <-> phải giữa các frame (video_5, frame 1366: tay
giơ lên mang nhãn right_*, frame 1370: cùng tay đó mang nhãn left_*), thường không có cờ lr_swap_suspect, và yaw của
info cũng bị soi gương theo. Fit theo nhãn gốc nhận các đích mâu thuẫn, kết quả là tay chân bị kéo về giữa.

Cách sửa: Viterbi 2 trạng thái mỗi frame (0 = giữ nhãn, 1 = đổi trái <-> phải cả người):
    chi phí chuyển  = trung bình (theo conf) khoảng cách keypoint giữa frame t-1 và t (cùng nhãn sau khi đổi),
                      chia chiều cao bbox: tay chân không nhảy chỗ trên ảnh giữa hai frame liền nhau;
    chi phí ở 2 đầu = khoảng cách tới 17 điểm của mô hình chiếu lên ảnh ở frame cố định kề bên (track trước / sau),
                      để cả khoảng dùng cùng quy ước trái / phải với hai track;
    chi phí đổi nhãn = keep (frame info chắc nhìn thẳng / quay lưng thì đổi nhãn tốn hơn).
"""
import numpy as np

COCO_FLIP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])


def _dist(a, b, ca, cb, h):
    """Khoảng cách trung bình (theo trọng số conf) giữa hai bộ 17 điểm, chia h. a, b (17, 2)."""
    w = np.minimum(ca, cb)
    if w.sum() <= 0:
        return 0.0
    return float((w * np.linalg.norm(a - b, axis=-1)).sum() / w.sum() / h)


def consistent_lr(kp, bbox_h, uv_start=None, uv_end=None, min_conf=0.3, w_anchor=1.0, keep=None):
    """Chọn đổi nhãn hay không cho từng frame.

    kp (M, 17, 3) keypoint info (NaN = không có), bbox_h (M,) px; uv_start / uv_end (17, 2): mô hình chiếu lên ảnh
    ở frame cố định ngay trước / sau khoảng (None = không neo).
    keep (M,): chi phí cộng thêm nếu đổi nhãn ở frame đó (ví dụ info chắc chắn nhìn thẳng / quay lưng: bộ dò
    keypoint ít nhầm trái / phải). None = 0.
    Trả swapped (M,) bool: True = frame này cần đổi trái <-> phải.
    """
    M = len(kp)
    xy = np.nan_to_num(kp[..., :2])
    c = np.nan_to_num(kp[..., 2]) * (np.nan_to_num(kp[..., 2]) >= min_conf)
    h = np.nan_to_num(bbox_h, nan=np.nanmedian(bbox_h) if np.isfinite(bbox_h).any() else 1.0).clip(1, None)
    lab = [xy, xy[:, COCO_FLIP]]                       # nhãn theo trạng thái 0 / 1
    cf = [c, c[:, COCO_FLIP]]
    ones = np.ones(17)
    U = np.zeros((2, M))
    if uv_start is not None:
        for s in range(2):
            U[s, 0] += w_anchor * _dist(lab[s][0], uv_start, cf[s][0], ones, h[0])
    if uv_end is not None:
        for s in range(2):
            U[s, -1] += w_anchor * _dist(lab[s][-1], uv_end, cf[s][-1], ones, h[-1])
    if keep is not None:
        U[1] += np.nan_to_num(keep)
    cost = U[:, 0].copy()
    back = np.zeros((2, M), int)
    for t in range(1, M):
        P = np.array([[_dist(lab[a][t - 1], lab[b][t], cf[a][t - 1], cf[b][t], h[t]) for b in range(2)]
                      for a in range(2)])
        tot = cost[:, None] + P
        back[:, t] = tot.argmin(0)
        cost = tot.min(0) + U[:, t]
    s = np.zeros(M, int)
    s[-1] = int(cost.argmin())
    for t in range(M - 1, 0, -1):
        s[t - 1] = back[s[t], t]
    return s.astype(bool)
