"""Đọc video silhouette (người màu đen trên nền trắng)."""
import os

import cv2
import numpy as np


# [CŨ 2026-11-05] không có cache, mỗi lần gọi đọc lại cả video:
# def lowest_points(video_path, thresh=128):
# [MỚI 2026-11-05] thêm cache
def lowest_points(video_path, thresh=128, cache=True):
    """Điểm thấp nhất (u, v) pixel của bóng người trong từng frame.

    Lấy vùng đen liên thông lớn nhất. Frame không có người, hoặc gần như đen toàn bộ (đầu video
    silhouette có thể đen hết), trả NaN. Kết quả (số frame video, 2).

    [MỚI 2026-11-05] cache=True: lưu kết quả ra <video>.lowest_points_t<thresh>.npy cạnh video, lần sau đọc
    lại file đó (chỉ khi file cache mới hơn video). Xoá file cache để tính lại.
    """
    # [MỚI 2026-11-05]
    cache_path = f'{video_path}.lowest_points_t{thresh}.npy'
    if cache and os.path.exists(cache_path) and os.path.getmtime(cache_path) >= os.path.getmtime(video_path):
        return np.load(cache_path)

    cap = cv2.VideoCapture(video_path)
    out = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        mask = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) < thresh
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if n < 2 or not (0 < mask.mean() < 0.5):
            out.append((np.nan, np.nan))
            continue
        k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        ys, xs = np.nonzero(lab == k)
        v = ys.max()
        out.append((xs[ys >= v - 2].mean(), v))            # u = trung bình vài hàng dưới cùng
    # [CŨ 2026-11-05] return np.array(out, float)
    # [MỚI 2026-11-05] ghi cache trước khi trả
    res = np.array(out, float)
    if cache:
        np.save(cache_path, res)
    return res
