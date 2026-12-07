"""Đọc video silhouette (người màu đen trên nền trắng).

- lowest_points: điểm thấp nhất của bóng người mỗi frame (dùng cho độ cao chân, hướng đi, bàn chân);
- read_masks:    mask bóng người mỗi frame, thu nhỏ (dùng cho IoU mesh - silhouette);
- static_mask:   frame người đứng yên (bóng gần như không đổi), dùng khi đánh giá.
"""
import os

import cv2
import numpy as np


def lowest_points(video_path, thresh=128, cache=True):
    """Điểm thấp nhất (u, v) pixel của bóng người trong từng frame, mảng (số frame video, 2).

    Lấy vùng đen liên thông lớn nhất; u = trung bình cột của vài hàng dưới cùng. Frame không có người, hoặc gần
    như đen toàn bộ (đầu video silhouette có thể đen hết), trả NaN.

    cache=True: lưu kết quả ra <video>.lowest_points_t<thresh>.npy cạnh video, lần sau đọc lại file đó (chỉ khi
    file cache mới hơn video). Xoá file cache để tính lại.
    """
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
        k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])     # vùng đen lớn nhất (bỏ nhãn 0 = nền)
        ys, xs = np.nonzero(lab == k)
        v = ys.max()
        out.append((xs[ys >= v - 2].mean(), v))
    res = np.array(out, float)
    if cache:
        np.save(cache_path, res)
    return res


def read_masks(video_path, scale=4, thresh=128):
    """Mask bóng người (pixel tối) của mọi frame, thu nhỏ `scale` lần. Trả (số frame, H/scale, W/scale) bool."""
    cap = cv2.VideoCapture(video_path)
    out = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (g.shape[1] // scale, g.shape[0] // scale), interpolation=cv2.INTER_AREA)
        out.append(g < thresh)
    return np.array(out)


def static_mask(masks, frame_ids, fps, lag_s=0.2, iou_min=0.85, speed_max=0.15):
    """Frame đứng yên (N,) bool: so bóng ở frame f với bóng lag_s giây trước.

    Đứng yên khi hai bóng gần như trùng (IoU > iou_min) và tâm bóng dịch chậm (< speed_max chiều cao bóng mỗi giây).
    masks: kết quả read_masks (đánh số theo frame video); frame_ids (N,): frame của track.
    """
    lag = max(1, int(round(lag_s * fps)))
    st = np.zeros(len(frame_ids), bool)
    for i, f in enumerate(frame_ids):
        if f < lag:
            continue
        a, b = masks[f], masks[f - lag]
        iou = (a & b).sum() / max((a | b).sum(), 1)
        ya, xa = np.nonzero(a)
        yb, xb = np.nonzero(b)
        if len(ya) == 0 or len(yb) == 0:
            continue
        h = ya.max() - ya.min() + 1
        spd = np.hypot(xa.mean() - xb.mean(), ya.mean() - yb.mean()) / h * fps / lag
        st[i] = iou > iou_min and spd < speed_max
    return st
