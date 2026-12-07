"""Đọc file <clip>_info.json: thông tin từng frame lấy từ video RGB lúc tạo silhouette.

File gồm phần chung (video, fps, quy ước yaw, chiều xoay cả clip) và danh sách `frames`, mỗi frame có:
keypoint COCO17, bbox, hướng mặt `facing` (front / back / side), `yaw_deg` + `yaw_conf`, `lr_swap_suspect` (nghi
keypoint đổi trái / phải), tư thế, góc gối / hông, diện tích mask.

Quy ước yaw của file: 0 = quay mặt vào camera, 180 = quay lưng, tăng = ngược chiều kim đồng hồ nhìn từ trên.
Hướng của project (core/geometry.py): 0 = quay lưng, ±180 = nhìn camera, cùng chiều tăng.
Nên hướng project = yaw + 180° (đã kiểm trên video_2 / video_5: lệch trung vị 11–21°).

Hai cách đọc:
- read_info(path):  bảng đầy đủ (meta, DataFrame mỗi frame một dòng, keypoint) để xem / xuất csv
                    (report/read_info.py);
- load_info(path, frame_ids, ...): chỉ những gì thuật toán cần, sắp theo frame của một track, kèm độ tin `w`.

Info CHƯA kiểm chứng hết (có frame lật 180°, nhất là lúc nghiêng), nên thuật toán chỉ dùng như dữ liệu mềm có
trọng số: w = yaw_conf, và w = 0 khi lr_swap_suspect, không phát hiện người, thiếu yaw, conf thấp, hoặc frame
nằm trong đoạn bị giấu (để thử nghiệm).
"""
import json

import numpy as np
import pandas as pd

from core.geometry import in_ranges, wrap

FACING_SIGN = {'front': 1, 'back': -1}   # dấu s như front_back/: +1 nhìn camera, -1 quay lưng, side = 0


def read_info(path):
    """Đọc toàn bộ file info.

    Trả (meta, df, kp):
      meta: dict các khoá chung (video, fps, n_frames, keypoint_names, yaw_convention, spin_direction, ...);
      df:   DataFrame, mỗi frame một dòng: frame, detected, facing, yaw_deg, huong_project_deg, yaw_conf,
            lr_swap_suspect, posture, góc gối / hông trái - phải, bbox, bbox_conf, mask_area_px, mask_bbox_iou;
      kp:   (N, 17, 3) keypoint (x, y, conf), NaN ở frame không có.
    Góc gối / hông trong file là cặp [a, b]; giả sử thứ tự [trái, phải] như keypoint COCO.
    """
    with open(path) as f:
        d = json.load(f)
    meta = {k: v for k, v in d.items() if k != 'frames'}
    frames = d['frames']
    n_kp = len(meta.get('keypoint_names', [])) or 17

    def pair(v, i):
        """Phần tử i của cặp [trái, phải], NaN nếu thiếu."""
        return v[i] if isinstance(v, (list, tuple)) and len(v) > i and v[i] is not None else np.nan

    rows, kp = [], np.full((len(frames), n_kp, 3), np.nan)
    for i, fr in enumerate(frames):
        bbox = fr.get('bbox') or [np.nan] * 4
        yaw = fr.get('yaw_deg')
        rows.append({
            'frame': fr.get('frame', i),
            'detected': bool(fr.get('detected')),
            'facing': fr.get('facing'),
            'yaw_deg': np.nan if yaw is None else yaw,
            'huong_project_deg': np.nan if yaw is None else round(float(wrap(yaw + 180.0)), 1),
            'yaw_conf': fr.get('yaw_conf'),
            'lr_swap_suspect': bool(fr.get('lr_swap_suspect')),
            'posture': fr.get('posture'),
            'goc_goi_trai_deg': pair(fr.get('knee_angle_deg'), 0),
            'goc_goi_phai_deg': pair(fr.get('knee_angle_deg'), 1),
            'goc_hong_trai_deg': pair(fr.get('hip_angle_deg'), 0),
            'goc_hong_phai_deg': pair(fr.get('hip_angle_deg'), 1),
            'bbox_x1': bbox[0], 'bbox_y1': bbox[1], 'bbox_x2': bbox[2], 'bbox_y2': bbox[3],
            'bbox_conf': fr.get('bbox_conf'),
            'mask_area_px': fr.get('mask_area_px'),
            'mask_bbox_iou': fr.get('mask_bbox_iou'),
        })
        if fr.get('keypoints'):
            kp[i] = np.asarray(fr['keypoints'], float)
    return meta, pd.DataFrame(rows), kp


def load_info(path, frame_ids, min_conf=0.0, off=None):
    """Info cho thuật toán, sắp theo frame video `frame_ids` (N,) của một track.

    Trả dict các mảng (N,):
      heading: hướng theo quy ước project (°, [-180, 180)), NaN nếu thiếu;
      w:       độ tin 0..1 = yaw_conf; bằng 0 khi lr_swap_suspect / không phát hiện / thiếu yaw /
               yaw_conf < min_conf / frame nằm trong `off`;
      facing:  +1 front, -1 back, 0 side hoặc thiếu (bằng 0 trong `off`);
      conf:    yaw_conf gốc (0 nếu thiếu).
    off: list (đầu, cuối) frame video, coi như không có info ở đó (thử nghiệm giấu info).
    """
    _, df, _ = read_info(path)
    row = {int(f): i for i, f in enumerate(df['frame'])}
    yaw = df['yaw_deg'].to_numpy(float)
    conf_all = pd.to_numeric(df['yaw_conf'], errors='coerce').fillna(0.0).to_numpy(float)
    n = len(frame_ids)
    heading = np.full(n, np.nan)
    w = np.zeros(n)
    facing = np.zeros(n, int)
    conf = np.zeros(n)
    for i, fid in enumerate(np.asarray(frame_ids).astype(int)):
        k = row.get(int(fid))
        if k is None or not df['detected'].iat[k] or np.isnan(yaw[k]):
            continue
        heading[i] = (yaw[k] + 360.0) % 360.0 - 180.0         # = yaw + 180°, đưa về [-180, 180)
        conf[i] = conf_all[k]
        facing[i] = FACING_SIGN.get(df['facing'].iat[k], 0)
        w[i] = 0.0 if (df['lr_swap_suspect'].iat[k] or conf[i] < min_conf) else conf[i]
    hidden = in_ranges(np.asarray(frame_ids), off or [])
    w[hidden] = 0.0
    facing[hidden] = 0
    return {'heading': heading, 'w': w, 'facing': facing, 'conf': conf}


# [MỚI 2026-12-01] Keypoint COCO17 trong info (từ RGB) <-> khớp SMPL gần tương ứng.
# Chỉ lấy vai, khuỷu, cổ tay, hông, gối, cổ chân (mặt / tai / mũi không có khớp SMPL tương ứng).
# Khớp hông SMPL nằm sâu trong khung chậu hơn hông COCO vài cm, nên lệch hông luôn khác 0 một chút.
COCO_SMPL = np.array([
    # (chỉ số COCO, chỉ số SMPL)
    (5, 16), (6, 17),      # vai trái / phải
    (7, 18), (8, 19),      # khuỷu
    (9, 20), (10, 21),     # cổ tay
    (11, 1), (12, 2),      # hông
    (13, 4), (14, 5),      # gối
    (15, 7), (16, 8),      # cổ chân
])


def load_info_keypoints(path, frame_ids):
    """Keypoint COCO17 (x, y, conf) của info, sắp theo frame video `frame_ids` (N,). Frame không có: NaN. (N, 17, 3)."""
    _, df, kp = read_info(path)
    row = {int(f): i for i, f in enumerate(df['frame'])}
    out = np.full((len(frame_ids), kp.shape[1], 3), np.nan)
    for i, fid in enumerate(np.asarray(frame_ids).astype(int)):
        k = row.get(int(fid))
        if k is not None and df['detected'].iat[k]:
            out[i] = kp[k]
    return out
