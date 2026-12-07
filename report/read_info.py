"""Đọc và xem nhanh file <clip>_info.json (thông tin từng frame lấy từ RGB lúc tạo silhouette).

Làm 3 việc:
1. In thông tin chung: video, fps, số frame, quy ước yaw, chiều xoay cả clip (spin_direction).
2. In thống kê: số frame phát hiện người, hướng mặt (front / back / side), tư thế, lr_swap_suspect, yaw_conf, số
   bước nhảy yaw lớn (thường là lật trước / sau).
3. --csv: xuất bảng theo frame (thêm --keypoints để kèm 17 keypoint); --frame N: in chi tiết một frame.

Phần đọc file nằm ở core/info.py (read_info), dùng chung với thuật toán.

Ví dụ:
    python report/read_info.py data/video_2_seg_3_sil_cam1/video_2_seg_3_info.json
    python report/read_info.py <info.json> --csv output/<clip>/info/info.csv --keypoints
    python report/read_info.py <info.json> --frame 120
"""
import argparse
import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.geometry import wrap        # noqa: E402
from core.info import read_info       # noqa: E402


def summary(meta, df, big_jump=90.0):
    """In thông tin chung và thống kê của file info."""
    print(f'Video: {meta.get("video")}, {meta.get("width")}x{meta.get("height")}, {meta.get("fps")} fps, '
          f'{meta.get("n_frames")} frame (file có {len(df)} dòng)')
    print(f'Keypoint: {meta.get("keypoint_format")} ({len(meta.get("keypoint_names", []))} điểm)')
    print(f'Quy ước yaw: {meta.get("yaw_convention")}')
    sd = meta.get('spin_direction')
    if sd:
        print(f'Chiều xoay cả clip: {sd.get("value")} (conf {sd.get("conf")}), tổng ccw {sd.get("ccw_deg")}°, '
              f'cw {sd.get("cw_deg")}°')
    print()
    det = df['detected']
    print(f'Phát hiện người: {det.sum()}/{len(df)} frame')
    for col in ('facing', 'posture'):
        c = collections.Counter(df.loc[det, col].fillna('(thiếu)'))
        print(f'{col}: ' + ', '.join(f'{k} {v} ({v / max(det.sum(), 1):.0%})' for k, v in c.most_common()))
    print(f'lr_swap_suspect: {df["lr_swap_suspect"].sum()} frame')
    conf = df['yaw_conf'].astype(float)
    print(f'yaw_conf: trung vị {conf.median():.2f}, p10 {conf.quantile(0.1):.2f}, '
          f'< 0.5: {(conf < 0.5).sum()} frame, thiếu yaw: {df["yaw_deg"].isna().sum()} frame')
    step = np.abs(wrap(np.diff(df['yaw_deg'].to_numpy(float))))
    ok = np.isfinite(step)
    if ok.any():
        jumps = np.flatnonzero(step > big_jump) + 1
        print(f'Bước yaw giữa 2 frame liền nhau: trung vị {np.median(step[ok]):.1f}°, '
              f'p90 {np.percentile(step[ok], 90):.1f}°, lớn nhất {step[ok].max():.1f}°')
        print(f'Bước > {big_jump:.0f}° (thường là lật trước / sau): {len(jumps)} lần'
              + (f', ở frame {df["frame"].to_numpy()[jumps].tolist()[:30]}' if len(jumps) else ''))


def show_frame(meta, df, kp, frame):
    """In chi tiết một frame: mọi cột của bảng và 17 keypoint."""
    m = df['frame'] == frame
    if not m.any():
        print(f'Không có frame {frame}')
        return
    i = int(np.flatnonzero(m)[0])
    print(f'--- frame {frame}')
    for k, v in df.iloc[i].items():
        print(f'  {k}: {v}')
    names = meta.get('keypoint_names') or [str(j) for j in range(kp.shape[1])]
    print('  keypoint (x, y, conf):')
    for name, (x, y, c) in zip(names, kp[i]):
        print(f'    {name:15s} {x:8.1f} {y:8.1f}  {c:.2f}')


def main(argv=None):
    ap = argparse.ArgumentParser(description='Đọc và xem nhanh file <clip>_info.json (thông tin từ RGB).')
    ap.add_argument('info', help='file <clip>_info.json')
    ap.add_argument('--csv', default=None, help='xuất bảng theo frame ra file csv này')
    ap.add_argument('--keypoints', action='store_true', help='kèm 17 keypoint (x, y, conf) vào csv')
    ap.add_argument('--frame', type=int, default=None, help='in chi tiết một frame')
    ap.add_argument('--big-jump', type=float, default=90.0, help='ngưỡng đếm bước yaw lớn (°)')
    args = ap.parse_args(argv)

    meta, df, kp = read_info(args.info)
    summary(meta, df, args.big_jump)
    if args.frame is not None:
        show_frame(meta, df, kp, args.frame)
    if args.csv:
        out = df.copy()
        if args.keypoints:
            names = meta.get('keypoint_names') or [str(j) for j in range(kp.shape[1])]
            for j, name in enumerate(names):
                for k, ax_name in enumerate(('x', 'y', 'conf')):
                    out[f'{name}_{ax_name}'] = kp[:, j, k].round(3 if k == 2 else 1)
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        out.to_csv(args.csv, index=False)
        print('Đã ghi', args.csv)


if __name__ == '__main__':
    main()
