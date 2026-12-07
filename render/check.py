"""Video kiểm chứng bằng skeleton: 24 khớp SMPL chiếu lên video (RGB hoặc silhouette), trái = WHAM gốc, phải = đã sửa.

Tay chân bên trái màu xanh, bên phải màu cam, để thấy chỗ nhầm trái / phải. Frame chọn giả thuyết "quay ngược" có
viền đỏ ở khung phải. Hiện bước xoay khung chậu (°/frame) nếu bảng có cột buoc_xoay_* (output detect_flips).
Video RGB chỉ dùng để người xem kiểm chứng; thuật toán không đọc video RGB.

Ví dụ:
    python render/check.py --wham <pkl gốc> --fixed <thư mục detect_flips> --video <video> --calib calib.txt --out x.mp4
"""
import argparse
import os
import sys

import cv2
import imageio
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.wham_io import joints_from_verts, load_calib, load_smpl, load_wham, project   # noqa: E402
from render.draw import draw_skeleton, label                                          # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Video kiểm chứng bằng skeleton (WHAM gốc | đã sửa).')
    ap.add_argument('--wham', required=True, help='pkl WHAM gốc')
    ap.add_argument('--fixed', '--step1', required=True, dest='fixed', help='thư mục chứa pkl đã sửa và bảng theo frame')
    ap.add_argument('--pkl-name', default='wham_step1.pkl', help='tên pkl đã sửa trong --fixed')
    ap.add_argument('--csv-name', default='flips.csv', help='bảng theo frame trong --fixed (có cột gia_thuyet)')
    ap.add_argument('--video', required=True, help='video nền (RGB hoặc silhouette), cùng frame với WHAM')
    ap.add_argument('--calib', required=True, help='calib.txt (fx fy cx cy)')
    ap.add_argument('--out', required=True, help='file mp4 output')
    ap.add_argument('--track', type=int, default=0)
    ap.add_argument('--scale', type=float, default=0.5, help='thu nhỏ mỗi khung hình')
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    wham = load_wham(args.wham, args.track)
    fixed = load_wham(os.path.join(args.fixed, args.pkl_name), args.track)
    df = pd.read_csv(os.path.join(args.fixed, args.csv_name))
    K = load_calib(args.calib)
    smpl = load_smpl()
    uv = [project(joints_from_verts(t.verts, smpl), K) for t in (wham, fixed)]   # khớp chiếu lên ảnh
    row = {f: i for i, f in enumerate(wham.frame_ids)}

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60
    writer = imageio.get_writer(args.out, fps=fps, codec='libx264', quality=8, macro_block_size=8)
    fid = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        panels = []
        for k, name in enumerate(['WHAM goc', 'da sua']):
            img = frame.copy()
            i = row.get(fid)
            if i is not None:
                draw_skeleton(img, uv[k][i], 4)
                r = df.iloc[i]
                col = 'buoc_xoay_wham_deg' if k == 0 else 'buoc_xoay_sua_deg'
                step = f'  xoay {r[col]:.0f} deg/frame' if col in r else ''
                label(img, f'{name}  frame {fid}{step}', 50, 1.3, thick=5)
                if k == 1 and r['gia_thuyet'] != 'wham':
                    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (0, 0, 255), 16)
                    label(img, 'QUAY NGUOC', 100, 1.3, thick=5)
            panels.append(cv2.resize(img, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA))
        writer.append_data(cv2.cvtColor(np.hstack(panels), cv2.COLOR_BGR2RGB))
        fid += 1
    writer.close()
    print('Đã ghi', args.out)


if __name__ == '__main__':
    main()
