"""[MỚI 2026-11-08] Video mesh cả clip (góc nhìn camera), gộp mọi track vào một video.

Hai khung cạnh nhau: trái = WHAM gốc, phải = bản đã sửa (mặc định: bước 2).
- Mỗi frame vẽ mesh của mọi track có mặt ở frame đó (WHAM mất dấu người thì đổi ID, nên một clip có nhiều track).
- Frame được sửa (cột "sua" trong bảng của track) có mesh màu cam, viền đỏ ở khung phải.
- Frame không có track nào thì giữ nguyên video nền, ghi "khong co track".
- Track chưa có kết quả sửa (thiếu thư mục / pkl) thì khung phải vẽ mesh WHAM gốc, ghi "(chua sua)".
- Video dài đúng bằng video nền, khớp từng frame với input.

Kết quả sửa của track <id> đọc từ <--steps>/track_<id>/ (cấu trúc do run_batch tạo ra).
Chỉ có góc nhìn camera: mỗi track có hệ world, mặt đất, camera toàn cục riêng nên góc toàn cục không ghép liền được.
"""
import argparse
import os
import sys

import cv2
import imageio
import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.wham_io import load_smpl  # noqa: E402
from flips.render_mesh import GRAY, ORANGE, label  # noqa: E402


def load_tracks(wham_path, steps_dir, pkl_name, csv_name):
    """Đọc mọi track: mesh gốc, mesh đã sửa, cờ "sua" theo frame.

    Trả dict {track_id: {'frames': (N,), 'verts': [(N,6890,3) gốc, (N,6890,3) đã sửa], 'sua': (N,) bool,
    'fixed': có kết quả sửa hay không}}. Mesh để float32 cho nhẹ bộ nhớ.
    """
    orig = joblib.load(wham_path)
    out = {}
    for tid, d in orig.items():
        frames = np.asarray(d['frame_ids']).astype(int)
        v0 = np.asarray(d['verts'], np.float32)
        tdir = os.path.join(steps_dir, f'track_{tid}')
        pkl, csv = os.path.join(tdir, pkl_name), os.path.join(tdir, csv_name)
        if os.path.exists(pkl) and os.path.exists(csv):
            v1 = np.asarray(joblib.load(pkl)[tid]['verts'], np.float32)
            sua = pd.read_csv(csv)['sua'].to_numpy(bool)
            fixed = True
        else:
            print(f'  track {tid}: không thấy {pkl} / {csv}, khung phải vẽ WHAM gốc')
            v1, sua, fixed = v0, np.zeros(len(frames), bool), False
        assert len(v1) == len(frames) == len(sua), f'track {tid}: số frame không khớp'
        out[tid] = {'frames': frames, 'verts': [v0, v1], 'sua': sua, 'fixed': fixed}
    return out


def main():
    ap = argparse.ArgumentParser(description='Video mesh cả clip (góc nhìn camera), gộp mọi track: '
                                             'trái = WHAM gốc, phải = bản đã sửa.')
    ap.add_argument('--wham', required=True, help='pkl WHAM gốc của clip (nhiều track)')
    ap.add_argument('--steps', required=True, help='thư mục output của clip, chứa track_<id>/')
    ap.add_argument('--pkl-name', default='wham_step2.pkl', help='tên pkl đã sửa trong mỗi track_<id>/')
    ap.add_argument('--csv-name', default='rotation_fix.csv', help='bảng theo frame có cột "sua"')
    ap.add_argument('--name', default='sau buoc 2', help='nhãn khung phải (không dấu)')
    # [MỚI 2026-11-09] khung trái không phải lúc nào cũng là WHAM gốc (ví dụ --wham là pkl sau bước 2)
    ap.add_argument('--left-name', default='WHAM goc', help='nhãn khung trái (không dấu)')
    ap.add_argument('--mark-label', default='DA SUA', help='chữ hiện ở frame được sửa (không dấu)')
    ap.add_argument('--video', required=True, help='video nền (silhouette), cùng frame với WHAM')
    ap.add_argument('--out', required=True, help='file mp4 output')
    ap.add_argument('--wham-root', default='/home/Latte/projects/WHAM', help='repo WHAM (lấy renderer)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    sys.path.insert(0, args.wham_root)
    from lib.vis.renderer import Renderer

    dev = torch.device(args.device)
    tracks = load_tracks(args.wham, args.steps, args.pkl_name, args.csv_name)
    # frame video -> danh sách (track_id, dòng trong track); thường chỉ 1 track, chỗ chồng nhau có 2
    at = {}
    for tid, t in tracks.items():
        for i, f in enumerate(t['frames']):
            at.setdefault(int(f), []).append((tid, i))
    print('Track:', ', '.join(f'{tid} ({t["frames"][0]}-{t["frames"][-1]})' for tid, t in tracks.items()))

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    focal = (width ** 2 + height ** 2) ** 0.5        # như run_vis của WHAM (= fx trong calib.txt)
    renderer = Renderer(width, height, focal, dev, load_smpl().faces)
    renderer.create_camera(torch.eye(3), torch.zeros(3))

    writer = imageio.get_writer(args.out, fps=fps, mode='I', format='FFMPEG', macro_block_size=1)
    fid = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        img = frame[..., ::-1].copy()                  # BGR -> RGB
        here = at.get(fid, [])
        panels = []
        # [CŨ 2026-11-09] for k, name in enumerate(['WHAM goc', args.name]):
        for k, name in enumerate([args.left_name, args.name]):          # [MỚI 2026-11-09]
            out = img.copy()
            marked = False
            for tid, i in here:                        # vẽ lần lượt từng người lên cùng một ảnh
                t = tracks[tid]
                color = ORANGE if (k == 1 and t['sua'][i]) else GRAY
                marked |= bool(k == 1 and t['sua'][i])
                v = torch.from_numpy(t['verts'][k][i]).to(dev)
                out = np.ascontiguousarray(renderer.render_mesh(v, out, color).astype(np.uint8))
            label(out, f'{name}  frame {fid}', 50)
            if here:
                ids = ', '.join(str(tid) + ('' if (k == 0 or tracks[tid]['fixed']) else ' (chua sua)')
                                for tid, _ in here)
                label(out, f'track {ids}', 100)
            else:
                label(out, 'khong co track', 100)
            if marked:
                cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), (255, 0, 0), 12)
                label(out, args.mark_label, 150)
            panels.append(out)
        writer.append_data(np.hstack(panels))
        fid += 1
        if fid % 200 == 0:
            print(f'  frame {fid}/{n_video}')
    writer.close()
    print('Đã ghi', args.out)


if __name__ == '__main__':
    main()
