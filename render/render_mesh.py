"""Video so sánh mesh kiểu WHAM của MỘT track, hai khung cạnh nhau: trái = WHAM gốc, phải = bản đã sửa.

--view camera (mặc định): mesh phủ lên video nền, như nửa trái video demo của WHAM.
--view global:            góc nhìn toàn cục có mặt đất, như nửa phải video demo của WHAM.

Dùng renderer của repo WHAM nên hình giống hệt video của WHAM. Mặt đất và camera toàn cục tính từ WHAM gốc, dùng
chung cho cả hai khung để so được trực tiếp. Frame được đánh dấu (cột "sua" của bảng, hoặc gia_thuyet != wham) có
mesh màu cam và viền đỏ ở khung phải. Cả clip nhiều track: dùng render/render_clip.py.

Ví dụ:
    python render/render_mesh.py --wham data/toeloop9_cam4/wham_output.pkl --fixed <thư mục> \\
        --pkl-name wham_step2.pkl --csv-name rotation_fix.csv --video data/toeloop9_cam4/input_silhouette.mp4 \\
        --view camera --out mesh_camera.mp4
"""
import argparse
import os
import sys

import cv2
import imageio
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.wham_io import load_smpl, load_wham, smpl_forward                     # noqa: E402
from render.draw import GRAY, ORANGE, WHAM_ROOT, label, wham_renderer           # noqa: E402


def world_verts(track, smpl):
    """Mesh trong hệ world như run_vis của WHAM: SMPL(pose_world, betas) + trans_world."""
    v, _ = smpl_forward(smpl, track.pose_world, track.betas)
    return v + track.trans_world[:, None]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Video so sánh mesh kiểu WHAM (một track): trái = WHAM gốc, phải = đã sửa.')
    ap.add_argument('--wham', required=True, help='pkl WHAM gốc')
    ap.add_argument('--fixed', '--step1', required=True, dest='fixed',
                    help='thư mục chứa pkl đã sửa và bảng theo frame (output của fix_rotation / front_back)')
    ap.add_argument('--pkl-name', default='wham_step2.pkl', help='tên pkl đã sửa trong --fixed')
    ap.add_argument('--csv-name', default='rotation_fix.csv',
                    help='bảng theo frame trong --fixed; frame đánh dấu = cột "sua" nếu có, không thì gia_thuyet != wham')
    ap.add_argument('--name', default='da sua', help='nhãn khung phải (không dấu)')
    ap.add_argument('--mark-label', default='DA SUA', help='chữ hiện ở frame được đánh dấu (không dấu)')
    ap.add_argument('--video', required=True, help='video nền (silhouette hoặc RGB), cùng frame với WHAM')
    ap.add_argument('--out', required=True, help='file mp4 output')
    ap.add_argument('--view', choices=['camera', 'global'], default='camera',
                    help='camera: mesh phủ lên video; global: góc nhìn toàn cục có mặt đất')
    ap.add_argument('--track', type=int, default=0)
    ap.add_argument('--track-range', action='store_true',
                    help='chỉ ghi đoạn video từ frame đầu tới frame cuối của track (mặc định: cả video)')
    ap.add_argument('--wham-root', default=WHAM_ROOT, help='repo WHAM (lấy renderer)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    vis = wham_renderer(args.wham_root)
    dev = torch.device(args.device)
    tracks = [load_wham(args.wham, args.track), load_wham(os.path.join(args.fixed, args.pkl_name), args.track)]
    table = pd.read_csv(os.path.join(args.fixed, args.csv_name))
    marked = table['sua'].to_numpy(bool) if 'sua' in table else table['gia_thuyet'].to_numpy() != 'wham'

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    focal = (width ** 2 + height ** 2) ** 0.5        # như run_vis của WHAM (= fx trong calib.txt)
    smpl = load_smpl(batch_size=tracks[0].n)
    renderer = vis.Renderer(width, height, focal, dev, smpl.faces)
    faces = renderer.faces.clone().squeeze(0)

    if args.view == 'global':
        # Mesh world của hai bản; nâng cùng một mức để WHAM gốc chạm mặt đất y = 0
        vg = [torch.from_numpy(world_verts(t, smpl)).float() for t in tracks]
        y0 = vg[0][..., 1].min()
        for v in vg:
            v[..., 1] -= y0
        # Mặt đất và camera toàn cục: tính từ WHAM gốc, giống hệt run_vis
        ref = vg[0]
        cx, cz = (ref.mean(1).max(0)[0] + ref.mean(1).min(0)[0])[[0, 2]] / 2.0
        sx, sz = (ref.mean(1).max(0)[0] - ref.mean(1).min(0)[0])[[0, 2]]
        renderer.set_ground(max(sx.item(), sz.item()) * 1.5, cx.item(), cz.item())
        global_R, global_T, global_lights = vis.get_global_cameras(ref, dev)

    def render(k, i, img):
        """Một khung: mesh của bản k (0 = WHAM gốc, 1 = đã sửa) ở dòng i của track."""
        color = ORANGE if (k == 1 and marked[i]) else GRAY
        if args.view == 'camera':
            renderer.create_camera(torch.eye(3), torch.zeros(3))
            return renderer.render_mesh(torch.from_numpy(tracks[k].verts[i]).float().to(dev), img, color)
        colors = torch.ones((1, 4), device=dev)
        # WHAM tô mesh toàn cục sáng hơn (0.9 thay vì 0.8); kẹp <= 1 để không tràn màu
        colors[..., :3] = (torch.tensor(color, device=dev) * (0.9 / 0.8)).clamp(max=1.0)
        cameras = renderer.create_camera(global_R[i], global_T[i])
        return renderer.render_with_ground(vg[k][[i]].to(dev), faces, colors, cameras, global_lights)

    row = {int(f): i for i, f in enumerate(tracks[0].frame_ids)}
    writer = imageio.get_writer(args.out, fps=fps, mode='I', format='FFMPEG', macro_block_size=1)
    f_lo, f_hi = 0, None
    if args.track_range:
        f_lo, f_hi = int(tracks[0].frame_ids.min()), int(tracks[0].frame_ids.max())
    fid = 0
    while True:
        if fid < f_lo:                                 # --track-range: bỏ qua frame trước track (không giải mã)
            if not cap.grab():
                break
            fid += 1
            continue
        if f_hi is not None and fid > f_hi:
            break
        ok, frame = cap.read()
        if not ok:
            break
        img = frame[..., ::-1].copy()                  # BGR -> RGB
        i = row.get(fid)
        panels = []
        for k, name in enumerate(['WHAM goc', args.name]):
            if i is None:                              # frame không có người trong track
                out = img.copy() if args.view == 'camera' else np.full_like(img, 255)
            else:
                out = np.ascontiguousarray(render(k, i, img).astype(np.uint8))
            label(out, f'{name}  frame {fid}', 50)
            if k == 1 and i is not None and marked[i]:
                cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), (255, 0, 0), 12)
                label(out, args.mark_label, 100)
            panels.append(out)
        writer.append_data(np.hstack(panels))
        fid += 1
        if fid % 50 == 0:
            print('  frame', fid)
    writer.close()
    print('Đã ghi', args.out)


if __name__ == '__main__':
    main()
