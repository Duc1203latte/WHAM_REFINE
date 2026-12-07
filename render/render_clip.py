"""Video mesh cả clip (góc nhìn camera), gộp mọi track vào một video: trái = WHAM gốc, phải = bản đã sửa.

- WHAM mất dấu người thì đổi ID, nên một clip có nhiều track. Mỗi frame vẽ mesh của mọi track có mặt ở frame đó.
- Frame được sửa (cột "sua" trong bảng của track) có mesh màu cam, viền đỏ ở khung phải.
- Frame không có track nào: giữ nguyên video nền, ghi "khong co track".
- Track chưa có kết quả sửa (thiếu pkl / bảng): khung phải vẽ mesh WHAM gốc, ghi "(chua sua)".
- Video dài đúng bằng video nền, khớp từng frame với input.
Chỉ có góc nhìn camera: mỗi track có hệ world, mặt đất, camera toàn cục riêng nên góc toàn cục không ghép liền được.

Kết quả sửa của track <id> đọc từ <--steps>/track_<id>/<--pkl-name> và <--csv-name> (cấu trúc do run_clip.py tạo).

Ví dụ:
    python render/render_clip.py --wham <pkl gốc> --steps output/<clip> --pkl-name A/wham_step2.pkl \\
        --csv-name A/rotation_fix.csv --video <sil.mp4> --out output/<clip>/mesh_camera.mp4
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
from core.wham_io import load_smpl                                       # noqa: E402
from render.draw import BLUE, GRAY, ORANGE, WHAM_ROOT, label, wham_renderer    # noqa: E402  [MỚI 2026-12-01] BLUE


def load_tracks(wham_path, steps_dir, pkl_name, csv_name):
    """Đọc mọi track: mesh gốc, mesh đã sửa, cờ "sua" theo frame.

    Trả dict {track_id: {'frames': (N,), 'verts': [gốc (N,6890,3), đã sửa (N,6890,3)], 'sua': (N,) bool,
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


def load_refined(refined_path, marks_path=None):
    """[MỚI 2026-12-01] Track cho khung phải đọc thẳng từ pkl kết quả cuối (id track bất kỳ, ví dụ track người đã
    nối và lấp ở gap_fill/). Mọi frame coi là đã sửa (cam); frame được lấp (cột "lap" trong marks csv) vẽ xanh dương.

    marks csv: các cột nguoi (id track trong pkl), frame, lap (fill_gaps.csv của gap_fill/fill_gaps.py).
    Trả dict cùng dạng load_tracks, nhưng 'verts' chỉ có một bản và thêm 'lap'.
    """
    ref = joblib.load(refined_path)
    marks = pd.read_csv(marks_path) if marks_path else None
    out = {}
    for tid, d in ref.items():
        frames = np.asarray(d['frame_ids']).astype(int)
        lap = np.zeros(len(frames), bool)
        if marks is not None:
            m = marks[marks['nguoi'] == tid].set_index('frame')['lap']
            lap = m.reindex(frames).fillna(False).to_numpy(bool)
        out[tid] = {'frames': frames, 'verts': np.asarray(d['verts'], np.float32),
                    'sua': np.ones(len(frames), bool), 'lap': lap, 'fixed': True}
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Video mesh cả clip (góc nhìn camera), gộp mọi track: '
                                             'trái = WHAM gốc, phải = bản đã sửa.')
    ap.add_argument('--wham', required=True, help='pkl WHAM gốc của clip (nhiều track)')
    ap.add_argument('--steps', required=True, help='thư mục output của clip, chứa track_<id>/')
    ap.add_argument('--pkl-name', default='A/wham_step2.pkl', help='đường dẫn pkl đã sửa trong mỗi track_<id>/')
    ap.add_argument('--csv-name', default='A/rotation_fix.csv', help='bảng theo frame có cột "sua", trong track_<id>/')
    ap.add_argument('--name', default='da sua', help='nhãn khung phải (không dấu)')
    ap.add_argument('--left-name', default='WHAM goc', help='nhãn khung trái (không dấu)')
    ap.add_argument('--mark-label', default='DA SUA', help='chữ hiện ở frame được sửa (không dấu)')
    # [MỚI 2026-12-01]
    ap.add_argument('--refined', default=None,
                    help='pkl kết quả cuối (ví dụ wham_refined.pkl của run_clip): khung phải vẽ thẳng từ đây thay cho '
                         '--steps / --pkl-name (dùng khi các track đã được nối thành người)')
    ap.add_argument('--marks', default=None, help='csv có cột nguoi, frame, lap (fill_gaps.csv): frame lấp vẽ xanh')
    ap.add_argument('--video', required=True, help='video nền (silhouette), cùng frame với WHAM')
    ap.add_argument('--out', required=True, help='file mp4 output')
    ap.add_argument('--wham-root', default=WHAM_ROOT, help='repo WHAM (lấy renderer)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    vis = wham_renderer(args.wham_root)
    dev = torch.device(args.device)
    # [CŨ 2026-12-01] hai khung dùng chung một bộ track (verts[0] gốc, verts[1] đã sửa)
    # tracks = load_tracks(args.wham, args.steps, args.pkl_name, args.csv_name)
    # at = {}
    # for tid, t in tracks.items():
    #     for i, f in enumerate(t['frames']):
    #         at.setdefault(int(f), []).append((tid, i))
    # print('Track:', ', '.join(f'{tid} ({t["frames"][0]}-{t["frames"][-1]})' for tid, t in tracks.items()))
    # [MỚI 2026-12-01] mỗi khung một bộ track (khung phải có thể là track người đã nối, id và frame khác WHAM)
    tracks = load_tracks(args.wham, args.steps, args.pkl_name, args.csv_name) if not args.refined else None
    if tracks is None:
        orig = joblib.load(args.wham)
        left = {tid: {'frames': np.asarray(d['frame_ids']).astype(int), 'verts': np.asarray(d['verts'], np.float32),
                      'sua': np.zeros(len(d['frame_ids']), bool), 'lap': np.zeros(len(d['frame_ids']), bool),
                      'fixed': True} for tid, d in orig.items()}
        right = load_refined(args.refined, args.marks)
    else:
        left = {tid: {**t, 'verts': t['verts'][0], 'sua': np.zeros(len(t['frames']), bool),
                      'lap': np.zeros(len(t['frames']), bool), 'fixed': True} for tid, t in tracks.items()}
        right = {tid: {**t, 'verts': t['verts'][1], 'lap': np.zeros(len(t['frames']), bool)}
                 for tid, t in tracks.items()}
    sides = []
    for tr in (left, right):
        at = {}                       # frame video -> danh sách (track_id, dòng trong track)
        for tid, t in tr.items():
            for i, f in enumerate(t['frames']):
                at.setdefault(int(f), []).append((tid, i))
        sides.append((tr, at))
    for name, tr in (('trái', left), ('phải', right)):
        print(f'Track khung {name}:', ', '.join(f'{tid} ({t["frames"][0]}-{t["frames"][-1]})' for tid, t in tr.items()))

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    focal = (width ** 2 + height ** 2) ** 0.5        # như run_vis của WHAM (= fx trong calib.txt)
    renderer = vis.Renderer(width, height, focal, dev, load_smpl().faces)
    renderer.create_camera(torch.eye(3), torch.zeros(3))

    writer = imageio.get_writer(args.out, fps=fps, mode='I', format='FFMPEG', macro_block_size=1)
    fid = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        img = frame[..., ::-1].copy()                  # BGR -> RGB
        panels = []
        # [MỚI 2026-12-01] mỗi khung lấy track của riêng nó (sides), frame lấp vẽ xanh, ghi "LAP"
        for k, name in enumerate([args.left_name, args.name]):
            tr, at = sides[k]
            here = at.get(fid, [])
            out = img.copy()
            marked = lapped = False
            for tid, i in here:                        # vẽ lần lượt từng người lên cùng một ảnh
                t = tr[tid]
                color = BLUE if t['lap'][i] else ORANGE if (k == 1 and t['sua'][i]) else GRAY
                marked |= bool(k == 1 and t['sua'][i])
                lapped |= bool(t['lap'][i])
                v = torch.from_numpy(t['verts'][i]).to(dev)
                out = np.ascontiguousarray(renderer.render_mesh(v, out, color).astype(np.uint8))
            label(out, f'{name}  frame {fid}', 50)
            if here:
                ids = ', '.join(str(tid) + ('' if tr[tid]['fixed'] else ' (chua sua)') for tid, _ in here)
                label(out, f'track {ids}', 100)
            else:
                label(out, 'khong co track', 100)
            if marked:
                cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), (255, 0, 0), 12)
                label(out, 'LAP (WHAM mat dau, fit lai)' if lapped else args.mark_label, 150)
            panels.append(out)
        writer.append_data(np.hstack(panels))
        fid += 1
        if fid % 200 == 0:
            print(f'  frame {fid}/{n_video}')
    writer.close()
    print('Đã ghi', args.out)


if __name__ == '__main__':
    main()
