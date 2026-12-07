"""[MỚI 2026-12-01] Bước C: làm mượt một track (sau bước A / B) cho mesh bớt giật.

Làm 3 việc:
1. Betas cố định = trung vị cả track (WHAM cho betas đổi theo frame nên người phình / co).
2. 24 phép quay (gốc trong hệ camera + 23 khớp): bỏ đột biến rồi lọc thông thấp (stabilize/filters.py).
3. Vị trí khung chậu (hệ camera): lọc theo vị trí trên ảnh (--cutoff) và độ sâu (--cutoff-depth, mạnh hơn).
   trans_world lọc cùng --cutoff, giữ khung chậu world như WHAM khi đổi betas.
Mesh dựng lại từ SMPL(pose mới, betas cố định) đặt ở khung chậu mới. Hướng gốc world tính lại bằng R_wc cố định.

Ra:
    wham_stable.pkl   format WHAM
    stabilize.csv     theo frame: số khớp đột biến đã thay, góc đổi lớn nhất, khung chậu dịch bao nhiêu
In ra chỉ số độ giật trước / sau (core/jitter.py).

Ví dụ:
    python stabilize/stabilize.py --wham output/<clip>/track_0/A/wham_step2.pkl --track 0 \\
        --silhouette <sil.mp4> --out output/<clip>/track_0/C
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.jitter import format_stats, jitter_stats                                         # noqa: E402
from core.wham_io import (SMPL_JOINT_NAMES, estimate_R_wc, joints_from_verts, load_smpl,   # noqa: E402
                          load_wham, save_wham, smpl_forward, with_new_pose)
from core.wham_io import depth_for_betas                                                   # noqa: E402  [MỚI 2026-12-01]
from stabilize.filters import lowpass, smooth_position, smooth_rotations                   # noqa: E402

CHUNK = 256          # số frame mỗi lần chạy SMPL (giảm RAM)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Bước C: làm mượt một track (betas cố định, bỏ đột biến, lọc thông thấp).')
    ap.add_argument('--wham', required=True, help='pkl (WHAM gốc hoặc đã sửa ở bước A / B)')
    ap.add_argument('--track', type=int, default=0)
    ap.add_argument('--out', required=True, help='thư mục output')
    ap.add_argument('--silhouette', default=None, help='video silhouette, chỉ để đọc fps')
    ap.add_argument('--fps', type=float, default=None, help='mặc định: đọc từ --silhouette')
    ap.add_argument('--cutoff', type=float, default=6.0, help='tần số cắt cho phép quay và vị trí trên ảnh (Hz)')
    ap.add_argument('--cutoff-depth', type=float, default=2.0, help='tần số cắt cho độ sâu khung chậu (Hz)')
    ap.add_argument('--spike-deg', type=float, default=20.0,
                    help='khớp lệch hơn mức này so với trung vị 5 frame thì coi là đột biến (°); 0 = tắt')
    ap.add_argument('--no-root', action='store_true', help='không lọc hướng gốc (giữ đúng kết quả bước A)')
    args = ap.parse_args(argv)
    if args.fps is None:
        if not args.silhouette:
            ap.error('cần --fps hoặc --silhouette')
        args.fps = cv2.VideoCapture(args.silhouette).get(cv2.CAP_PROP_FPS)
    return args


def stabilize(track, smpl, args):
    """Làm mượt một track. Trả (track mới, bảng theo frame, pelvis cũ, pelvis mới)."""
    n = track.n
    R_wc, _ = estimate_R_wc(track)
    pelvis = joints_from_verts(track.verts, smpl)[:, 0]
    j0_old = pelvis - track.trans                                        # khớp gốc của SMPL khi trans = 0

    # 1. betas cố định
    betas = np.repeat(np.median(track.betas, 0, keepdims=True), n, 0)
    # [MỚI 2026-12-01] đổi betas thì dời độ sâu theo tỉ lệ chiều cao cơ thể, để người giữ nguyên cỡ trên ảnh
    pelvis0 = pelvis
    pelvis = depth_for_betas(smpl, pelvis0, track.betas, betas[0])

    # 2. phép quay
    rv = track.pose.reshape(n, 24, 3).astype(float)
    sel = slice(1, 24) if args.no_root else slice(0, 24)
    new_rv = rv.copy()
    spikes = np.zeros((n, 24), bool)
    change = np.zeros((n, 24))
    new_rv[:, sel], spikes[:, sel], change[:, sel] = smooth_rotations(rv[:, sel], args.fps, args.cutoff,
                                                                      args.spike_deg)
    pose = new_rv.reshape(n, 72)

    # 3. vị trí
    new_pelvis = smooth_position(pelvis, args.fps, args.cutoff, args.cutoff_depth)
    v, j = smpl_forward(smpl, pose, betas, CHUNK)
    j0 = j[:, 0]
    verts = v + (new_pelvis - j0)[:, None]
    out = with_new_pose(track, pose, verts, R_wc)
    out.betas = betas.astype(np.float32)
    out.trans = (new_pelvis - j0).astype(np.float32)
    # khung chậu world = trans_world + j0: lọc khung chậu world rồi trừ j0 của betas mới
    out.trans_world = (lowpass(track.trans_world + j0_old, args.cutoff, args.fps) - j0).astype(np.float32)

    df = pd.DataFrame({
        'frame': track.frame_ids,
        'sua': spikes.any(1),
        'so_khop_dot_bien': spikes.sum(1),
        'khop_dot_bien': [','.join(SMPL_JOINT_NAMES[k] for k in np.flatnonzero(s)) for s in spikes],
        'doi_goc_max_deg': change.max(1).round(1),
        'khop_doi_nhieu_nhat': [SMPL_JOINT_NAMES[k] for k in change.argmax(1)],
        'khung_chau_dich_mm': (np.linalg.norm(new_pelvis - pelvis0, axis=1) * 1000).round(1),
    })
    return out, df, pelvis0, new_pelvis


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    track = load_wham(args.wham, args.track)
    smpl = load_smpl(batch_size=1)
    out, df, pelvis, new_pelvis = stabilize(track, smpl, args)
    save_wham(os.path.join(args.out, 'wham_stable.pkl'), {args.track: out})
    df.to_csv(os.path.join(args.out, 'stabilize.csv'), index=False)

    print(f'Track {args.track}: {track.n} frame, fps {args.fps:g}, cutoff {args.cutoff:g} Hz, '
          f'độ sâu {args.cutoff_depth:g} Hz, đột biến > {args.spike_deg:g}°')
    print('  trước: ' + format_stats(jitter_stats(track.pose, pelvis, track.betas, args.fps)))
    print('  sau  : ' + format_stats(jitter_stats(out.pose, new_pelvis, out.betas, args.fps)))
    print(f'  ô khớp đột biến đã thay: {int(df["so_khop_dot_bien"].sum())} (ở {int(df["sua"].sum())} frame); '
          f'góc đổi trung vị {np.median(df["doi_goc_max_deg"]):.1f}°, p99 {np.percentile(df["doi_goc_max_deg"], 99):.1f}°; '
          f'khung chậu dịch trung vị {np.median(df["khung_chau_dich_mm"]):.0f} mm, '
          f'p99 {np.percentile(df["khung_chau_dich_mm"], 99):.0f} mm')


if __name__ == '__main__':
    main()
