"""Chọn "nhìn camera" hay "quay lưng" cho từng đoạn của một track (vấn đề trước / sau).

Silhouette không phân biệt được người nhìn về camera hay quay lưng (2 giả thuyết: WHAM và soi gương,
core/hypotheses.py). Script:
    1. tính hướng mặt của 2 giả thuyết; frame nghiêng / thân không đứng là ranh giới đoạn;
    2. tính phiếu mỗi frame: hướng đi, bàn chân, WHAM (phiếu nhỏ), info.json nếu có (front_back/votes.py);
    3. mỗi đoạn chọn một hướng theo tổng phiếu, gán cho cả track, chọn giả thuyết tương ứng từng frame;
    4. lưu wham_step1.pkl (format WHAM), front_back.csv, front_back.png; in phiếu từng đoạn.

Thường chạy SAU rotation/fix_rotation.py (hướng thân đã mượt nên ranh giới đoạn là lúc người nghiêng thật).
Clip có info.json thì fix_rotation đã chọn được trước / sau, không cần bước này (xem run_clip.py).

Ví dụ:
    python front_back/front_back.py --wham output/<clip>/track_0/A/wham_step2.pkl --track 0 \\
        --silhouette <sil.mp4> --tracking <tracking_results.pth> --calib calib.txt --out output/<clip>/track_0/AB
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.geometry import facing, parse_ranges, vertical_axis                         # noqa: E402
from core.hypotheses import HYP_NAMES, make_hypotheses                                # noqa: E402
from core.info import load_info                                                       # noqa: E402
from core.plot_style import C, figure                                                 # noqa: E402
from core.silhouette import lowest_points                                             # noqa: E402
from core.wham_io import (estimate_R_wc, load_calib, load_keypoints2d, load_smpl,     # noqa: E402
                          load_wham, save_wham, with_new_pose)
from front_back.votes import assign, foot_vote, info_vote, segments, walk_vote       # noqa: E402

NAME_S = {1: 'nhin_camera', -1: 'quay_lung'}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Chọn nhìn camera / quay lưng theo từng đoạn (hướng đi, bàn chân, info).')
    ap.add_argument('--wham', required=True, help='pkl WHAM (thường là wham_step2.pkl của fix_rotation)')
    ap.add_argument('--track', type=int, default=0)
    ap.add_argument('--silhouette', required=True, help='video silhouette đã đưa vào WHAM')
    ap.add_argument('--tracking', required=True, help='tracking_results*.pth của WHAM (lấy keypoint 2D cổ chân)')
    ap.add_argument('--calib', required=True, help='calib.txt (fx fy cx cy)')
    ap.add_argument('--out', required=True, help='thư mục output')
    ap.add_argument('--fps', type=float, default=None, help='mặc định: đọc từ video silhouette')
    ap.add_argument('--side-deg', type=float, default=30.0,
                    help='frame có hướng mặt cách tư thế nghiêng < mức này (°) coi là nghiêng: ranh giới đoạn')
    ap.add_argument('--min-horiz', type=float, default=0.5,
                    help='|phần nằm ngang của trục mặt| nhỏ hơn mức này (thân nằm / cúi gập) cũng là ranh giới')
    ap.add_argument('--w-walk', type=float, default=1.0, help='trọng số phiếu hướng đi (giảm nếu hay đi lùi)')
    ap.add_argument('--w-foot', type=float, default=1.0, help='trọng số phiếu bàn chân')
    ap.add_argument('--w-wham', type=float, default=0.1, help='trọng số phiếu của WHAM mỗi frame')
    ap.add_argument('--walk-win', type=float, default=0.5, help='nửa cửa sổ tính vận tốc đi (s)')
    ap.add_argument('--v-min', type=float, default=0.2, help='đi chậm hơn mức này (m/s, theo tia nhìn) thì không tính')
    ap.add_argument('--sigma-foot', type=float, default=0.05,
                    help='thang lệch bàn chân theo tỉ lệ chiều cao bóng (nhỏ quá thì mỗi frame bỏ phiếu ±1 theo nhiễu)')
    ap.add_argument('--min-sep', type=float, default=4.0,
                    help='2 giả thuyết chênh nhau ít hơn mức này (pixel) thì phiếu bàn chân bằng 0')
    ap.add_argument('--info', default=None, help='file <clip>_info.json (hướng mặt từ RGB). Mặc định: không dùng')
    ap.add_argument('--w-info', type=float, default=1.0, help='trọng số phiếu info (mỗi frame: w_info · yaw_conf · ±1)')
    ap.add_argument('--info-min-conf', type=float, default=0.5, help='yaw_conf nhỏ hơn mức này thì bỏ frame đó')
    ap.add_argument('--info-off', default=None,
                    help='"đầu-cuối,..." (frame video): coi như không có info ở các đoạn này (thử giấu info)')
    args = ap.parse_args(argv)
    if args.fps is None:
        args.fps = cv2.VideoCapture(args.silhouette).get(cv2.CAP_PROP_FPS)
    return args


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    # 2 giả thuyết (pose, khớp, mesh) và trục dọc
    track = load_wham(args.wham, args.track)
    n, idx = track.n, np.arange(track.n)
    K = load_calib(args.calib)
    smpl = load_smpl(batch_size=n)
    poses, joints, verts = make_hypotheses(track, smpl)                 # (2,N,72), (2,N,24,3), (2,N,6890,3)
    R_wc, _ = estimate_R_wc(track)
    up = vertical_axis(R_wc)
    pelvis = joints[0, :, 0]

    # Hướng mặt của 2 giả thuyết; frame nghiêng / thân không đứng là ranh giới đoạn
    cos, fh = facing(poses, pelvis, up)
    s_hyp = -np.sign(cos)                                              # (2, N): +1 nhìn camera, -1 quay lưng
    clear = (np.abs(cos[0]) >= np.sin(np.radians(args.side_deg))) & (fh[0] >= args.min_horiz)

    # Phiếu từng frame
    low_uv = lowest_points(args.silhouette)
    kp = load_keypoints2d(args.tracking, args.track, track.frame_ids)
    height_px = np.nanmedian(low_uv[track.frame_ids, 1] - kp[:, 0, 1]) if np.isfinite(kp[:, 0, 1]).any() else 500.0
    v_walk, u = walk_vote(track, low_uv, K, verts[0], up, args.fps, args.walk_win, args.v_min)
    v_foot, E_sil, E, bias = foot_vote(track, low_uv, kp, verts, joints, K, s_hyp, ~clear, height_px,
                                       args.sigma_foot, args.min_sep)
    v_info = np.zeros(n)
    if args.info:
        v_info = info_vote(load_info(args.info, track.frame_ids, args.info_min_conf, parse_ranges(args.info_off)))
    vote = args.w_walk * v_walk + args.w_foot * v_foot + args.w_wham * s_hyp[0] + args.w_info * v_info

    # Mỗi đoạn một hướng, rồi chọn giả thuyết từng frame
    segs = segments(clear)
    seg_s = [1 if vote[a:b].sum() > 0 else -1 for a, b in segs]
    s = assign(n, segs, seg_s, s_hyp[0])
    hyp = np.where(s_hyp[0] == s, 0, 1)
    seg_id = np.full(n, -1)
    for k, (a, b) in enumerate(segs):
        seg_id[a:b] = k

    save_wham(os.path.join(args.out, 'wham_step1.pkl'),
              {args.track: with_new_pose(track, poses[hyp, idx], verts[hyp, idx], R_wc)})

    df = pd.DataFrame({
        'frame': track.frame_ids,
        'doan': seg_id,                                               # -1: frame nghiêng (ranh giới)
        'cos_wham': cos[0].round(2),                                  # < 0 nhìn camera, > 0 quay lưng
        'wham': [NAME_S[int(x)] for x in s_hyp[0]],
        'chon': [NAME_S[int(x)] for x in s],
        'gia_thuyet': [HYP_NAMES[h] for h in hyp],
        'sua': hyp == 1,
        'van_toc_tia_m_s': np.round(u, 2),                            # > 0 đi ra xa camera
        'phieu_di': v_walk.round(2),
        'chan_sil_px': np.round(E_sil, 1),
        'chan_wham_px': np.round(E[0] - bias, 1),
        'chan_soi_guong_px': np.round(E[1] - bias, 1),
        'phieu_chan': v_foot.round(2),
        'phieu_info': v_info.round(2),
        'phieu_tong': vote.round(2),
    })
    df.to_csv(os.path.join(args.out, 'front_back.csv'), index=False)
    plot(df, segs, seg_s, os.path.join(args.out, 'front_back.png'))

    print(f'{n} frame, fps {args.fps:g}; frame nghiêng / không rõ: {(~clear).sum()}; bias bàn chân {bias:+.1f} px')
    print('Đoạn (frame video): WHAM nhìn camera/quay lưng | tổng phiếu đi, chân, WHAM, info -> chọn')
    for (a, b), v in zip(segs, seg_s):
        sw = s_hyp[0, a:b]
        print(f'  {track.frame_ids[a]:5d}-{track.frame_ids[b - 1]:5d} ({b - a:3d} frame): '
              f'{(sw > 0).sum():3d}/{(sw < 0).sum():3d} | {args.w_walk * v_walk[a:b].sum():+6.1f} '
              f'{args.w_foot * v_foot[a:b].sum():+6.1f} {args.w_wham * sw.sum():+5.1f} '
              f'{args.w_info * v_info[a:b].sum():+6.1f} -> {NAME_S[v]}')
    print(f'Đổi so với WHAM: {(hyp == 1).sum()} frame; đổi giả thuyết giữa 2 frame liền nhau: '
          f'WHAM tự lật {(np.diff(s_hyp[0]) != 0).sum()} lần, sau sửa {(np.diff(s) != 0).sum()} lần')


def plot(df, segs, seg_s, path):
    """front_back.png: hướng mặt trước / sau sửa, phiếu từng frame, vận tốc theo tia nhìn.

    Nền xanh: đoạn chọn nhìn camera, nền đỏ: đoạn chọn quay lưng, trắng: frame nghiêng.
    """
    f = df.frame.to_numpy()
    fig, ax = figure(3, (14, 9))
    for a_ in ax:
        for (a, b), v in zip(segs, seg_s):
            a_.axvspan(f[a], f[b - 1], color=C['aqua'] if v > 0 else C['red'], alpha=0.12, lw=0)
    ax[0].plot(f, -df.cos_wham, '.-', ms=3, color=C['muted'], label='trước (+1 nhìn camera, -1 quay lưng)')
    s_new = np.where(df.chon == 'nhin_camera', 1, -1) * np.abs(df.cos_wham)
    ax[0].plot(f, s_new, '.', ms=4, color=C['blue'], label='sau sửa')
    ax[0].axhline(0, color=C['muted'], lw=0.5)
    ax[0].set_ylabel('hướng mặt (cos)')
    ax[0].legend(frameon=False, loc='upper right')
    ax[0].set_title('Nền xanh: đoạn chọn nhìn camera, nền đỏ: đoạn chọn quay lưng, trắng: frame nghiêng', loc='left')
    ax[1].plot(f, df.phieu_di, '.-', ms=3, color=C['blue'], label='phiếu hướng đi')
    ax[1].plot(f, df.phieu_chan, '.-', ms=3, color=C['orange'], label='phiếu bàn chân')
    if (df.phieu_info != 0).any():
        ax[1].plot(f, df.phieu_info, '.-', ms=3, color=C['aqua'], label='phiếu info')
    ax[1].axhline(0, color=C['muted'], lw=0.5)
    ax[1].set_ylabel('phiếu (+ nhìn camera)')
    ax[1].legend(frameon=False, loc='upper right')
    ax[2].plot(f, df.van_toc_tia_m_s, '.-', ms=3, color=C['muted'])
    ax[2].axhline(0, color=C['muted'], lw=0.5)
    ax[2].set_ylabel('vận tốc theo tia nhìn (m/s)\n> 0: đi ra xa')
    ax[2].set_xlabel('frame')
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == '__main__':
    main()
