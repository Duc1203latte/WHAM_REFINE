"""[MỚI 2026-11-09] Bước 1 (cách mới): chọn trước / sau theo từng đoạn, dựa vào hướng đi và bàn chân.

Silhouette không phân biệt được người nhìn về camera hay quay lưng (2 giả thuyết: WHAM và soi gương qua
mặt phẳng vuông góc tia nhìn, xem core/pose_ops.py). Soi gương chỉ đảo thành phần theo tia nhìn của mọi
thứ, kể cả hướng mặt. Hai dấu hiệu đo được từ silhouette / WHAM cũng nằm đúng trên thành phần đó:

1. Hướng đi: người đi lại gần camera (chân đi xuống trong ảnh) thì thường đang nhìn về camera; đi ra xa thì
   thường quay lưng. Có thể sai khi người đi lùi, nên có trọng số riêng (--w-walk).
2. Bàn chân (phối cảnh): camera nhìn chếch xuống, phần chân gần camera nằm thấp hơn trong ảnh. Nhìn về
   camera thì mũi chân gần camera, quay lưng thì gót chân gần. So "điểm thấp nhất - cổ chân" (pixel, theo
   chiều dọc ảnh) của silhouette (cổ chân lấy từ keypoint 2D) với mesh của từng giả thuyết.

Người chỉ đổi từ nhìn thẳng sang quay lưng bằng cách xoay qua tư thế nghiêng, nơi 2 giả thuyết gần trùng
nhau. Nên: cắt track thành đoạn tại các frame nghiêng, mỗi đoạn chọn MỘT hướng (nhìn camera / quay lưng)
bằng cách cộng phiếu của các frame trong đoạn. WHAM cũng góp một phiếu nhỏ mỗi frame (--w-wham), nên đoạn
không có dấu hiệu nào sẽ theo đa số của WHAM trong đoạn.

Quy ước dấu: s = +1 nhìn về camera, s = -1 quay lưng.

Output (thư mục --out): wham_step1.pkl (format WHAM), front_back.csv, front_back.png.
"""
import argparse
import os
import sys

import cv2
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.silhouette import lowest_points                                              # noqa: E402
from core.wham_io import WhamTrack, estimate_R_wc, load_calib, load_smpl, load_wham, save_wham  # noqa: E402
from flips.detect_flips import HYP_NAMES, make_hypotheses                               # noqa: E402

COCO_ANKLES = [15, 16]     # cổ chân trái / phải trong keypoint COCO (ViTPose)
SMPL_ANKLES = [7, 8]


def horiz(x, up):
    """Bỏ thành phần theo trục up (..., 3)."""
    return x - (x @ up)[..., None] * up


def facing(poses, pelvis, up):
    """Hướng mặt so với camera cho từng giả thuyết.

    Trục mặt của SMPL là +z cơ thể. Lấy phần nằm ngang f_h và tia nhìn nằm ngang r_h (camera -> khung chậu).
    Trả (cos (K,N), |f_h| (K,N)): cos = f_h·r_h/|f_h|; cos < 0 là nhìn về camera, > 0 là quay lưng,
    gần 0 là nghiêng. |f_h| nhỏ: thân không đứng (nằm, cúi gập) nên hướng mặt không rõ.
    """
    r = horiz(pelvis, up)
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    cos, norm = [], []
    for p in poses:
        f = horiz(R.from_rotvec(p[:, :3]).apply([0.0, 0.0, 1.0]), up)
        n = np.linalg.norm(f, axis=-1)
        cos.append(np.einsum('ni,ni->n', f, r) / np.maximum(n, 1e-6))
        norm.append(n)
    return np.array(cos), np.array(norm)


def walk_vote(track, low_uv, K, verts0, up, fps, half_win, v_min):
    """Phiếu hướng đi cho từng frame (đơn vị s), và vận tốc theo tia nhìn u (m/s, > 0 là đi ra xa).

    Vị trí trên mặt đất lấy từ điểm thấp nhất của silhouette: chiếu ngược pixel lên mặt đất. Mặt đất là mặt
    phẳng X·up = g, g = trung vị độ cao (theo up) của đỉnh thấp nhất mesh WHAM. Chỉ cần chiều đi, nên sai
    số tỉ lệ của g không quan trọng. Điểm thấp nhất nhảy giữa hai chân khi bước, nên lọc trung vị 0.2 s và
    lấy vận tốc qua cửa sổ ±half_win giây.
    Phiếu = -sign(u) · min(1, (|u| - v_min) / v_min), bằng 0 khi |u| <= v_min.
    """
    n = track.n
    win = max(1, int(round(0.2 * fps)))
    uv = pd.DataFrame(low_uv[track.frame_ids]).rolling(win, center=True, min_periods=1).median().to_numpy()
    g = np.median((verts0 @ up).min(1))
    rays = np.c_[uv, np.ones(n)] @ np.linalg.inv(K).T
    du = rays @ up
    ok = du / np.linalg.norm(rays, axis=1) < -0.02                    # tia phải chúc xuống dưới chân trời
    X = rays * (g / np.where(ok, du, np.nan))[:, None]
    k = max(1, int(round(half_win * fps)))
    vel = np.full((n, 3), np.nan)
    vel[k:n - k] = (X[2 * k:] - X[:n - 2 * k]) / (2 * k / fps)
    r = horiz(np.where(np.isnan(X), 1.0, X), up)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    u = np.einsum('ni,ni->n', horiz(vel, up), r)
    vote = -np.sign(u) * np.clip((np.abs(u) - v_min) / v_min, 0, 1)
    return np.nan_to_num(vote), u


def foot_vote(track, low_uv, kp, verts, joints, K, s_hyp, side, height_px, sigma_rel, min_sep_px):
    """Phiếu bàn chân cho từng frame (đơn vị s).

    E = (hàng pixel của điểm thấp nhất) - (hàng pixel của cổ chân thấp hơn): silhouette dùng keypoint 2D,
    mesh dùng khớp cổ chân SMPL chiếu lên ảnh. Độ lệch cố định giữa keypoint và khớp SMPL (bias) ước lượng
    ở các frame nghiêng (2 giả thuyết trùng nhau, nên không thiên về bên nào).
    Phiếu cho giả thuyết 1 = clip((|e0| - |e1|) / sigma, -1, 1), sigma = sigma_rel · chiều cao bóng; đổi sang
    đơn vị s bằng hướng mặt của giả thuyết 1. Bằng 0 khi 2 giả thuyết chênh nhau < min_sep_px (không có
    thông tin) hoặc thiếu keypoint / silhouette.
    Trả (phiếu, E_sil, E_k (2,N)).
    """
    v_sil = low_uv[track.frame_ids, 1]
    a = np.where(kp[:, COCO_ANKLES, 2] > 0.5, kp[:, COCO_ANKLES, 1], np.nan)   # keypoint tin cậy thấp -> NaN
    E_sil = v_sil - np.fmax(a[:, 0], a[:, 1])                          # fmax bỏ qua NaN
    E = []
    for v, j in zip(verts, joints):                                    # hàng pixel = fy·y/z + cy
        y_low = (K[1, 1] * v[..., 1] / v[..., 2] + K[1, 2]).max(1)
        y_ank = (K[1, 1] * j[:, SMPL_ANKLES, 1] / j[:, SMPL_ANKLES, 2] + K[1, 2]).max(1)
        E.append(y_low - y_ank)
    E = np.array(E)
    side_ok = side & ~np.isnan(E_sil)
    bias = np.median(E[0, side_ok] - E_sil[side_ok]) if side_ok.sum() >= 5 else 0.0
    e = E - bias - E_sil[None]
    x = np.clip((np.abs(e[0]) - np.abs(e[1])) / (sigma_rel * height_px), -1, 1)
    x[np.abs(E[1] - E[0]) < min_sep_px] = 0.0
    return np.nan_to_num(x * s_hyp[1]), E_sil, E, bias


def segments(clear):
    """Các đoạn liên tục của frame rõ hướng (không nghiêng). Trả list (đầu, cuối+1)."""
    d = np.diff(np.r_[0, clear.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def assign(n, segs, seg_s, s_wham):
    """Hướng chọn s cho mọi frame. Frame trong đoạn: s của đoạn. Frame nghiêng giữa hai đoạn: nửa đầu theo
    đoạn trước, nửa sau theo đoạn sau (đổi hướng ở giữa vùng nghiêng). Không có đoạn nào: theo WHAM."""
    s = s_wham.copy()
    if not segs:
        return s
    for (a, b), v in zip(segs, seg_s):
        s[a:b] = v
    s[:segs[0][0]] = seg_s[0]
    s[segs[-1][1]:] = seg_s[-1]
    for (a0, b0), v0, (a1, b1), v1 in zip(segs[:-1], seg_s[:-1], segs[1:], seg_s[1:]):
        mid = (b0 + a1) // 2
        s[b0:mid] = v0
        s[mid:a1] = v1
    return s


def main():
    ap = argparse.ArgumentParser(description='Bước 1 (cách mới): chọn nhìn camera / quay lưng theo từng đoạn, '
                                             'dựa vào hướng đi và bàn chân.')
    ap.add_argument('--wham', required=True, help='pkl WHAM')
    ap.add_argument('--track', type=int, default=0)
    ap.add_argument('--silhouette', required=True, help='video silhouette đã đưa vào WHAM')
    ap.add_argument('--tracking', required=True, help='tracking_results*.pth của WHAM (lấy keypoint 2D cổ chân)')
    ap.add_argument('--calib', required=True, help='calib.txt (fx fy cx cy)')
    ap.add_argument('--out', required=True, help='thư mục output')
    ap.add_argument('--fps', type=float, default=None, help='mặc định: đọc từ video silhouette')
    ap.add_argument('--side-deg', type=float, default=30.0,
                    help='frame có hướng mặt cách tư thế nghiêng < mức này (°) coi là nghiêng: ranh giới đoạn')
    ap.add_argument('--min-horiz', type=float, default=0.5,
                    help='|phần nằm ngang của trục mặt| nhỏ hơn mức này (thân nằm / cúi gập) cũng coi là ranh giới')
    ap.add_argument('--w-walk', type=float, default=1.0, help='trọng số phiếu hướng đi (giảm nếu hay đi lùi)')
    ap.add_argument('--w-foot', type=float, default=1.0, help='trọng số phiếu bàn chân')
    ap.add_argument('--w-wham', type=float, default=0.1, help='trọng số phiếu của WHAM mỗi frame')
    ap.add_argument('--walk-win', type=float, default=0.5, help='nửa cửa sổ tính vận tốc đi (s)')
    ap.add_argument('--v-min', type=float, default=0.2, help='đi chậm hơn mức này (m/s, theo tia nhìn) thì không tính')
    ap.add_argument('--sigma-foot', type=float, default=0.05,
                    help='thang lệch bàn chân, theo tỉ lệ chiều cao bóng (nhỏ thì mỗi frame bỏ phiếu ±1 theo nhiễu; '
                         'thử trên video_2: 0.015 quá nhạy)')
    ap.add_argument('--min-sep', type=float, default=4.0,
                    help='2 giả thuyết chênh nhau ít hơn mức này (pixel) thì phiếu bàn chân bằng 0')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fps = args.fps or cv2.VideoCapture(args.silhouette).get(cv2.CAP_PROP_FPS)

    track = load_wham(args.wham, args.track)
    n, idx = track.n, np.arange(track.n)
    K = load_calib(args.calib)
    smpl = load_smpl(batch_size=n)
    poses, joints, verts = make_hypotheses(track, smpl)                 # (2,N,72), (2,N,24,3), (2,N,6890,3)
    R_wc, _ = estimate_R_wc(track)
    up = R_wc.inv().apply([0.0, 1.0, 0.0])                             # trục thẳng đứng trong hệ camera
    pelvis = joints[0, :, 0]

    # Hướng mặt của 2 giả thuyết; frame nghiêng / thân không đứng là ranh giới đoạn
    cos, fh = facing(poses, pelvis, up)
    s_hyp = -np.sign(cos)                                              # (2,N): +1 nhìn camera, -1 quay lưng
    clear = (np.abs(cos[0]) >= np.sin(np.radians(args.side_deg))) & (fh[0] >= args.min_horiz)

    # Hai dấu hiệu
    low_uv = lowest_points(args.silhouette)
    tr = joblib.load(args.tracking)[args.track]
    kp_all = np.asarray(tr['keypoints'])
    row = {int(f): i for i, f in enumerate(np.asarray(tr['frame_id']))}
    kp = np.full((n, 17, 3), np.nan)
    for i, f in enumerate(track.frame_ids):
        if int(f) in row:
            kp[i] = kp_all[row[int(f)]]
    height_px = np.nanmedian(low_uv[track.frame_ids, 1] - kp[:, 0, 1]) if np.isfinite(kp[:, 0, 1]).any() else 500.0
    v_walk, u = walk_vote(track, low_uv, K, verts[0], up, fps, args.walk_win, args.v_min)
    v_foot, E_sil, E, bias = foot_vote(track, low_uv, kp, verts, joints, K, s_hyp, ~clear, height_px,
                                       args.sigma_foot, args.min_sep)
    vote = args.w_walk * v_walk + args.w_foot * v_foot + args.w_wham * s_hyp[0]

    # Mỗi đoạn một hướng
    segs = segments(clear)
    seg_s = [1 if vote[a:b].sum() > 0 else -1 for a, b in segs]
    s = assign(n, segs, seg_s, s_hyp[0])
    hyp = np.where(s_hyp[0] == s, 0, 1)
    seg_id = np.full(n, -1)
    for k, (a, b) in enumerate(segs):
        seg_id[a:b] = k

    # pkl format WHAM: gốc world = R_wc cố định · gốc camera (như detect_flips.py)
    new_pose = poses[hyp, idx]
    fixed = WhamTrack(**track.to_dict())
    fixed.pose = new_pose.astype(np.float32)
    fixed.pose_world = fixed.pose.copy()
    fixed.pose_world[:, :3] = (R_wc * R.from_rotvec(new_pose[:, :3])).as_rotvec()
    fixed.verts = verts[hyp, idx].astype(np.float32)
    save_wham(os.path.join(args.out, 'wham_step1.pkl'), {args.track: fixed})

    name_s = {1: 'nhin_camera', -1: 'quay_lung'}
    df = pd.DataFrame({
        'frame': track.frame_ids,
        'doan': seg_id,                                               # -1: frame nghiêng (ranh giới)
        'cos_wham': cos[0].round(2),                                  # < 0 nhìn camera, > 0 quay lưng
        'wham': [name_s[int(x)] for x in s_hyp[0]],
        'chon': [name_s[int(x)] for x in s],
        'gia_thuyet': [HYP_NAMES[h] for h in hyp],
        'sua': hyp == 1,
        'van_toc_tia_m_s': np.round(u, 2),                            # > 0 đi ra xa camera
        'phieu_di': v_walk.round(2),
        'chan_sil_px': np.round(E_sil, 1),
        'chan_wham_px': np.round(E[0] - bias, 1),
        'chan_soi_guong_px': np.round(E[1] - bias, 1),
        'phieu_chan': v_foot.round(2),
        'phieu_tong': vote.round(2),
    })
    df.to_csv(os.path.join(args.out, 'front_back.csv'), index=False)
    plot(df, segs, seg_s, os.path.join(args.out, 'front_back.png'))

    print(f'{n} frame, fps {fps:g}; frame nghiêng / không rõ: {(~clear).sum()}; bias bàn chân {bias:+.1f} px')
    print('Đoạn (frame video): WHAM nhìn camera/quay lưng | tổng phiếu đi, chân, WHAM -> chọn')
    for (a, b), v in zip(segs, seg_s):
        sw = s_hyp[0, a:b]
        print(f'  {track.frame_ids[a]:5d}-{track.frame_ids[b - 1]:5d} ({b - a:3d} frame): '
              f'{(sw > 0).sum():3d}/{(sw < 0).sum():3d} | {args.w_walk * v_walk[a:b].sum():+6.1f} '
              f'{args.w_foot * v_foot[a:b].sum():+6.1f} {args.w_wham * sw.sum():+5.1f} -> {name_s[v]}')
    print(f'Đổi so với WHAM: {(hyp == 1).sum()} frame; đổi giả thuyết giữa 2 frame liền nhau: '
          f'WHAM tự lật {(np.diff(s_hyp[0]) != 0).sum()} lần, sau sửa {(np.diff(s) != 0).sum()} lần')


def plot(df, segs, seg_s, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f = df.frame.to_numpy()
    fig, ax = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    for a_ in ax:
        for (a, b), v in zip(segs, seg_s):
            a_.axvspan(f[a], f[b - 1], color='tab:green' if v > 0 else 'tab:red', alpha=0.12, lw=0)
    ax[0].plot(f, -df.cos_wham, '.-', ms=3, color='gray', label='WHAM (+1 nhìn camera, -1 quay lưng)')
    s_new = np.where(df.chon == 'nhin_camera', 1, -1) * np.abs(df.cos_wham)
    ax[0].plot(f, s_new, '.', ms=4, color='tab:blue', label='sau sửa')
    ax[0].axhline(0, color='k', lw=0.5)
    ax[0].set_ylabel('hướng mặt (cos)')
    ax[0].legend(loc='upper right')
    ax[0].set_title('Nền xanh: đoạn chọn nhìn camera, nền đỏ: đoạn chọn quay lưng, trắng: frame nghiêng')
    ax[1].plot(f, df.phieu_di, '.-', ms=3, label='phiếu hướng đi')
    ax[1].plot(f, df.phieu_chan, '.-', ms=3, label='phiếu bàn chân')
    ax[1].axhline(0, color='k', lw=0.5)
    ax[1].set_ylabel('phiếu (+ nhìn camera)')
    ax[1].legend(loc='upper right')
    ax[2].plot(f, df.van_toc_tia_m_s, '.-', ms=3, color='tab:purple')
    ax[2].axhline(0, color='k', lw=0.5)
    ax[2].set_ylabel('vận tốc theo tia nhìn (m/s)\n> 0: đi ra xa')
    ax[2].set_xlabel('frame')
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == '__main__':
    main()
