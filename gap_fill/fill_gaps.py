"""[MỚI 2026-12-01] Nối các track thành người và lấp các frame mất dấu (WHAM không có pose).

Các bước:
    1. Đọc mọi track trong pkl (thường là kết quả bước A của mọi track, gộp lại).
    2. Nối track thành người (gap_fill/link.py).
    3. Mỗi khoảng trống của một người:
         - ngắn (<= --short-gap frame): nội suy (SLERP khớp, tịnh tiến tuyến tính);
         - dài: fit SMPL theo keypoint 2D của info + silhouette + prior + độ mượt (gap_fill/fit.py).
    4. Ghép thành một track liền mạch cho mỗi người.

Ra:
    wham_filled.pkl   {id người (= track đầu tiên của người đó): track}, format WHAM. Hướng gốc world tính bằng R_wc của
                      track dài nhất; trans_world đặt gốc ở camera (các track WHAM có hệ world riêng, không ghép được)
    fill_gaps.csv     theo frame: người, nguồn (id track / "lap_fit" / "noi_suy"), lệch keypoint info (px), IoU
    fill_gaps.txt     tóm tắt (cũng in ra màn hình)

Kiểm chứng (--holdout TID:ĐẦU-CUỐI): giấu các frame ĐẦU..CUỐI của track TID (cắt track làm hai), lấp lại, rồi so phần
lấp với pose đã giấu (MPJPE / PA-MPJPE 3D, lệch hướng gốc, lệch khung chậu) và với cách chỉ nội suy.

Ví dụ:
    python gap_fill/fill_gaps.py --wham output/<clip>/wham_A.pkl --silhouette <sil.mp4> --calib calib.txt \\
        --info <clip>_info.json --out output/<clip>/nguoi
    python gap_fill/fill_gaps.py --wham <pkl track 1> --holdout 1:1340-1390 ... --out output/<clip>/thu_lap
"""
import argparse
import os
import sys
import time
from types import SimpleNamespace

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.geometry import heading_basis, vertical_axis                                    # noqa: E402
from core.info import load_info, load_info_keypoints, read_info                           # noqa: E402
from core.metrics import mpjpe, pa_mpjpe                                                  # noqa: E402
from core.wham_io import (WhamTrack, estimate_R_wc, joints_from_verts, load_calib,        # noqa: E402
                          load_smpl, save_wham, smpl_forward)
from core.geometry import wrap                                                            # noqa: E402
from core.info import COCO_SMPL                                                           # noqa: E402
from core.wham_io import depth_for_betas, project                                         # noqa: E402
from gap_fill.fit import FACE_VERTS, fit_gap, init_gap                                    # noqa: E402
from gap_fill.keypoints import COCO_FLIP, consistent_lr                                   # noqa: E402
from gap_fill.link import gaps_of, link_tracks                                            # noqa: E402

K_FIX = 3            # số frame cố định mỗi bên khoảng trống
# Chi phí đổi nhãn trái / phải ở frame info chắc nhìn thẳng / quay lưng (× yaw_conf). Đặt 0: thử 0.3 trên video_5
# (--holdout 1:1350-1394) thì không đổi nhãn frame nào, tay giơ lên không fit được; lỗi quay ra sau lưng ở đoạn
# 1716–1782 là do soi gương hướng info, không phải do đổi nhãn (đã bỏ soi gương).
KEEP_FRONT = 0.0


def idx_safe(idx):
    """Chỉ số dòng info (None -> -1, reindex ra NaN)."""
    return [-1 if k is None else k for k in idx]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Nối track thành người và lấp các frame mất dấu bằng fit SMPL.')
    ap.add_argument('--wham', required=True, help='pkl nhiều track (format WHAM), thường là kết quả bước A gộp lại')
    ap.add_argument('--silhouette', required=True, help='video silhouette')
    ap.add_argument('--calib', required=True, help='calib.txt')
    ap.add_argument('--info', default=None, help='<clip>_info.json (keypoint + hướng mặt từ RGB). Không có: chỉ '
                                                'dùng silhouette')
    ap.add_argument('--out', required=True, help='thư mục output')
    ap.add_argument('--fps', type=float, default=None, help='mặc định: đọc từ video')
    ap.add_argument('--max-gap', type=float, default=5.0, help='khoảng trống dài nhất được nối (giây)')
    ap.add_argument('--short-gap', type=int, default=5, help='khoảng <= số frame này chỉ nội suy, không fit')
    ap.add_argument('--iters', default='150,300,300', help='số vòng tối ưu giai đoạn 1, 2, 3 (gap_fill/fit.py: STAGES)')
    ap.add_argument('--size', type=int, default=160, help='cỡ ảnh render silhouette (px, vùng cắt quanh người)')
    ap.add_argument('--holdout', default=None, help='kiểm chứng: "TID:ĐẦU-CUỐI" giấu các frame này của track TID')
    ap.add_argument('--weights', default=None, help='đổi trọng số loss, ví dụ "smooth=0.01,gmm=0" (mặc định: gap_fill/fit.py W_DEFAULT)')
    ap.add_argument('--lr-mode', choices=['relabel', 'min'], default='relabel', help='xử lý nhãn trái / phải của keypoint info: relabel = sắp lại cả khoảng bằng Viterbi (gap_fill/keypoints.py); min = mỗi frame loss tự lấy min giữa ghép thường và ghép đổi')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args(argv)
    if args.fps is None:
        args.fps = cv2.VideoCapture(args.silhouette).get(cv2.CAP_PROP_FPS)
    args.iters = tuple(int(x) for x in args.iters.split(','))
    args.weights = {k: float(v) for k, v in (x.split('=') for x in args.weights.split(','))} if args.weights else None
    return args


# ----------------------------------------------------------------------------------------------- dữ liệu

def load_all(path):
    """Mọi track của pkl -> dict {tid: WhamTrack}."""
    data = joblib.load(path)
    return {tid: WhamTrack(**{k: np.asarray(d[k]) for k in WhamTrack.KEYS}) for tid, d in data.items()}


def sub_track(t, sel):
    """Track con gồm các dòng `sel`."""
    return WhamTrack(**{k: getattr(t, k)[sel] for k in WhamTrack.KEYS})


def apply_holdout(tracks, spec):
    """Cắt track TID làm hai quanh đoạn giấu. Trả (tracks mới, tid, frame giấu, track phần giấu)."""
    tid, rng = spec.split(':')
    tid = int(tid)
    f0, f1 = (int(x) for x in rng.split('-'))
    t = tracks[tid]
    fr = t.frame_ids.astype(int)
    hid = (fr >= f0) & (fr <= f1)
    new = dict(tracks)
    new[tid] = sub_track(t, fr < f0)
    new[tid * 1000 + 999] = sub_track(t, fr > f1)          # id tạm cho nửa sau
    return new, tid, fr[hid], sub_track(t, hid)


def read_masks_full(video, f0, f1):
    """Mask bóng người (pixel tối) độ phân giải gốc, các frame f0..f1. Trả (M, H, W) bool."""
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    out = []
    for _ in range(f1 - f0 + 1):
        ok, im = cap.read()
        if not ok:
            raise RuntimeError(f'Không đọc được frame {f0 + len(out)} của {video}')
        out.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) < 128)
    return np.array(out)


def crop_masks(masks, K, S, pad=0.3):
    """Vùng cắt vuông quanh người (hợp mọi frame), thu về S x S. Trả (masks (M, S, S) float, K_crop (3, 3))."""
    ys, xs = np.nonzero(masks.any(0))
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = int(np.ceil(max(xs.ptp(), ys.ptp()) * (1 + pad)))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    H, W = masks.shape[1:]
    padded = np.zeros((len(masks), side, side), np.float32)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + side, W), min(y0 + side, H)
    padded[:, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = masks[:, sy0:sy1, sx0:sx1]
    out = np.stack([cv2.resize(m, (S, S), interpolation=cv2.INTER_AREA) for m in padded])
    s = S / side
    K_crop = np.array([[K[0, 0] * s, 0, (K[0, 2] - x0) * s], [0, K[1, 1] * s, (K[1, 2] - y0) * s], [0, 0, 1]])
    return out, K_crop


def rest_pelvis(smpl, betas):
    """Vị trí khớp gốc của SMPL(betas) khi trans = 0 (không phụ thuộc pose). (3,)"""
    _, j = smpl_forward(smpl, np.zeros((1, 72)), betas[None])
    return j[0, 0]


def to_person_betas(t, betas, j0, smpl_cpu):
    """Track t đổi sang betas chung của người (10,): độ sâu dời theo tỉ lệ chiều cao (core/wham_io.py:
    depth_for_betas) để giữ cỡ trên ảnh, mesh dựng lại. Không làm vậy thì độ sâu nhảy giữa các track (video_5:
    5.5 m -> 6.6 m) và khoảng lấp nối hai đầu lệch nhau."""
    pelvis = joints_from_verts(t.verts, smpl_cpu)[:, 0]
    pelvis = depth_for_betas(smpl_cpu, pelvis, t.betas, betas)
    B = np.repeat(betas[None], t.n, 0)
    v, _ = smpl_forward(smpl_cpu, t.pose, B, chunk=256)
    trans = pelvis - j0
    return WhamTrack(frame_ids=t.frame_ids, pose=t.pose, pose_world=t.pose_world, trans=trans,
                     trans_world=t.trans_world, betas=B, verts=(v + trans[:, None]).astype(np.float32))


def boundary(t, side, betas, j0, smpl_cpu):
    """K_FIX frame ở mép track t (side 'end' | 'start'), tịnh tiến tính lại cho betas của người."""
    sel = slice(-K_FIX, None) if side == 'end' else slice(0, K_FIX)
    pelvis = joints_from_verts(t.verts[sel], smpl_cpu)[:, 0]
    return SimpleNamespace(pose=t.pose[sel].astype(np.float64), trans=pelvis - j0)


# ----------------------------------------------------------------------------------------------- một khoảng

def model_points(smpl_cpu, pose, trans, betas, K):
    """17 điểm COCO của mô hình (mặt = đỉnh mesh, còn lại = khớp SMPL) chiếu lên ảnh. pose (B, 72) -> (B, 17, 2)."""
    v, _ = smpl_forward(smpl_cpu, pose, np.repeat(betas[None], len(pose), 0))
    v = v + trans[:, None]
    j = joints_from_verts(v, smpl_cpu)
    return project(np.concatenate([v[:, FACE_VERTS], j[:, COCO_SMPL[:, 1]]], 1), K)


def make_gap(args, tracks, a, b, f0, f1, betas, j0, smpl_cpu, geom, K, info_cache):
    """Dữ liệu cho fit_gap của khoảng f0..f1 giữa track a và b."""
    M = f1 - f0 + 1
    g = SimpleNamespace(left=boundary(tracks[a], 'end', betas, j0, smpl_cpu),
                        right=boundary(tracks[b], 'start', betas, j0, smpl_cpu), betas=betas, K=K, S=args.size,
                        up=geom.up, e1=geom.e1, e2=geom.e2)
    frames = np.arange(f0, f1 + 1)
    if args.info:
        info = load_info(args.info, frames, min_conf=0.5)
        g.info_th, g.info_w = info['heading'], info['w']
        g.kp = load_info_keypoints(args.info, frames)
        df = info_cache['df']
        row = {int(f): i for i, f in enumerate(df['frame'])}
        idx = [row.get(int(f)) for f in frames]
        g.bbox_h = np.array([np.nan if k is None else df['bbox_y2'].iat[k] - df['bbox_y1'].iat[k] for k in idx])
        # Sắp lại nhãn trái / phải của keypoint cho cả khoảng (gap_fill/keypoints.py), neo vào mô hình ở hai đầu.
        # Frame info chắc chắn nhìn thẳng / quay lưng: bộ dò keypoint ít nhầm trái / phải, nên đổi nhãn bị phạt.
        # Frame đổi nhãn thì bỏ hướng info (trọng số 0): hướng mặt từ info không đi theo nhãn tay chân (thử soi gương
        # hướng info thì video_5 frame 1753–1782 bị quay ra sau lưng dù info nhìn camera với độ tin 0.99).
        # Sau bước này không lấy min theo ghép đổi từng frame nữa (g.swap = False): cách đó cho mỗi frame tự chọn,
        # lại gây mâu thuẫn giữa các frame.
        uv_l = model_points(smpl_cpu, g.left.pose[-1:], g.left.trans[-1:], betas, K)[0]
        uv_r = model_points(smpl_cpu, g.right.pose[:1], g.right.trans[:1], betas, K)[0]
        keep = np.where(np.isin(df['facing'].reindex(idx_safe(idx)).to_numpy(), ['front', 'back']),
                        info['conf'], 0.0) * KEEP_FRONT
        flip = consistent_lr(g.kp, g.bbox_h, uv_l, uv_r, keep=keep)
        g.kp[flip] = g.kp[flip][:, COCO_FLIP]
        g.info_w = np.where(flip, 0.0, g.info_w)
        g.n_flip = int(flip.sum())
        g.swap = np.zeros(M, bool)
        if args.lr_mode == "min":
            # Cách khác (để so sánh): không sắp nhãn, loss keypoint mỗi frame tự lấy min giữa ghép thường và ghép đổi.
            # Thử trên video_5 (--holdout 1:1350-1394): tay giơ lên không fit được, kém relabel (lệch keypoint 48 / 37 px).
            g.kp = load_info_keypoints(args.info, frames)
            g.info_w = info["w"]
            g.n_flip = 0
            g.swap = np.ones(M, bool)
    else:
        g.info_th, g.info_w = np.zeros(M), np.zeros(M)
        g.kp, g.bbox_h, g.swap = np.full((M, 17, 3), np.nan), np.ones(M), np.zeros(M, bool)
    g.pose0, g.trans0 = init_gap(g.left, g.right, M, geom.up, geom.e1, geom.e2, g.info_th, g.info_w)
    masks = read_masks_full(args.silhouette, f0, f1)
    g.masks, g.K_crop = crop_masks(masks, K, args.size)
    return g


def hard_iou(alpha, masks):
    """IoU (M,) giữa alpha > 0.5 và mask > 0.5."""
    a, m = alpha > 0.5, masks > 0.5
    return (a & m).sum((1, 2)) / np.maximum((a | m).sum((1, 2)), 1)


# ----------------------------------------------------------------------------------------------- chạy

def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    lines = []

    def log(s=''):
        print(s, flush=True)
        lines.append(s)

    tracks = load_all(args.wham)
    holdout = None
    if args.holdout:
        tracks, h_tid, h_frames, h_truth = apply_holdout(tracks, args.holdout)
        holdout = SimpleNamespace(tid=h_tid, frames=h_frames, truth=h_truth)
        log(f'Kiểm chứng: giấu frame {h_frames[0]}-{h_frames[-1]} ({len(h_frames)} frame) của track {h_tid}')
    tracks = {t: tr for t, tr in tracks.items() if tr.n > 0}

    dev = torch.device(args.device)
    smpl_cpu = load_smpl()
    smpl = load_smpl(device=dev)
    K = load_calib(args.calib)
    longest = max(tracks, key=lambda t: tracks[t].n)
    R_wc, _ = estimate_R_wc(tracks[longest])
    up = vertical_axis(R_wc)
    e1, e2 = heading_basis(up)
    geom = SimpleNamespace(up=up, e1=e1, e2=e2)
    info_cache = {'df': read_info(args.info)[1]} if args.info else {}

    frames = {t: tr.frame_ids.astype(int) for t, tr in tracks.items()}
    uv, height = {}, {}
    for t, tr in tracks.items():                    # khung chậu và chiều cao người trên ảnh ở frame đầu / cuối
        jp = project(joints_from_verts(tr.verts[[0, -1]], smpl_cpu), K)       # (2, 24, 2)
        uv[t], height[t] = jp[:, 0], np.ptp(jp[..., 1], axis=1)
    chains = link_tracks(frames, uv, height, args.fps, args.max_gap)
    log(f'Nối track thành người: ' + '; '.join(' + '.join(str(t) for t in ch) for ch in chains))

    out_tracks, rows = {}, []
    for ch in chains:
        pid = ch[0]
        betas = np.median(np.concatenate([tracks[t].betas for t in ch]), 0)
        j0 = rest_pelvis(smpl_cpu, betas)
        for t in ch:
            tracks[t] = to_person_betas(tracks[t], betas, j0, smpl_cpu)
        segs = [('track', t, tracks[t]) for t in ch]
        filled = []
        for a, b, f0, f1 in gaps_of(ch, frames):
            M = f1 - f0 + 1
            t0 = time.time()
            g = make_gap(args, tracks, a, b, f0, f1, betas, j0, smpl_cpu, geom, K, info_cache)
            v0, j_init = smpl_forward(smpl_cpu, g.pose0, np.repeat(betas[None], M, 0))
            init = SimpleNamespace(pose=g.pose0, trans=g.trans0, verts=v0 + g.trans0[:, None],
                                   joints=j_init + g.trans0[:, None])
            if M <= args.short_gap:
                res, kind = init, 'noi_suy'
                res.kp_px = np.full(M, np.nan)
                res.iou = np.full(M, np.nan)
                log(f'  người {pid}: khoảng {f0}-{f1} ({M} frame, giữa track {a} và {b}): nội suy')
            else:
                log(f'  người {pid}: khoảng {f0}-{f1} ({M} frame, giữa track {a} và {b}): fit SMPL')
                log(f'    keypoint info: đổi nhãn trái / phải ở {getattr(g, "n_flip", 0)}/{M} frame cho thống nhất')
                res = fit_gap(smpl, g, dev, args.iters, W=args.weights, log=log)
                res.iou = hard_iou(res.alpha, g.masks)
                kind = 'lap_fit'
                log(f'    xong sau {time.time() - t0:.0f} s: lệch keypoint info trung vị {np.nanmedian(res.kp_px):.1f} '
                    f'px, IoU silhouette trung vị {np.median(res.iou):.3f} (p10 {np.percentile(res.iou, 10):.3f})')
            fr = np.arange(f0, f1 + 1)
            seg = WhamTrack(frame_ids=fr, pose=res.pose, pose_world=res.pose.copy(), trans=res.trans,
                            trans_world=res.trans.copy(), betas=np.repeat(betas[None], M, 0), verts=res.verts)
            segs.append(('fill', kind, seg))
            filled.append((kind, seg, res))
            if holdout is not None and fr[0] == holdout.frames[0] and len(fr) == len(holdout.frames):
                report_holdout(log, holdout, res, init, g, smpl_cpu, K)

        # ghép thành một track theo thứ tự frame
        segs.sort(key=lambda s: int(s[2].frame_ids[0]))
        cat = {k: np.concatenate([getattr(s[2], k) for s in segs]) for k in WhamTrack.KEYS}
        tr = WhamTrack(**cat)
        p_cam = joints_from_verts(tr.verts, smpl_cpu)[:, 0]
        tr.pose_world = tr.pose.copy()
        tr.pose_world[:, :3] = (R_wc * R.from_rotvec(tr.pose[:, :3])).as_rotvec()
        tr.trans_world = R_wc.apply(p_cam) - (p_cam - tr.trans)        # gốc world đặt ở camera
        for k in ('pose', 'pose_world', 'trans', 'trans_world', 'betas', 'verts'):
            setattr(tr, k, getattr(tr, k).astype(np.float32))
        out_tracks[pid] = tr
        src = np.concatenate([np.full(s[2].n, str(s[1])) for s in segs])
        kp = np.full(tr.n, np.nan)
        iou = np.full(tr.n, np.nan)
        pos = {int(f): i for i, f in enumerate(tr.frame_ids)}
        for kind, seg, res in filled:
            idx = [pos[int(f)] for f in seg.frame_ids]
            kp[idx], iou[idx] = res.kp_px, res.iou
        rows.append(pd.DataFrame({'nguoi': pid, 'frame': tr.frame_ids, 'nguon': src,
                                  'lap': np.isin(src, ['lap_fit', 'noi_suy']),
                                  'kp_info_px': np.round(kp, 1), 'iou': np.round(iou, 3)}))
        assert (np.diff(tr.frame_ids) == 1).all(), f'người {pid}: frame chưa liền mạch'
        log(f'Người {pid}: frame {tr.frame_ids[0]}-{tr.frame_ids[-1]} ({tr.n} frame), lấp {sum(s.n for _, s, _ in filled)}')

    save_wham(os.path.join(args.out, 'wham_filled.pkl'), out_tracks)
    pd.concat(rows).to_csv(os.path.join(args.out, 'fill_gaps.csv'), index=False)
    with open(os.path.join(args.out, 'fill_gaps.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('Đã ghi', os.path.join(args.out, 'wham_filled.pkl'))


def report_holdout(log, h, res, init, g, smpl_cpu, K):
    """So phần lấp (fit và chỉ nội suy) với pose đã giấu."""
    truth_j = joints_from_verts(h.truth.verts, smpl_cpu)
    from core.info import COCO_SMPL
    from core.wham_io import project
    log('    KIỂM CHỨNG (so với pose đã giấu; số dạng trung bình / trung vị):')
    for name, r in (('fit', res), ('nội suy', init)):
        J = r.joints
        e = 1000 * mpjpe(J, truth_j, root=0)
        pa = 1000 * pa_mpjpe(J, truth_j)
        rot = np.degrees((R.from_rotvec(r.pose[:, :3]).inv() * R.from_rotvec(h.truth.pose[:, :3])).magnitude())
        dp = 1000 * np.linalg.norm(J[:, 0] - truth_j[:, 0], axis=1)
        ray = truth_j[:, 0] / np.linalg.norm(truth_j[:, 0], axis=1, keepdims=True)
        dz = 1000 * np.abs(np.einsum('ni,ni->n', J[:, 0] - truth_j[:, 0], ray))       # phần dọc tia nhìn (độ sâu)
        uv = project(J[:, COCO_SMPL[:, 1]], K)
        uv_t = project(truth_j[:, COCO_SMPL[:, 1]], K)
        e2d = np.linalg.norm(uv - uv_t, axis=-1).mean(1)
        log(f'      {name:8s} MPJPE {e.mean():6.1f}/{np.median(e):6.1f} mm | PA-MPJPE {pa.mean():6.1f}/'
            f'{np.median(pa):6.1f} mm | hướng gốc {rot.mean():5.1f}/{np.median(rot):5.1f}° | '
            f'khung chậu {dp.mean():5.0f}/{np.median(dp):5.0f} mm (độ sâu {np.median(dz):4.0f}) | '
            f'khớp 2D so với bản giấu {e2d.mean():5.1f} px')


if __name__ == '__main__':
    main()
