"""[MỚI 2026-12-01] Đánh giá kiểu MPJPE / PA-MPJPE cho các bản pkl của một track.

Không có pose 3D chuẩn (ground truth) cho các clip này, nên có hai loại số, ý nghĩa khác nhau:

1. So với keypoint 2D trong info.json (lấy từ RGB, coi như "chuẩn mềm", có thể sai):  --info + --calib
   Chiếu 12 khớp SMPL (vai, khuỷu, cổ tay, hông, gối, cổ chân) lên ảnh, so với keypoint COCO tương ứng
   (core/info.py: COCO_SMPL), chỉ lấy keypoint conf >= --conf. Đơn vị pixel, và % chiều cao bbox người.
     MPJPE-2D      lệch trực tiếp trên ảnh (gồm cả lệch vị trí / kích thước người)
     PA-MPJPE-2D   căn đồng dạng 2D (tỉ lệ, quay trong ảnh, tịnh tiến) từng frame rồi đo: chỉ còn lệch tư thế
     ..._LR        lấy min giữa ghép đúng tên và ghép đổi trái <-> phải cả người (bỏ qua nhầm trái / phải,
                   vì keypoint RGB cũng có lúc nhầm: lr_swap_suspect)
   Đây là phép đo ĐỘ ĐÚNG gần nhất có được. Lưu ý khớp hông SMPL lệch hông COCO vài cm theo định nghĩa.

2. So giữa các bản 3D với bản tham chiếu --ref (mặc định bản đầu tiên, thường là WHAM gốc), đơn vị mm:
     MPJPE         24 khớp SMPL, căn khung chậu
     PA-MPJPE      căn đồng dạng 3D từng frame rồi đo
     PVE           6890 đỉnh mesh, căn khung chậu
   Đây là mức THAY ĐỔI so với bản tham chiếu, không phải độ đúng (không có 3D chuẩn). Frame bị đổi giả thuyết
   (soi gương trái <-> phải) sẽ cho số lớn, đó là chủ ý của bước sửa.

Ví dụ:
    python report/eval_mpjpe.py --track 1 --run WHAM <pkl gốc> --run C output/<clip>/track_1/C/wham_stable.pkl \\
        --info <clip>_info.json --calib calib.txt --csv output/<clip>/track_1/mpjpe.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.geometry import in_ranges, parse_ranges                                # noqa: E402
from core.info import COCO_SMPL, read_info                                       # noqa: E402
from core.metrics import joint_errors, mpjpe, pa_mpjpe                            # noqa: E402
from core.wham_io import joints_from_verts, load_calib, load_smpl, load_wham, project  # noqa: E402

GROUPS = ['vai', 'khuyu', 'co_tay', 'hong', 'goi', 'co_chan']     # theo thứ tự cặp trong COCO_SMPL
SWAP = np.arange(len(COCO_SMPL)) ^ 1                               # đổi trái <-> phải (cặp liền nhau)


def info_2d(info_path, frame_ids, min_conf):
    """Keypoint tham chiếu (N, 12, 2), trọng số (N, 12) (1 nếu conf >= min_conf), chiều cao bbox (N,) px."""
    _, df, kp = read_info(info_path)
    row = {int(f): i for i, f in enumerate(df['frame'])}
    n = len(frame_ids)
    G = np.full((n, len(COCO_SMPL), 2), np.nan)
    w = np.zeros((n, len(COCO_SMPL)))
    h = np.full(n, np.nan)
    for i, f in enumerate(np.asarray(frame_ids).astype(int)):
        k = row.get(int(f))
        if k is None or not df['detected'].iat[k]:
            continue
        p = kp[k, COCO_SMPL[:, 0]]
        G[i] = p[:, :2]
        w[i] = (p[:, 2] >= min_conf).astype(float)
        h[i] = df['bbox_y2'].iat[k] - df['bbox_y1'].iat[k]
    w[~np.isfinite(G).all(-1)] = 0
    return np.nan_to_num(G), w, h


def eval_2d(joints, K, G, w, h):
    """Các số 2D của một bản. joints (N, 24, 3) hệ camera. Trả (dict từng frame (N,), lệch theo nhóm khớp (6,))."""
    P = project(joints[:, COCO_SMPL[:, 1]], K)
    e = mpjpe(P, G, w)
    e_lr = np.fmin(e, mpjpe(P[:, SWAP], G, w))
    pa = pa_mpjpe(P, G, w)
    pa_lr = np.fmin(pa, pa_mpjpe(P[:, SWAP], G, w))
    per_joint = joint_errors(P, G, w)                                   # (N, 12)
    groups = np.array([np.nanmean(per_joint[:, 2 * g:2 * g + 2]) for g in range(len(GROUPS))])
    return {'mpjpe2d_px': e, 'mpjpe2d_lr_px': e_lr, 'pa_mpjpe2d_px': pa, 'pa_mpjpe2d_lr_px': pa_lr,
            'mpjpe2d_pct_bbox': 100 * e / h}, groups


def eval_3d(joints, verts, ref_joints, ref_verts):
    """Các số 3D so với bản tham chiếu (mm, từng frame)."""
    v = verts - joints[:, :1]
    rv = ref_verts - ref_joints[:, :1]
    return {'mpjpe_mm': 1000 * mpjpe(joints, ref_joints, root=0),
            'pa_mpjpe_mm': 1000 * pa_mpjpe(joints, ref_joints),
            'pve_mm': 1000 * np.linalg.norm(v - rv, axis=-1).mean(1)}


def stat(x):
    """'trung bình / trung vị / p90' của mảng (bỏ NaN)."""
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return f'{"-":>18s}'
    return f'{x.mean():6.1f}/{np.median(x):5.1f}/{np.percentile(x, 90):5.1f}'


def main(argv=None):
    ap = argparse.ArgumentParser(description='Đánh giá MPJPE / PA-MPJPE: 2D so với keypoint RGB trong info, '
                                             '3D so giữa các bản pkl.')
    ap.add_argument('--run', nargs=2, action='append', metavar=('TEN', 'PKL'), required=True,
                    help='tên bản (không dấu cách) và pkl; lặp lại cho từng bản')
    ap.add_argument('--track', type=int, default=0)
    ap.add_argument('--info', default=None, help='<clip>_info.json: có thì tính phần 2D')
    ap.add_argument('--calib', default=None, help='calib.txt (cần cho phần 2D)')
    ap.add_argument('--conf', type=float, default=0.5, help='chỉ dùng keypoint info có conf >= mức này')
    ap.add_argument('--ref', default=None, help='tên bản tham chiếu cho phần 3D (mặc định: bản đầu tiên)')
    ap.add_argument('--frames', default=None, help='"đầu-cuối,..." (frame video): chỉ chấm trên các đoạn này')
    ap.add_argument('--csv', default=None, help='ghi số từng frame của mọi bản ra csv này')
    args = ap.parse_args(argv)

    smpl = load_smpl()
    runs = {}
    for name, pkl in args.run:
        t = load_wham(pkl, args.track)
        runs[name] = (t, joints_from_verts(t.verts, smpl))
    fid = next(iter(runs.values()))[0].frame_ids.astype(int)
    for name, (t, _) in runs.items():
        assert np.array_equal(t.frame_ids.astype(int), fid), f'{name}: frame_ids khác bản đầu'
    sel = in_ranges(fid, parse_ranges(args.frames)) if args.frames else np.ones(len(fid), bool)
    ref = args.ref or args.run[0][0]
    print(f'Track {args.track}: frame {fid[0]}-{fid[-1]} ({len(fid)} frame), chấm trên {sel.sum()} frame. '
          f'Số dạng trung bình/trung vị/p90.')

    table = pd.DataFrame({'frame': fid})
    if args.info and args.calib:
        K = load_calib(args.calib)
        G, w, h = info_2d(args.info, fid, args.conf)
        ok = sel & (w.sum(1) > 0)
        print(f'\n1. So với keypoint RGB trong info (pixel), {ok.sum()} frame có keypoint conf >= {args.conf}:')
        print(f'{"bản":16s} {"MPJPE-2D":>18s} {"MPJPE-2D_LR":>18s} {"PA-MPJPE-2D":>18s} {"PA-MPJPE-2D_LR":>18s}'
              f' {"%bbox":>6s} | theo khớp (MPJPE-2D trung bình): ' + ' '.join(f'{g:>7s}' for g in GROUPS))
        for name, (t, J) in runs.items():
            r, groups = eval_2d(J, K, G, w, h)
            for k, v in r.items():
                table[f'{name}_{k}'] = np.round(v, 2)
            print(f'{name:16s} {stat(r["mpjpe2d_px"][ok])} {stat(r["mpjpe2d_lr_px"][ok])} '
                  f'{stat(r["pa_mpjpe2d_px"][ok])} {stat(r["pa_mpjpe2d_lr_px"][ok])} '
                  f'{np.nanmedian(r["mpjpe2d_pct_bbox"][ok]):5.1f}% | ' + ' '.join(f'{g:7.1f}' for g in groups))

    print(f'\n2. So 3D với bản "{ref}" (mm): mức thay đổi, không phải độ đúng.')
    print(f'{"bản":16s} {"MPJPE":>18s} {"PA-MPJPE":>18s} {"PVE":>18s}')
    t_ref, J_ref = runs[ref]
    for name, (t, J) in runs.items():
        if name == ref:
            continue
        r = eval_3d(J, t.verts, J_ref, t_ref.verts)
        for k, v in r.items():
            table[f'{name}_vs_{ref}_{k}'] = np.round(v, 1)
        print(f'{name:16s} {stat(r["mpjpe_mm"][sel])} {stat(r["pa_mpjpe_mm"][sel])} {stat(r["pve_mm"][sel])}')

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        table[sel].to_csv(args.csv, index=False)
        print('\nĐã ghi', args.csv)


if __name__ == '__main__':
    main()
