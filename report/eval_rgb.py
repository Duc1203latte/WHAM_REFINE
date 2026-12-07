"""So các bản pkl (WHAM, sau sửa, ...) của một track: độ mượt, khớp silhouette, khớp info (RGB).

Mỗi bản cho một dòng:
- Độ mượt của hướng thân (trục dọc): tổng góc xoay lúc đứng yên / lúc chuyển động, số lần đổi chiều (bỏ |ω| <
  100°/s), ω p95, bước lớn nhất. "Đứng yên" suy từ silhouette (core/silhouette.py: static_mask).
- IoU mesh (chiếu lên ảnh) với silhouette, ở 1/4 độ phân giải: trung vị, p10.
- Khớp info (lấy từ RGB): % frame đúng nhìn camera / quay lưng (frame facing front / back), lệch hướng trung vị,
  % frame lệch < 45°. Chỉ tính frame yaw_conf >= --conf và không lr_swap_suspect.
  Lưu ý: nếu bản sửa đã dùng info làm đầu vào thì số khớp info không còn là phép thử độc lập; dùng --frames để chỉ
  chấm trên các đoạn đã giấu info (--info-off lúc sửa).
- [MỚI 2026-12-01] Độ giật (core/jitter.py): gia tốc góc khớp p99, số ô > 30°/frame², bước quay gốc p99, gia tốc
  khung chậu trung vị; lệch keypoint 2D so với info (kp_px, kp_px_LR = không tính trái / phải), pixel.
Hướng thân tính cùng một hệ (R_wc ước lượng từ bản đầu tiên, thường là WHAM gốc) cho mọi bản.

Ví dụ:
    python report/eval_rgb.py --run WHAM <pkl gốc> --run da_sua output/<clip>/track_0/A/wham_step2.pkl \\
        --info <info.json> --silhouette <sil.mp4> --calib calib.txt
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.geometry import (heading_basis, heading_deg, in_ranges, parse_ranges, unwrap_deg,  # noqa: E402
                           vertical_axis, wrap)
from core.info import load_info                                                             # noqa: E402
from core.silhouette import read_masks, static_mask                                         # noqa: E402
from core.wham_io import estimate_R_wc, load_calib, load_smpl, load_wham                    # noqa: E402
# [MỚI 2026-12-01] chỉ số độ giật và lệch keypoint 2D so với info
from core.info import COCO_SMPL, load_info_keypoints                                        # noqa: E402
from core.jitter import jitter_stats                                                        # noqa: E402
from core.wham_io import joints_from_verts, project                                         # noqa: E402

SCALE = 4          # IoU tính ở 1/4 độ phân giải


def kp_error(joints, kp, K, min_conf=0.5):
    """[MỚI 2026-12-01] Lệch (pixel) giữa khớp SMPL chiếu lên ảnh và keypoint COCO của info (từ RGB).

    joints (N, 24, 3) hệ camera, kp (N, 17, 3). Chỉ tính keypoint conf >= min_conf.
    Trả (lệch có tính trái / phải (N,), lệch không tính trái / phải (N,)): trung bình theo keypoint mỗi frame;
    bản "không tính trái / phải" lấy min giữa ghép đúng tên và ghép đổi trái <-> phải cả người.
    """
    uv = project(joints[:, COCO_SMPL[:, 1]], K)                       # (N, 12, 2)
    ref = kp[:, COCO_SMPL[:, 0]]                                       # (N, 12, 3)
    swap = np.arange(len(COCO_SMPL)) ^ 1                               # cặp trái / phải nằm liền nhau
    ok = ref[..., 2] >= min_conf
    e = np.linalg.norm(uv - ref[..., :2], axis=-1)
    es = np.linalg.norm(uv[:, swap] - ref[..., :2], axis=-1)
    okf = ok.sum(1) > 0
    m = np.where(okf, np.nansum(np.where(ok, e, 0), 1) / np.maximum(ok.sum(1), 1), np.nan)
    ms = np.where(okf, np.nansum(np.where(ok, es, 0), 1) / np.maximum(ok.sum(1), 1), np.nan)
    return m, np.minimum(m, ms)


def mesh_iou(verts, frame_ids, masks, K, faces):
    """IoU giữa mesh (tô kín tam giác sau khi chiếu) và silhouette, từng frame. Trả (N,)."""
    out = []
    for f, v in zip(frame_ids, verts):
        uv = v @ K.T
        uv = uv[:, :2] / uv[:, 2:3] / SCALE
        m = np.zeros(masks.shape[1:], np.uint8)
        cv2.fillPoly(m, np.round(uv[faces] * 8).astype(np.int32), 1, shift=3)   # shift=3: toạ độ 1/8 pixel
        m = m.astype(bool)
        s = masks[f]
        out.append((m & s).sum() / max((m | s).sum(), 1))
    return np.array(out)


def smoothness(h, sel, static, fps):
    """Các chỉ số độ mượt của hướng thân h (N,) ° (đã unwrap) trên các frame sel. Trả chuỗi đã định dạng."""
    dh = np.abs(np.r_[0.0, np.diff(h)])
    ws = (np.r_[0.0, np.diff(h)] * fps)[sel]
    sg = np.sign(ws[np.abs(ws) > 100])
    return (f'{dh[sel & static].sum():8.0f} {dh[sel & ~static].sum():9.0f} {dh[sel].sum():6.0f} '
            f'{int((np.diff(sg) != 0).sum()):9d} {np.percentile(np.abs(ws), 95):6.0f} {dh[sel].max():8.1f}')


def info_match(h, sel, info):
    """Khớp với info: % đúng trước / sau, lệch hướng trung vị, % lệch < 45°. Trả chuỗi đã định dạng."""
    ok = sel & (info['w'] > 0)
    hw = wrap(h)
    fb = ok & (info['facing'] != 0)
    agree = ((np.abs(hw) > 90) == (info['facing'] > 0))[fb]       # |hướng| > 90° = nhìn camera
    e = np.abs(wrap(hw - info['heading']))[ok]
    pct = f'{agree.mean():9.0%}' if len(agree) else f'{"-":>9s}'
    return f' {pct} {np.median(e):8.1f}° {np.mean(e < 45):5.0%}'


def main(argv=None):
    ap = argparse.ArgumentParser(description='So các bản pkl của một track: độ mượt hướng thân, IoU với silhouette, '
                                             'khớp hướng mặt trong info (RGB).')
    ap.add_argument('--run', nargs=2, action='append', metavar=('TEN', 'PKL'), required=True,
                    help='tên bản (không dấu cách) và pkl; lặp lại cho từng bản. Bản đầu tiên dùng để ước lượng hệ world')
    ap.add_argument('--track', type=int, default=0)
    ap.add_argument('--info', default=None, help='<clip>_info.json; không có thì bỏ phần khớp info')
    ap.add_argument('--silhouette', default=None, help='video silhouette; không có thì bỏ IoU và tách đứng yên')
    ap.add_argument('--calib', default=None, help='calib.txt (cần cho IoU)')
    ap.add_argument('--fps', type=float, default=25.0)
    ap.add_argument('--conf', type=float, default=0.9, help='chỉ chấm khớp info trên frame yaw_conf >= mức này')
    ap.add_argument('--frames', default=None, help='"đầu-cuối,..." (frame video): chỉ chấm trên các đoạn này')
    args = ap.parse_args(argv)

    base = load_wham(args.run[0][1], args.track)
    fid = base.frame_ids.astype(int)
    R_wc, _ = estimate_R_wc(base)
    e1, e2 = heading_basis(vertical_axis(R_wc))
    sel = in_ranges(fid, parse_ranges(args.frames)) if args.frames else np.ones(len(fid), bool)

    masks = read_masks(args.silhouette, SCALE) if args.silhouette else None
    static = static_mask(masks, fid, args.fps) if masks is not None else np.zeros(len(fid), bool)
    K = load_calib(args.calib) if args.calib else None
    smpl = load_smpl()                                        # [MỚI 2026-12-01] cần J_regressor cho khớp
    faces = smpl.faces.astype(np.int64)
    info = load_info(args.info, fid, min_conf=args.conf) if args.info else None

    print(f'Track {args.track}: frame {fid[0]}-{fid[-1]} ({len(fid)} frame), chấm trên {sel.sum()} frame'
          f'{" (--frames " + args.frames + ")" if args.frames else ""}; đứng yên: {(static & sel).sum()} frame')
    head = f'{"bản":16s} {"xoay_yen":>8s} {"xoay_dong":>9s} {"tong":>6s} {"doi_chieu":>9s} {"w_p95":>6s} {"buoc_max":>8s}'
    if masks is not None and K is not None:
        head += f' {"IoU":>6s} {"IoU_p10":>7s}'
    if info is not None:
        head += f' {"truoc_sau":>9s} {"lech_info":>9s} {"<45":>5s}'
    # [MỚI 2026-12-01] độ giật (core/jitter.py) và lệch keypoint 2D so với info (pixel, trung vị)
    kp = load_info_keypoints(args.info, fid) if (args.info and K is not None) else None
    head += f' {"khop_p99":>8s} {"o>30":>5s} {"goc_p99":>7s} {"chau_acc":>8s}'
    if kp is not None:
        head += f' {"kp_px":>6s} {"kp_px_LR":>8s}'
    print(head)
    for name, pkl in args.run:
        t = load_wham(pkl, args.track)
        assert np.array_equal(t.frame_ids.astype(int), fid), f'{name}: frame_ids khác bản đầu'
        h = unwrap_deg(heading_deg(t.pose[:, :3], e1, e2))
        row = f'{name:16s} ' + smoothness(h, sel, static, args.fps)
        if masks is not None and K is not None:
            iou = mesh_iou(t.verts[sel], fid[sel], masks, K, faces)
            row += f' {np.median(iou):6.3f} {np.percentile(iou, 10):7.3f}'
        if info is not None:
            row += info_match(h, sel, info)
        # [MỚI 2026-12-01]
        joints = joints_from_verts(t.verts, smpl)
        st = jitter_stats(t.pose[sel], joints[sel, 0], t.betas[sel], args.fps)
        row += (f' {st["khop_acc_p99"]:8.1f} {st["khop_o_gt30"]:5d} {st["goc_buoc_p99"]:7.1f}'
                f' {st["chau_acc_tv"]:8.1f}')
        if kp is not None:
            e, e_lr = kp_error(joints[sel], kp[sel], K)
            row += f' {np.nanmedian(e):6.1f} {np.nanmedian(e_lr):8.1f}'
        print(row)


if __name__ == '__main__':
    main()
