"""Sửa hướng xoay quanh trục dọc của WHAM (một track).

Vấn đề: chỉ thấy silhouette nên WHAM xoay vô lý: đổi chiều xoay khi đang bay, tự xoay khi người đứng yên, nhảy
qua lại giữa nhìn camera / quay lưng. Mỗi frame chỉ có 2 hướng khớp silhouette (WHAM và soi gương,
core/hypotheses.py); script chọn một đường hướng thân hợp lý về vật lý đi gần các hướng đó.

Các bước (hàm cùng tên bên dưới):
    1. load_scene      đọc track, SMPL, trục dọc, khung chậu, quán tính I và mô-men động lượng L của WHAM
    2. find_flight     pha bay: tự suy (rotation/physics.py), khai báo tay (--flight), hoặc không có (--no-flight)
    3. solve_target    hướng mục tiêu từng frame:
                         - lúc bay: đường L không đổi (rotation/flight.py);
                         - lúc chạm đất / không có pha bay: quy hoạch động (rotation/dp.py), có thể dùng info.json
    4. apply_target    chọn giả thuyết rồi xoay thêm quanh trục dọc cho sát mục tiêu
                       (tối đa --max-extra / --max-extra-ice độ để mesh không lệch silhouette nhiều).
                       [MỚI 2026-12-01] --hyp-select nearest: từng frame chọn giả thuyết gần nhất (cách cũ);
                       viterbi: chọn cho cả chuỗi, phạt đổi giả thuyết (rotation/hyp_select.py)
    5. lưu wham_step2.pkl (format WHAM), rotation_fix.csv, rotation_fix.png; in tóm tắt

Hai bộ tham số có sẵn (--preset), tham số gõ tay luôn được ưu tiên hơn preset:
    truot_bang   (mặc định) clip trượt băng có cú nhảy: tìm pha bay, không phạt tốc độ xoay, giới hạn tốc độ cao
    tap_van_dong video tập vận động thường (đứng / đi / ngồi): không tìm pha bay, ưu tiên đứng yên,
                 nhìn thẳng thì bám silhouette yếu hơn, tốc độ xoay hợp với người đi bộ, cho xoay thêm tới 90°

Ví dụ:
    python rotation/fix_rotation.py --wham <pkl> --track 0 --silhouette <sil.mp4> --calib calib.txt \\
        --preset tap_van_dong --info <clip>_info.json --out output/<clip>/track_0/A
"""
import argparse
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.geometry import (heading_basis, heading_deg, in_ranges, parse_ranges, unwrap_deg,  # noqa: E402
                           vertical_axis, wrap)
from core.hypotheses import HYP_NAMES, turn_around                                          # noqa: E402
from core.info import load_info                                                             # noqa: E402
from core.plot_style import C, figure, shade                                                # noqa: E402
from core.silhouette import lowest_points                                                   # noqa: E402
from core.wham_io import (estimate_R_wc, joints_from_verts, load_calib, load_smpl, load_wham,  # noqa: E402
                          save_wham, verts_at_pelvis, with_new_pose)
from rotation.dp import track_heading                                                       # noqa: E402
from rotation.flight import solve_flight                                                    # noqa: E402
from rotation.hyp_select import final_poses, viterbi_select                                 # noqa: E402  [MỚI 2026-12-01]
from rotation.physics import body_physics, detect_flight, foot_height, median_betas         # noqa: E402

# [CŨ 2026-12-01]
# PRESETS = {
#     'truot_bang': dict(no_flight=False, sigma_omega=None, sigma_theta_front=None,
#                        w_max=2400.0, a_max=28800.0, max_extra_ice=30.0),
#     'tap_van_dong': dict(no_flight=True, sigma_omega=60.0, sigma_theta_front=40.0,
#                          w_max=720.0, a_max=7200.0, max_extra_ice=90.0),
# }
# [MỚI 2026-12-01] thêm hyp_select: truot_bang giữ cách chọn cũ (nearest), tap_van_dong dùng Viterbi
PRESETS = {
    'truot_bang': dict(no_flight=False, sigma_omega=None, sigma_theta_front=None,
                       w_max=2400.0, a_max=28800.0, max_extra_ice=30.0, hyp_select='nearest'),
    'tap_van_dong': dict(no_flight=True, sigma_omega=60.0, sigma_theta_front=40.0,
                         w_max=720.0, a_max=7200.0, max_extra_ice=90.0, hyp_select='viterbi'),
}


# ----------------------------------------------------------------------------------------------- tham số

def parse_args(argv=None):
    """Đọc tham số dòng lệnh. Preset đặt giá trị mặc định; tham số gõ tay ghi đè preset."""
    ap = argparse.ArgumentParser(description='Sửa hướng xoay quanh trục dọc của WHAM (một track).')
    g = ap.add_argument_group('đầu vào / đầu ra')
    g.add_argument('--wham', required=True, help='pkl WHAM (wham_output.pkl hoặc pkl đã sửa ở bước khác)')
    g.add_argument('--track', type=int, default=0, help='track id trong pkl')
    g.add_argument('--silhouette', required=True, help='video silhouette đã đưa vào WHAM')
    g.add_argument('--calib', required=True, help='calib.txt (fx fy cx cy)')
    g.add_argument('--out', required=True, help='thư mục output')
    g.add_argument('--fps', type=float, default=None, help='mặc định: đọc từ video silhouette')
    g.add_argument('--preset', choices=list(PRESETS), default='truot_bang', help='bộ tham số có sẵn (xem đầu file)')

    g = ap.add_argument_group('vật lý')
    g.add_argument('--density', type=float, default=1000.0, help='khối lượng riêng cơ thể (kg/m³)')

    g = ap.add_argument_group('pha bay')
    g.add_argument('--flight', default=None, help='khai báo tay pha bay "đầu-cuối" (frame video), bỏ qua tự suy')
    g.add_argument('--no-flight', action='store_true', help='không tìm pha bay (video không có cú nhảy)')
    g.add_argument('--chieu', choices=['ccw', 'cw', 'auto'], default='ccw',
                   help='chiều xoay lúc bay nhìn từ trên xuống: ccw ngược kim đồng hồ, cw thuận, auto theo sai số')
    g.add_argument('--max-extra', type=float, default=20.0, help='lúc bay: góc xoay thêm tối đa so với giả thuyết (°)')
    g.add_argument('--cap', type=float, default=60.0, help='ngưỡng cắt lệch tới giả thuyết mỗi frame (°)')
    g.add_argument('--trim-deg', type=float, default=30.0,
                   help='đầu / cuối pha bay lệch hơn mức này so với cả hai giả thuyết thì bị cắt khỏi pha bay (°)')
    g.add_argument('--max-trim', type=float, default=0.133, help='thời gian tối đa được cắt ở mỗi đầu pha bay (s)')

    g = ap.add_argument_group('lúc chạm đất / không có pha bay (quy hoạch động)')
    g.add_argument('--ice', action=argparse.BooleanOptionalAction, default=True,
                   help='sửa cả phần chạm đất; --no-ice: chỉ sửa pha bay')
    g.add_argument('--sigma-theta', type=float, default=15.0, help='thang lệch cho phép tới giả thuyết gần nhất (°)')
    g.add_argument('--sigma-theta-front', type=float,
                   help='σ_θ (°) khi nhìn thẳng / quay lưng (nghiêng dùng --sigma-theta, ở giữa nội suy theo cos² '
                        'hướng). Nhìn thẳng thì xoay ít không đổi silhouette nên góc của WHAM kém tin')
    g.add_argument('--sigma-tau', type=float, default=100.0,
                   help='thang mô-men từ mặt đất quanh trục dọc (N·m); lớn quá thì lại cho đổi chiều xoay')
    g.add_argument('--sigma-omega', type=float, help='phạt tốc độ xoay (ω/σ)² mỗi frame (°/s): ưu tiên đứng yên')
    g.add_argument('--w-max', type=float, help='tốc độ xoay tối đa (°/s)')
    g.add_argument('--a-max', type=float, help='gia tốc xoay tối đa (°/s²)')
    g.add_argument('--max-extra-ice', type=float, help='góc xoay thêm tối đa so với giả thuyết (°)')

    # [MỚI 2026-12-01]
    g = ap.add_argument_group('chọn giả thuyết (bước 4)')
    g.add_argument('--hyp-select', choices=['nearest', 'viterbi'],
                   help='nearest: mỗi frame chọn giả thuyết gần mục tiêu nhất (cách cũ). viterbi: chọn cho cả chuỗi, '
                        'phạt đổi giả thuyết theo mức tay chân nhảy chỗ (rotation/hyp_select.py)')
    g.add_argument('--sigma-hyp', type=float, default=30.0, help='viterbi: thang lệch tới hướng mục tiêu (°)')
    g.add_argument('--sigma-switch', type=float, default=0.05,
                   help='viterbi: thang dịch chuyển khớp trung bình giữa 2 frame liền nhau (m)')

    g = ap.add_argument_group('info.json (hướng mặt từ RGB, dữ liệu mềm)')
    g.add_argument('--info', default=None, help='file <clip>_info.json. Mặc định: không dùng')
    g.add_argument('--sigma-info', type=float, default=30.0, help='thang lệch cho phép tới hướng trong info (°)')
    g.add_argument('--cap-info', type=float, default=60.0,
                   help='ngưỡng cắt lệch tới info (°): frame info sai chỉ tốn chi phí cố định')
    g.add_argument('--info-min-conf', type=float, default=0.5, help='yaw_conf nhỏ hơn mức này thì bỏ frame đó')
    g.add_argument('--info-off', default=None,
                   help='"đầu-cuối,..." (frame video): coi như không có info ở các đoạn này (thử giấu info)')

    # Đọc preset trước, đặt làm mặc định, rồi đọc lại: tham số gõ tay ghi đè preset
    pre, _ = ap.parse_known_args(argv)
    ap.set_defaults(**PRESETS[pre.preset])
    args = ap.parse_args(argv)
    if args.fps is None:
        args.fps = cv2.VideoCapture(args.silhouette).get(cv2.CAP_PROP_FPS)
    return args


# ----------------------------------------------------------------------------------------------- các bước

def load_scene(args):
    """Bước 1: đọc track và tính các đại lượng dùng chung.

    Trả namespace: track, n, smpl, faces, R_wc, up (trục dọc, hệ camera), e1/e2 (trục đo hướng), pelvis (N, 3),
    betas (betas cố định), physics (hàm pose -> (mass, com, I_v, L_v)), com, I_v, L_wham.
    """
    s = SimpleNamespace()
    s.track = load_wham(args.wham, args.track)
    s.n = s.track.n
    s.smpl = load_smpl(batch_size=s.n)
    s.faces = s.smpl.faces.astype(np.int64)
    s.R_wc, _ = estimate_R_wc(s.track)
    s.up = vertical_axis(s.R_wc)
    s.e1, s.e2 = heading_basis(s.up)
    s.pelvis = joints_from_verts(s.track.verts, s.smpl)[:, 0]
    s.betas = median_betas(s.track)
    s.physics = lambda pose: body_physics(s.smpl, s.faces, pose, s.betas, s.pelvis, s.up, args.fps, args.density)
    _, s.com, s.I_v, s.L_wham = s.physics(s.track.pose)
    return s


def find_flight(args, s):
    """Bước 2: mask pha bay (N,) bool."""
    if args.flight:
        return in_ranges(s.track.frame_ids, parse_ranges(args.flight))
    if args.no_flight:
        return np.zeros(s.n, bool)
    foot = foot_height(s.track, lowest_points(args.silhouette), load_calib(args.calib), s.pelvis, s.up)
    return detect_flight(s.com @ s.up, foot, args.fps)


def solve_target(args, s, obs, flight, info):
    """Bước 3: hướng mục tiêu cho từng frame.

    obs (2, N): hướng của 2 giả thuyết. info: kết quả core.info.load_info hoặc None.
    Có pha bay: lúc bay theo đường L không đổi; phần chạm đất chạy quy hoạch động neo vào hai đầu pha bay
    (sau tiếp đất đi xuôi thời gian, trước bật nhảy đi ngược thời gian).
    Không có pha bay: quy hoạch động cho cả track, không neo (chiều xoay do dữ liệu quyết định).
    Trả namespace: target (N,) °, w_target (N,) °/frame, fixed (chỉ số frame được sửa), flight (đã cắt),
    idx (frame bay), L_star, sign, fits.
    """
    n = s.n
    r = SimpleNamespace(target=np.full(n, np.nan), w_target=np.full(n, np.nan), flight=flight.copy(),
                        idx=np.flatnonzero(flight), L_star=np.nan, sign=None, fits=None)
    # σ_θ theo frame: cos² hướng = 1 khi nhìn thẳng / quay lưng, 0 khi nghiêng (soi gương giữ nguyên cos²)
    s_front = args.sigma_theta if args.sigma_theta_front is None else args.sigma_theta_front
    sig_th = args.sigma_theta + (s_front - args.sigma_theta) * np.cos(np.radians(obs[0])) ** 2
    kw = dict(w_max_dps=args.w_max, a_max_dps2=args.a_max, sig_w=args.sigma_omega)
    if info is not None:
        kw.update(info_th=info['heading'], info_w=info['w'], sig_info=args.sigma_info, cap_info=args.cap_info)

    if not flight.any():
        print('Không tìm thấy pha bay: sửa cả track bằng quy hoạch động, không neo.')
        r.fixed = np.arange(n)
        r.target[:], r.w_target[:] = track_heading(obs, s.I_v, r.fixed, args.fps, sig_th, args.sigma_tau, args.cap,
                                                   **kw)
        return r

    # Lúc bay
    r.idx, r.sign, r.fits = solve_flight(obs, s.I_v, r.idx, args.fps, args.chieu, args.cap,
                                         trim=not args.flight, trim_deg=args.trim_deg, max_trim_s=args.max_trim)
    r.flight[:] = False
    r.flight[r.idx] = True
    r.L_star, _, curve, _ = r.fits[r.sign]
    r.target[r.idx] = curve
    r.w_target[r.idx] = np.degrees(r.L_star / s.I_v[r.idx]) / args.fps
    r.fixed = r.idx.copy()
    if not args.ice:
        return r

    # Chạm đất: sau tiếp đất (xuôi thời gian) và trước bật nhảy (ngược thời gian)
    after = np.arange(r.idx[-1] + 1, n)
    before = np.arange(r.idx[0] - 1, -1, -1)
    if len(after):
        th, w = track_heading(obs, s.I_v, after, args.fps, sig_th, args.sigma_tau, args.cap,
                              anchor=r.idx[-1], th0=curve[-1], w0=curve[-1] - curve[-2], **kw)
        r.target[after], r.w_target[after] = th, w
    if len(before):
        th, w = track_heading(obs, s.I_v, before, args.fps, sig_th, args.sigma_tau, args.cap,
                              anchor=r.idx[0], th0=curve[0], w0=-(curve[1] - curve[0]), **kw)
        r.target[before], r.w_target[before] = th, -w
    r.fixed = np.arange(n)
    return r


def apply_target(args, s, poses, obs, r):
    """Bước 4: pose mới từng frame = giả thuyết gần mục tiêu nhất, xoay thêm quanh trục dọc cho sát mục tiêu.

    Góc xoay thêm bị kẹp (lúc bay --max-extra, còn lại --max-extra-ice); phần không xoay được là "lệch còn lại".
    Trả (new_pose (N, 72), hyp (N,) giả thuyết chọn, extra (N,) góc xoay thêm °, gap (N,) lệch còn lại °, raw).
    """
    n, F = s.n, r.fixed
    hyp = np.zeros(n, int)
    extra = np.zeros(n)
    gap = np.full(n, np.nan)
    d = wrap(r.target[F][None] - obs[:, F])                                # (2, M): mục tiêu - từng giả thuyết
    # [CŨ 2026-12-01] chọn từng frame giả thuyết gần mục tiêu nhất
    # hyp[F] = np.abs(d).argmin(0)
    # [MỚI 2026-12-01] --hyp-select viterbi: chọn cho cả chuỗi, phạt tay chân nhảy chỗ khi đổi giả thuyết
    if args.hyp_select == 'viterbi':
        limit_all = np.where(r.flight, args.max_extra, args.max_extra_ice)[F]
        final, raw2, _ = final_poses(poses[:, F], obs[:, F], r.target[F], limit_all, s.up)
        hyp[F], _ = viterbi_select(final, raw2, s.smpl, s.betas[F], args.sigma_hyp, args.sigma_switch)
    else:
        hyp[F] = np.abs(d).argmin(0)
    raw = np.full(n, np.nan)
    raw[F] = d[hyp[F], np.arange(len(F))]
    limit = np.where(r.flight, args.max_extra, args.max_extra_ice)[F]
    extra[F] = np.clip(raw[F], -limit, limit)
    gap[F] = raw[F] - extra[F]

    new_pose = poses[hyp, np.arange(n)].copy()
    turn = R.from_rotvec(np.radians(extra)[:, None] * s.up[None])          # xoay quanh trục dọc
    new_pose[:, :3] = (turn * R.from_rotvec(new_pose[:, :3])).as_rotvec()
    return new_pose, hyp, extra, gap, raw


def make_table(args, s, obs, r, new_pose, hyp, extra, gap, info):
    """Bảng theo frame (rotation_fix.csv): giả thuyết, góc xoay thêm, hướng / tốc độ / L trước và sau sửa."""
    n, F = s.n, r.fixed
    _, _, _, L_new = s.physics(new_pose)
    head_wham = unwrap_deg(obs[0])
    head_new = unwrap_deg(heading_deg(new_pose[:, :3], s.e1, s.e2))
    # Hướng mục tiêu (liên tục) dời về cùng nhánh unwrap với head_new: ở frame sửa đầu tiên,
    # hướng sau sửa = hướng mục tiêu - lệch còn lại
    tgt = np.full(n, np.nan)
    tgt[F] = unwrap_deg(r.target[F])
    tgt[F] += head_new[F[0]] + gap[F[0]] - tgt[F[0]]
    rate = lambda h: np.r_[0.0, np.diff(h)] * args.fps                    # noqa: E731  °/frame -> °/s
    changed = np.zeros(n, bool)
    changed[F] = (hyp[F] == 1) | (np.abs(extra[F]) > 0.5)

    df = pd.DataFrame({
        'frame': s.track.frame_ids,
        'bay': r.flight,
        'gia_thuyet': [HYP_NAMES[h] for h in hyp],
        'sua': changed,
        'goc_xoay_them_deg': extra.round(1),
        'lech_con_lai_deg': np.round(gap, 1),
        'huong_wham_deg': head_wham.round(1),
        'huong_muc_tieu_deg': np.round(tgt, 1),
        'huong_sau_sua_deg': head_new.round(1),
        'omega_wham_deg_s': rate(head_wham).round(0),
        'omega_sau_sua_deg_s': rate(head_new).round(0),
        'omega_muc_tieu_deg_s': (r.w_target * args.fps).round(0),
        'L_v_wham': s.L_wham.round(2),
        'L_v_sau_sua': L_new.round(2),
    })
    if info is not None:
        # hướng theo info, dời về cùng nhánh unwrap với hướng sau sửa để vẽ chung trục
        df['huong_info_deg'] = np.round(head_new + wrap(info['heading'] - head_new), 1)
        df['info_w'] = info['w'].round(2)
        ok = info['w'] > 0
        for name, h in (('WHAM', head_wham), ('sau sửa', head_new)):
            e = np.abs(wrap(h - info['heading']))[ok]
            print(f'Lệch tới info ({name}): trung vị {np.median(e):.1f}°, < 45°: {np.mean(e < 45):.0%}')
    return df, L_new


def print_summary(args, s, r, df, hyp, extra, raw, L_new):
    """In tóm tắt: pha bay, chiều xoay, số frame đổi giả thuyết / chạm giới hạn, số lần đổi chiều xoay."""
    if r.fits is not None:
        fb = s.track.frame_ids[r.idx]
        print(f'Pha bay: frame {fb[0]}-{fb[-1]} ({len(r.idx)} frame)')
        for sg, name in ((1, 'ccw'), (-1, 'cw')):
            Ls, _, cv, cs = r.fits[sg]
            tot = cv[-1] - cv[0]
            print(f'  chiều {name}: L = {Ls:+.2f} kg·m²/s, xoay {tot:+.0f}° ({tot / 360:+.2f} vòng), sai số {cs:.0f}')
        print(f'Chọn chiều {"ccw" if r.sign > 0 else "cw"} (--chieu {args.chieu})')
    ground = np.setdiff1d(r.fixed, r.idx)
    for name, sel, lim in (('bay', r.idx, args.max_extra), ('chạm đất', ground, args.max_extra_ice)):
        if len(sel) == 0:
            continue
        print(f'[{name}] {len(sel)} frame, chọn "quay ngược": {(hyp[sel] == 1).sum()}; xoay thêm |trung vị| '
              f'{np.median(np.abs(extra[sel])):.1f}°, chạm giới hạn {lim:.0f}°: '
              f'{(np.abs(raw[sel]) > lim).sum()} frame')
    # [MỚI 2026-12-01]
    print(f'Số lần đổi giả thuyết ({args.hyp_select}): {int((np.diff(hyp[r.fixed]) != 0).sum())}')
    if r.fits is not None:
        for name, L in (('WHAM', s.L_wham), ('sau sửa', L_new)):
            Lf = L[r.idx]
            print(f'L lúc bay, {name:7s}: trung vị {np.median(Lf):+6.1f}, độ lệch chuẩn {Lf.std():5.1f} kg·m²/s, '
                  f'số lần đổi dấu {(np.diff(np.sign(Lf)) != 0).sum()}')
    if len(ground):
        def flips(w):                                     # số lần đổi chiều xoay, bỏ qua lúc gần đứng yên
            sg = np.sign(w[np.abs(w) > 100])
            return int((np.diff(sg) != 0).sum())
        has_flight = r.fits is not None
        sel = np.arange(r.idx[-1] + 1, s.n) if has_flight else np.arange(s.n)
        label = f'Sau tiếp đất ({len(sel)} frame)' if has_flight else f'Cả track ({s.n} frame)'
        print(f'{label}, số lần đổi chiều xoay (bỏ |ω| < 100°/s): '
              f'WHAM {flips(df["omega_wham_deg_s"].to_numpy()[sel])}, '
              f'mục tiêu {flips(df["omega_muc_tieu_deg_s"].to_numpy()[sel])}, '
              f'sau sửa {flips(df["omega_sau_sua_deg_s"].to_numpy()[sel])}')


def plot(df, L_star, path):
    """rotation_fix.png: hướng thân, tốc độ xoay, L quanh trục dọc (WHAM / sau sửa / mục tiêu / info)."""
    f = df['frame'].to_numpy()
    fl = df['bay'].to_numpy()
    fig, ax = figure(3, (11, 9.5))
    if fl.any():
        shade(ax, f[fl][0], f[fl][-1])
    ax[0].plot(f, df['huong_wham_deg'], color=C['orange'], lw=2, label='WHAM')
    ax[0].plot(f, df['huong_sau_sua_deg'], color=C['aqua'], lw=2, label='sau sửa')
    ax[0].plot(f, df['huong_muc_tieu_deg'], color=C['muted'], lw=1.2, ls='--',
               label='mục tiêu (bay: L không đổi; chạm đất: quy hoạch động)')
    if 'huong_info_deg' in df:
        ok = df['info_w'].to_numpy() > 0
        ax[0].scatter(f[ok], df['huong_info_deg'].to_numpy()[ok], s=6, color=C['blue'], zorder=3, label='info (RGB)')
    ax[0].set_ylabel('hướng khung chậu (°)')
    title = (f'Sửa xoay quanh trục dọc (nền xám = pha bay), L* = {L_star:+.1f} kg·m²/s'
             if np.isfinite(L_star) else 'Sửa xoay quanh trục dọc (không có pha bay)')
    ax[0].set_title(title, loc='left')
    ax[0].legend(frameon=False, loc='upper left')
    ax[1].plot(f, df['omega_wham_deg_s'], color=C['orange'], lw=1.5, label='WHAM')
    ax[1].plot(f, df['omega_sau_sua_deg_s'], color=C['aqua'], lw=2, label='sau sửa')
    ax[1].plot(f, df['omega_muc_tieu_deg_s'], color=C['muted'], lw=1.2, ls='--', label='mục tiêu')
    ax[1].axhline(0, color=C['muted'], lw=1)
    ax[1].set_ylabel('tốc độ xoay khung chậu (°/s)')
    ax[1].legend(frameon=False, loc='lower right', ncol=3)
    ax[2].plot(f, df['L_v_wham'], color=C['orange'], lw=1.5, label='WHAM')
    ax[2].plot(f, df['L_v_sau_sua'], color=C['aqua'], lw=2, label='sau sửa')
    ax[2].axhline(0, color=C['muted'], lw=1)
    if np.isfinite(L_star):
        ax[2].axhline(L_star, color=C['muted'], lw=1.2, ls='--', label='L*')
    ax[2].set_ylabel('L quanh trục dọc (kg·m²/s)')
    ax[2].set_xlabel('frame')
    ax[2].legend(frameon=False, loc='upper right', ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


# ----------------------------------------------------------------------------------------------- chạy

def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    s = load_scene(args)
    flight = find_flight(args, s)
    if not flight.any() and not args.ice:
        sys.exit('Không tìm thấy pha bay và đang tắt --ice: không có gì để sửa.')

    # Hai giả thuyết và hướng thân của chúng
    poses = np.stack([s.track.pose, turn_around(s.track.pose, s.pelvis)])    # (2, N, 72)
    obs = np.stack([heading_deg(p[:, :3], s.e1, s.e2) for p in poses])     # (2, N) °

    info = None
    if args.info:
        info = load_info(args.info, s.track.frame_ids, args.info_min_conf, parse_ranges(args.info_off))
        print(f'Info: {(info["w"] > 0).sum()}/{s.n} frame dùng được, '
              f'độ tin trung bình {info["w"][info["w"] > 0].mean():.2f}')

    r = solve_target(args, s, obs, flight, info)
    new_pose, hyp, extra, gap, raw = apply_target(args, s, poses, obs, r)

    verts = verts_at_pelvis(s.smpl, new_pose, s.track.betas, s.pelvis)
    save_wham(os.path.join(args.out, 'wham_step2.pkl'), {args.track: with_new_pose(s.track, new_pose, verts, s.R_wc)})

    df, L_new = make_table(args, s, obs, r, new_pose, hyp, extra, gap, info)
    df.to_csv(os.path.join(args.out, 'rotation_fix.csv'), index=False)
    plot(df, r.L_star, os.path.join(args.out, 'rotation_fix.png'))
    print_summary(args, s, r, df, hyp, extra, raw, L_new)


if __name__ == '__main__':
    main()
