"""Đo vật lý của chuyển động xoay quanh trục dọc trong output WHAM (chỉ đo, không sửa).

Mỗi frame tính (rotation/physics.py):
    I_v  quán tính quanh trục dọc qua khối tâm (kg·m²)
    L_v  mô-men động lượng quanh trục dọc (kg·m²/s)
    ω    = L_v / I_v, tốc độ xoay "hiệu dụng" của toàn thân (°/s)
    τ    = dL_v/dt, mô-men ngoài mà mặt đất phải tạo ra (N·m)
Lúc bay L_v phải không đổi nên ω không được đổi dấu; frame đổi dấu / quá nhanh được gắn cảnh báo.

Output (thư mục --out): physics.csv (bảng theo frame), physics.png.
Ví dụ:
    python rotation/measure.py --wham data/toeloop9_cam4/wham_output.pkl \\
        --silhouette data/toeloop9_cam4/input_silhouette.mp4 --calib data/toeloop9_cam4/calib.txt --out <thư mục>
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from core.geometry import in_ranges, parse_ranges, vertical_axis                      # noqa: E402
from core.plot_style import C, figure, shade                                         # noqa: E402
from core.silhouette import lowest_points                                            # noqa: E402
from core.wham_io import estimate_R_wc, joints_from_verts, load_calib, load_smpl, load_wham  # noqa: E402
from rotation.physics import body_physics, detect_flight, foot_height, median_betas  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Đo vật lý chuyển động xoay quanh trục dọc của WHAM (không sửa).')
    ap.add_argument('--wham', required=True, help='pkl WHAM')
    ap.add_argument('--silhouette', required=True, help='video silhouette đã đưa vào WHAM')
    ap.add_argument('--calib', required=True, help='calib.txt (fx fy cx cy)')
    ap.add_argument('--out', required=True, help='thư mục output')
    ap.add_argument('--track', type=int, default=0)
    ap.add_argument('--fps', type=float, default=None, help='mặc định: đọc từ video silhouette')
    ap.add_argument('--density', type=float, default=1000.0, help='khối lượng riêng cơ thể (kg/m³)')
    ap.add_argument('--flight', default=None, help='khai báo tay pha bay "đầu-cuối" (frame video), bỏ qua tự suy')
    ap.add_argument('--max-rate', type=float, default=2000.0, help='tốc độ xoay tối đa hợp lý (°/s)')
    args = ap.parse_args(argv)
    if args.fps is None:
        args.fps = cv2.VideoCapture(args.silhouette).get(cv2.CAP_PROP_FPS)
    return args


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    # Đọc track, trục dọc, khung chậu
    track = load_wham(args.wham, args.track)
    smpl = load_smpl(batch_size=track.n)
    faces = smpl.faces.astype(np.int64)
    K = load_calib(args.calib)
    R_wc, _ = estimate_R_wc(track)
    up = vertical_axis(R_wc)
    pelvis = joints_from_verts(track.verts, smpl)[:, 0]

    # Vật lý toàn thân
    mass, com, I_v, L_v = body_physics(smpl, faces, track.pose, median_betas(track), pelvis, up, args.fps,
                                       args.density)
    omega = np.degrees(L_v / I_v)                           # °/s
    tau = np.gradient(L_v, 1.0 / args.fps)                  # N·m

    # Tốc độ xoay của riêng khung chậu (để so với ω toàn thân)
    root = track.root_cam
    pelvis_rate = np.r_[0, np.degrees((root[1:] * root[:-1].inv()).as_rotvec()) @ up] * args.fps

    # Pha bay
    foot = foot_height(track, lowest_points(args.silhouette), K, pelvis, up)
    if args.flight:
        flight = in_ranges(track.frame_ids, parse_ranges(args.flight))
    else:
        flight = detect_flight(com @ up, foot, args.fps)

    # Cảnh báo lúc bay: chiều chính = dấu của trung vị L_v trong pha bay
    flags = np.full(track.n, '', dtype=object)
    if flight.any():
        L_ref = np.median(L_v[flight])
        reversed_ = flight & (np.sign(omega) != np.sign(L_ref))
        too_fast = np.abs(omega) > args.max_rate
        flags[reversed_] = 'nguoc_chieu'
        flags[too_fast & ~reversed_] = 'qua_nhanh'
        flags[too_fast & reversed_] = 'nguoc_chieu+qua_nhanh'

    df = pd.DataFrame({
        'frame': track.frame_ids,
        'bay': flight,
        'chan_cao_m': (foot - np.median(foot[~flight]) if (~flight).any() else foot).round(3),
        'khoi_tam_cao_m': (com @ up - (com @ up)[~flight].min() if (~flight).any() else com @ up).round(3),
        'I_v_kgm2': I_v.round(3),
        'L_v_kgm2s': L_v.round(2),
        'omega_deg_s': omega.round(0),
        'omega_khung_chau_deg_s': pelvis_rate.round(0),
        'tau_ngoai_Nm': tau.round(1),
        'canh_bao': flags,
    })
    df.to_csv(os.path.join(args.out, 'physics.csv'), index=False)
    plot(df, args.max_rate, os.path.join(args.out, 'physics.png'))

    # Tóm tắt
    print(f'Khối lượng {mass[0]:.1f} kg (khối lượng riêng {args.density:.0f} kg/m³)')
    if flight.any():
        fb = track.frame_ids[flight]
        Lf = L_v[flight]
        print(f'Pha bay: frame {fb[0]}-{fb[-1]} ({flight.sum()} frame, {flight.sum() / args.fps:.2f} s)')
        print(f'  L_v trung vị {L_ref:.1f} kg·m²/s; dao động (độ lệch chuẩn / |trung vị|) {Lf.std() / abs(L_ref):.0%}')
        print(f'  ω ngược chiều chính: {(flags == "nguoc_chieu").sum() + (flags == "nguoc_chieu+qua_nhanh").sum()}'
              f'/{flight.sum()} frame; số lần đổi dấu ω: {(np.diff(np.sign(omega[flight])) != 0).sum()}')
        print(f'  |ω| max {np.abs(omega[flight]).max():.0f} °/s; > {args.max_rate:.0f} °/s: '
              f'{(np.abs(omega[flight]) > args.max_rate).sum()} frame')
    else:
        print('Không tìm thấy pha bay.')
    ground = ~flight
    print(f'Trên băng: |τ| trung vị {np.median(np.abs(tau[ground])):.0f} N·m, '
          f'p95 {np.percentile(np.abs(tau[ground]), 95):.0f} N·m')


def plot(df, max_rate, path):
    """physics.png: độ cao, quán tính, L, tốc độ xoay (nền xám = pha bay)."""
    f = df['frame'].to_numpy()
    fl = df['bay'].to_numpy()
    fig, ax = figure(4, (11, 11))
    if fl.any():
        shade(ax, f[fl][0], f[fl][-1])
    ax[0].plot(f, df['khoi_tam_cao_m'], color=C['blue'], lw=2, label='khối tâm')
    ax[0].plot(f, df['chan_cao_m'], color=C['orange'], lw=2, label='điểm thấp nhất silhouette')
    ax[0].set_ylabel('độ cao (m)')
    ax[0].set_title('Vật lý chuyển động xoay quanh trục dọc (nền xám = pha bay suy từ silhouette)', loc='left')
    ax[0].legend(frameon=False, loc='upper right')
    ax[1].plot(f, df['I_v_kgm2'], color=C['blue'], lw=2)
    ax[1].set_ylabel('I quanh trục dọc (kg·m²)')
    ax[2].plot(f, df['L_v_kgm2s'], color=C['blue'], lw=2)
    ax[2].axhline(0, color=C['muted'], lw=1)
    ax[2].set_ylabel('L quanh trục dọc (kg·m²/s)\nlúc bay phải nằm ngang')
    ax[3].plot(f, df['omega_khung_chau_deg_s'], color=C['orange'], lw=1.5, label='khung chậu')
    ax[3].plot(f, df['omega_deg_s'], color=C['blue'], lw=2, label='toàn thân ω = L/I')
    ax[3].axhline(0, color=C['muted'], lw=1)
    for sg in (1, -1):
        ax[3].axhline(sg * max_rate, color=C['muted'], lw=1, ls='--')
    bad = df['canh_bao'].astype(str).str.contains('nguoc_chieu').to_numpy()
    ax[3].scatter(f[bad], df['omega_deg_s'][bad], color=C['red'], s=18, zorder=3, label='ngược chiều lúc bay')
    ax[3].set_ylabel('tốc độ xoay quanh trục dọc (°/s)')
    ax[3].set_xlabel('frame')
    ax[3].legend(frameon=False, loc='lower right', ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == '__main__':
    main()
