"""Chạy cả một clip: sửa mọi track của WHAM, gộp kết quả, render video so sánh.

Đầu vào: thư mục data của clip, gồm (tự tìm theo tên):
    wham_*.pkl | wham_output.pkl              output WHAM (nhiều track)
    *_sil.mp4  | input_silhouette.mp4         video silhouette đã đưa vào WHAM
    calib.txt                                 thông số nội camera
    tracking_results*.pth                     keypoint 2D của WHAM (cần cho bước trước / sau)
    *_info.json                               [tuỳ chọn] thông tin từ RGB (hướng mặt, ...)

Mỗi track (chạy LẦN LƯỢT, mỗi bước là một tiến trình riêng để giải phóng RAM, có chốt --mem-limit):
    A  rotation/fix_rotation.py   sửa hướng xoay (có info thì dùng luôn info)     -> track_<id>/A/
    B  front_back/front_back.py   chọn nhìn camera / quay lưng theo đoạn          -> track_<id>/AB/
       --front-back auto (mặc định): chỉ chạy B khi KHÔNG có info và preset tap_van_dong. Có info thì A đã chọn
       đúng trước / sau, chạy thêm B chỉ gây bước nhảy ở ranh giới đoạn (kết quả video_5, 2026-11-17).
    C  stabilize/stabilize.py     [MỚI 2026-12-01] làm mượt: betas cố định, bỏ đột biến, lọc thông thấp  -> track_<id>/C/
       (mặc định bật, --no-stabilize để bỏ)
[MỚI 2026-12-01] Mặc định (--fill): sau A / B của mọi track, nối các track của cùng một người và lấp frame WHAM mất
dấu (gap_fill/fill_gaps.py -> nguoi/), rồi chạy C cho từng NGƯỜI (nguoi/nguoi_<id>/C/). Khi đó wham_refined.pkl có
khoá là id người (= track đầu tiên của người đó), mỗi người một track liền mạch. --no-fill: như cũ (C theo track).
Sau đó:
    wham_refined.pkl     mọi track đã sửa, format WHAM (track lỗi giữ nguyên WHAM gốc)
    tom_tat.csv          trạng thái, thời gian, RAM đỉnh từng track
    mesh_camera.mp4      video cả clip: trái WHAM gốc, phải đã sửa (bỏ bằng --no-render)

Ví dụ (trong WSL, từ thư mục project):
    python run_clip.py --data data/video_2_seg_3_sil_cam1
    python run_clip.py --data data/toeloop9_cam4 --preset truot_bang --no-info
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

import joblib
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------------------------- tìm file

def find_one(folder, patterns, required=True):
    """File đầu tiên trong folder khớp một trong các mẫu glob (theo thứ tự ưu tiên). Không có: lỗi hoặc None."""
    for p in patterns:
        hits = sorted(glob.glob(os.path.join(folder, p)))
        if hits:
            return hits[0]
    if required:
        sys.exit(f'Không tìm thấy {" | ".join(patterns)} trong {folder}')
    return None


def find_inputs(args):
    """Đường dẫn các file đầu vào của clip (tham số gõ tay được ưu tiên). Trả dict."""
    d = args.data
    return {
        'wham': args.wham or find_one(d, ['wham_*.pkl', 'wham_output.pkl']),
        'silhouette': args.silhouette or find_one(d, ['*_sil.mp4', 'input_silhouette.mp4']),
        'calib': args.calib or find_one(d, ['calib.txt']),
        'tracking': args.tracking or find_one(d, ['tracking_results*.pth'], required=False),
        'info': None if args.no_info else (args.info or find_one(d, ['*_info.json'], required=False)),
    }


# ----------------------------------------------------------------------------------------------- chạy con

def run_guarded(cmd, log_path, mem_limit_mb):
    """Chạy lệnh con, ghi stdout + stderr vào log_path, dừng nếu RAM (RSS) vượt mem_limit_mb.

    RSS đọc từ /proc/<pid>/status mỗi giây (chỉ chạy được trên Linux / WSL).
    Trả (trạng thái 'OK' | 'LOI' | 'VUOT_RAM', số giây, RAM đỉnh MB).
    """
    t0 = time.time()
    peak = 0
    with open(log_path, 'w') as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        killed = False
        while p.poll() is None:
            try:
                with open(f'/proc/{p.pid}/status') as f:
                    rss = next(int(line.split()[1]) for line in f if line.startswith('VmRSS')) // 1024
                peak = max(peak, rss)
                if rss > mem_limit_mb:
                    p.kill()
                    killed = True
            except (FileNotFoundError, StopIteration, ProcessLookupError):
                pass
            time.sleep(1)
    status = 'VUOT_RAM' if killed else ('OK' if p.returncode == 0 else 'LOI')
    return status, round(time.time() - t0), peak


def show_log(path, skip=('WARNING',)):
    """In log của một bước (thụt vào), bỏ các dòng cảnh báo không cần thiết."""
    with open(path) as f:
        for line in f:
            if not line.startswith(skip):
                print('      ' + line.rstrip())


def run_track(tid, inp, args, py):
    """Chạy A (và B nếu cần) cho một track. Trả dict tóm tắt, gồm thư mục / tên file kết quả cuối."""
    tdir = os.path.join(args.out, f'track_{tid}')
    a_dir, b_dir = os.path.join(tdir, 'A'), os.path.join(tdir, 'AB')
    os.makedirs(a_dir, exist_ok=True)
    res = {'track': tid}

    cmd = [py, os.path.join(ROOT, 'rotation', 'fix_rotation.py'), '--wham', inp['wham'], '--track', str(tid),
           '--silhouette', inp['silhouette'], '--calib', inp['calib'], '--out', a_dir, '--preset', args.preset]
    if inp['info']:
        cmd += ['--info', inp['info']]
    st, sec, ram = run_guarded(cmd, os.path.join(a_dir, 'log.txt'), args.mem_limit)
    print(f'  [A] {st}, {sec} s, RAM đỉnh {ram} MB')
    show_log(os.path.join(a_dir, 'log.txt'))
    res.update(A=st, A_giay=sec, A_ram_mb=ram)
    if st != 'OK':
        return res
    res.update(final_pkl=os.path.join('A', 'wham_step2.pkl'), final_csv=os.path.join('A', 'rotation_fix.csv'))

    use_b = args.front_back == 'on' or (args.front_back == 'auto' and not inp['info'] and args.preset == 'tap_van_dong')
    if not use_b:
        return res
    if not inp['tracking']:
        print('  [B] bỏ qua: không có tracking_results*.pth')
        return res
    os.makedirs(b_dir, exist_ok=True)
    cmd = [py, os.path.join(ROOT, 'front_back', 'front_back.py'), '--wham', os.path.join(a_dir, 'wham_step2.pkl'),
           '--track', str(tid), '--silhouette', inp['silhouette'], '--tracking', inp['tracking'],
           '--calib', inp['calib'], '--out', b_dir]
    if inp['info']:
        cmd += ['--info', inp['info']]
    st, sec, ram = run_guarded(cmd, os.path.join(b_dir, 'log.txt'), args.mem_limit)
    print(f'  [B] {st}, {sec} s, RAM đỉnh {ram} MB')
    show_log(os.path.join(b_dir, 'log.txt'))
    res.update(B=st, B_giay=sec, B_ram_mb=ram)
    if st == 'OK':
        res.update(final_pkl=os.path.join('AB', 'wham_step1.pkl'), final_csv=os.path.join('AB', 'front_back.csv'))
    return res


def run_stabilize(tid, inp, args, py, res):
    """[MỚI 2026-12-01] Bước C: làm mượt kết quả cuối của A / B (stabilize/stabilize.py) -> track_<id>/C/.

    Thành công thì kết quả cuối của track là C/wham_stable.pkl (bảng csv cho video vẫn là bảng của A / B).
    """
    tdir = os.path.join(args.out, f'track_{tid}')
    c_dir = os.path.join(tdir, 'C')
    os.makedirs(c_dir, exist_ok=True)
    cmd = [py, os.path.join(ROOT, 'stabilize', 'stabilize.py'), '--wham', os.path.join(tdir, res['final_pkl']),
           '--track', str(tid), '--silhouette', inp['silhouette'], '--out', c_dir]
    st, sec, ram = run_guarded(cmd, os.path.join(c_dir, 'log.txt'), args.mem_limit)
    print(f'  [C] {st}, {sec} s, RAM đỉnh {ram} MB')
    show_log(os.path.join(c_dir, 'log.txt'))
    res.update(C=st, C_giay=sec, C_ram_mb=ram)
    if st == 'OK':
        res['final_pkl'] = os.path.join('C', 'wham_stable.pkl')
    return res


def run_fill(inp, args, py, wham, rows):
    """[MỚI 2026-12-01] Nối track thành người, lấp frame mất dấu (gap_fill/), làm mượt theo người, render.

    Thư mục nguoi/: wham_AB.pkl (kết quả A / B mọi track gộp lại; track lỗi giữ WHAM gốc), wham_filled.pkl và
    fill_gaps.csv (gap_fill/fill_gaps.py), nguoi_<id>/C/ (bước C cho từng người).
    Kết quả cuối wham_refined.pkl = {id người: track}. Trả True nếu xong, False nếu bước lấp lỗi.
    """
    ndir = os.path.join(args.out, 'nguoi')
    os.makedirs(ndir, exist_ok=True)
    merged = {}
    for tid, d in wham.items():
        r = next((r for r in rows if r['track'] == tid), None)
        ok = r is not None and isinstance(r.get('final_pkl'), str)
        merged[tid] = joblib.load(os.path.join(args.out, f'track_{tid}', r['final_pkl']))[tid] if ok else d
    ab_pkl = os.path.join(ndir, 'wham_AB.pkl')
    joblib.dump(merged, ab_pkl)

    cmd = [py, os.path.join(ROOT, 'gap_fill', 'fill_gaps.py'), '--wham', ab_pkl, '--silhouette', inp['silhouette'],
           '--calib', inp['calib'], '--out', ndir]
    if inp['info']:
        cmd += ['--info', inp['info']]
    print('===== nối track + lấp khoảng trống')
    st, sec, ram = run_guarded(cmd, os.path.join(ndir, 'log.txt'), args.mem_limit)
    print(f'  {st}, {sec} s, RAM đỉnh {ram} MB')
    show_log(os.path.join(ndir, 'log.txt'))
    if st != 'OK':
        return False

    filled_pkl = os.path.join(ndir, 'wham_filled.pkl')
    people = joblib.load(filled_pkl)
    final = {}
    for pid in people:
        print(f'===== người {pid}: làm mượt (C)')
        cdir = os.path.join(ndir, f'nguoi_{pid}', 'C')
        os.makedirs(cdir, exist_ok=True)
        out_pkl = os.path.join(cdir, 'wham_stable.pkl')
        if args.stabilize:
            cmd = [py, os.path.join(ROOT, 'stabilize', 'stabilize.py'), '--wham', filled_pkl, '--track', str(pid),
                   '--silhouette', inp['silhouette'], '--out', cdir]
            st, sec, ram = run_guarded(cmd, os.path.join(cdir, 'log.txt'), args.mem_limit)
            print(f'  [C] {st}, {sec} s, RAM đỉnh {ram} MB')
            show_log(os.path.join(cdir, 'log.txt'))
        final[pid] = joblib.load(out_pkl)[pid] if (args.stabilize and st == 'OK') else people[pid]
    refined = os.path.join(args.out, 'wham_refined.pkl')
    joblib.dump(final, refined)
    print(f'Đã ghi {refined} ({len(final)} người)')

    if args.no_render:
        return True
    out_mp4 = os.path.join(args.out, 'mesh_camera.mp4')
    cmd = [py, os.path.join(ROOT, 'render', 'render_clip.py'), '--wham', inp['wham'], '--steps', args.out,
           '--refined', refined, '--marks', os.path.join(ndir, 'fill_gaps.csv'), '--video', inp['silhouette'],
           '--out', out_mp4]
    print('===== render')
    st, sec, ram = run_guarded(cmd, os.path.join(args.out, 'render_log.txt'), args.mem_limit)
    print(f'  {st}, {sec} s, RAM đỉnh {ram} MB -> {out_mp4}')
    return True


# ----------------------------------------------------------------------------------------------- chạy

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Chạy cả clip: sửa mọi track của WHAM, gộp kết quả, render video.')
    ap.add_argument('--data', required=True, help='thư mục data của clip')
    ap.add_argument('--out', default=None, help='thư mục output (mặc định output/<tên thư mục data>)')
    ap.add_argument('--tracks', default=None, help='chỉ chạy các track này, ví dụ "0,1" (mặc định: mọi track)')
    ap.add_argument('--preset', choices=['tap_van_dong', 'truot_bang'], default='tap_van_dong',
                    help='bộ tham số của rotation/fix_rotation.py')
    ap.add_argument('--front-back', choices=['auto', 'on', 'off'], default='auto',
                    help='chạy bước trước / sau (B). auto: chỉ khi không có info và preset tap_van_dong')
    ap.add_argument('--no-info', action='store_true', help='không dùng *_info.json dù có')
    # [MỚI 2026-12-01]
    ap.add_argument('--stabilize', action=argparse.BooleanOptionalAction, default=True,
                    help='chạy bước C làm mượt (stabilize/stabilize.py); --no-stabilize để bỏ')
    ap.add_argument('--fill', action=argparse.BooleanOptionalAction, default=True,
                    help='nối track thành người và lấp frame mất dấu (gap_fill/), rồi làm mượt theo người; '
                         '--no-fill: như cũ, mỗi track riêng')
    ap.add_argument('--mem-limit', type=int, default=6000, help='RAM tối đa mỗi tiến trình con (MB)')
    ap.add_argument('--no-render', action='store_true', help='không render video')
    ap.add_argument('--wham', help='pkl WHAM (mặc định: tự tìm trong --data)')
    ap.add_argument('--silhouette', help='video silhouette (mặc định: tự tìm)')
    ap.add_argument('--calib', help='calib.txt (mặc định: tự tìm)')
    ap.add_argument('--tracking', help='tracking_results*.pth (mặc định: tự tìm)')
    ap.add_argument('--info', help='*_info.json (mặc định: tự tìm)')
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = os.path.join(ROOT, 'output', os.path.basename(os.path.normpath(args.data)))
    return args


def main(argv=None):
    args = parse_args(argv)
    inp = find_inputs(args)
    py = sys.executable
    os.makedirs(args.out, exist_ok=True)
    print('Đầu vào:')
    for k, v in inp.items():
        print(f'  {k:10s} {v}')

    wham = joblib.load(inp['wham'])
    tids = [int(t) for t in args.tracks.split(',')] if args.tracks else list(wham.keys())
    sizes = [f'{t} ({len(wham[t]["frame_ids"])} frame)' for t in tids]
    print('Track:', ', '.join(sizes))

    # Từng track, lần lượt
    rows = []
    for tid in tids:
        print(f'===== track {tid}')
        # [CŨ 2026-12-01]
        # rows.append(run_track(tid, inp, args, py))
        # [MỚI 2026-12-01] thêm bước C (làm mượt) sau A / B; khi lấp khoảng trống (--fill) thì C chạy sau, theo người
        res = run_track(tid, inp, args, py)
        if args.stabilize and not args.fill and isinstance(res.get('final_pkl'), str):
            res = run_stabilize(tid, inp, args, py, res)
        rows.append(res)
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.out, 'tom_tat.csv'), index=False)

    # [MỚI 2026-12-01] nối track thành người, lấp frame mất dấu, rồi làm mượt theo người
    if args.fill:
        if run_fill(inp, args, py, wham, rows):
            return
        print('  Lấp khoảng trống lỗi: quay về cách cũ (làm mượt từng track, không lấp)')
        if args.stabilize:
            rows = [run_stabilize(r['track'], inp, args, py, r) if isinstance(r.get('final_pkl'), str) else r
                    for r in rows]

    # Gộp mọi track (track không chạy được giữ nguyên WHAM gốc)
    merged = {}
    for tid, d in wham.items():
        r = next((r for r in rows if r['track'] == tid), None)
        if r is not None and isinstance(r.get('final_pkl'), str):
            merged[tid] = joblib.load(os.path.join(args.out, f'track_{tid}', r['final_pkl']))[tid]
        else:
            merged[tid] = d
    joblib.dump(merged, os.path.join(args.out, 'wham_refined.pkl'))
    print(f'Đã ghi {os.path.join(args.out, "wham_refined.pkl")} ({len(merged)} track)')

    # Video cả clip
    done = [r for r in rows if isinstance(r.get('final_pkl'), str)]
    if args.no_render or not done:
        return
    # các track có thể dừng ở bước khác nhau (A hoặc AB): chép kết quả cuối về cùng tên để render_clip đọc
    for r in done:
        tdir = os.path.join(args.out, f'track_{r["track"]}')
        shutil.copyfile(os.path.join(tdir, r['final_pkl']), os.path.join(tdir, 'final.pkl'))
        shutil.copyfile(os.path.join(tdir, r['final_csv']), os.path.join(tdir, 'final.csv'))
    out_mp4 = os.path.join(args.out, 'mesh_camera.mp4')
    cmd = [py, os.path.join(ROOT, 'render', 'render_clip.py'), '--wham', inp['wham'], '--steps', args.out,
           '--pkl-name', 'final.pkl', '--csv-name', 'final.csv', '--video', inp['silhouette'], '--out', out_mp4]
    print('===== render')
    st, sec, ram = run_guarded(cmd, os.path.join(args.out, 'render_log.txt'), args.mem_limit)
    print(f'  {st}, {sec} s, RAM đỉnh {ram} MB -> {out_mp4}')


if __name__ == '__main__':
    main()
