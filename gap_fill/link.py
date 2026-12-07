"""[MỚI 2026-12-01] Nối các track của WHAM thành từng người.

Bộ tracking của WHAM mất dấu người (ví dụ lúc cúi gập trên video silhouette) thì đổi ID, nên một người bị cắt thành
nhiều track, giữa các track có khoảng trống không có pose (video_5 cam2: track 0, 1, 2, 3, 14 là cùng một người).

Hai track A (kết thúc trước) và B được nối khi:
    - không chồng nhau về thời gian: B bắt đầu sau khi A kết thúc;
    - khoảng trống <= max_gap_s giây;
    - khung chậu chiếu lên ảnh ở cuối A và đầu B cách nhau <= (r0 + v_img · thời gian trống) · chiều cao người
      trên ảnh (pixel). So trên ẢNH, không so 3D: mỗi track WHAM khởi tạo độ sâu riêng (video_5: track 1 kết thúc
      ở 5.5 m, track 2 bắt đầu ở 6.6 m chỉ 2 frame sau, trên ảnh chỉ lệch 70 px ~ 10% chiều cao người).
Duyệt track theo thứ tự bắt đầu; mỗi track nối vào chuỗi (người) gần nhất thoả điều kiện, không có thì mở chuỗi mới.
Nhiều người cùng lúc thì các track chồng nhau về thời gian, không thể nối vào cùng một chuỗi.
"""
import numpy as np


def link_tracks(frames, uv, height, fps, max_gap_s=5.0, r0=0.3, v_img=1.0):
    """Nhóm track thành người.

    frames: dict {tid: frame_ids (N,)}; uv: dict {tid: (2, 2)} khung chậu chiếu lên ảnh ở frame đầu / cuối (px);
    height: dict {tid: (2,)} chiều cao người trên ảnh ở frame đầu / cuối (px).
    r0: lệch cho phép khi trống 0 giây (theo chiều cao người); v_img: tốc độ dịch trên ảnh tối đa (chiều cao người / s).
    Trả list các chuỗi, mỗi chuỗi là list tid theo thời gian.
    """
    order = sorted(frames, key=lambda t: int(frames[t][0]))
    chains = []
    for tid in order:
        start = int(frames[tid][0])
        best, best_d = None, np.inf
        for ch in chains:
            last = ch[-1]
            end = int(frames[last][-1])
            gap = start - end - 1                         # số frame trống
            if gap < 0 or gap > max_gap_s * fps:
                continue
            h = 0.5 * (height[tid][0] + height[last][1])
            d = np.linalg.norm(uv[tid][0] - uv[last][1]) / h
            if d <= r0 + v_img * (gap + 1) / fps and d < best_d:
                best, best_d = ch, d
        if best is None:
            chains.append([tid])
        else:
            best.append(tid)
    return chains


def gaps_of(chain, frames):
    """Các khoảng trống của một chuỗi: list (tid trước, tid sau, frame đầu trống, frame cuối trống)."""
    out = []
    for a, b in zip(chain[:-1], chain[1:]):
        f0, f1 = int(frames[a][-1]) + 1, int(frames[b][0]) - 1
        if f1 >= f0:
            out.append((a, b, f0, f1))
    return out
