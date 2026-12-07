"""Phần vẽ dùng chung cho các script video: màu mesh, nhãn chữ, skeleton SMPL, renderer của WHAM.

- GRAY / ORANGE / BLUE: màu mesh (RGB 0..1) cho frame thường / frame được sửa / frame được lấp (WHAM mất dấu);
- label:         ghi chữ trắng viền đen lên ảnh (chỉ chữ không dấu: font của OpenCV không có dấu tiếng Việt);
- draw_skeleton: vẽ 24 khớp SMPL đã chiếu lên ảnh, tay chân trái xanh, phải cam (thấy chỗ nhầm trái / phải);
- wham_renderer: nạp lớp Renderer trong repo WHAM (lib/vis/renderer.py), để hình giống hệt video demo của WHAM.
"""
import os
import sys

import cv2
import numpy as np

from core.wham_io import SMPL_JOINT_NAMES, SMPL_PARENTS

GRAY = [0.8, 0.8, 0.8]
ORANGE = [0.95, 0.55, 0.25]
BLUE = [0.35, 0.6, 0.95]          # [MỚI 2026-12-01] frame được lấp (WHAM không có pose, gap_fill/)
SKELETON_BGR = {'left': (214, 120, 42), 'right': (52, 104, 235), 'mid': (200, 200, 200)}   # xanh / cam / xám
WHAM_ROOT = os.environ.get('WHAM_ROOT', '/home/Latte/projects/WHAM')


def label(img, text, y, scale=1.2, thick=6):
    """Ghi `text` ở góc trái, hàng y (pixel): viền đen dày `thick`, chữ trắng."""
    cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def joint_side(j):
    """'left' / 'right' / 'mid' theo tên khớp SMPL thứ j."""
    name = SMPL_JOINT_NAMES[j]
    return 'left' if name.startswith('left') else 'right' if name.startswith('right') else 'mid'


def draw_skeleton(img, uv, thick):
    """Vẽ skeleton SMPL lên ảnh BGR: uv (24, 2) pixel của 24 khớp, nối theo cây cha SMPL_PARENTS."""
    for j, p in enumerate(SMPL_PARENTS):
        if p >= 0:
            cv2.line(img, tuple(np.int32(uv[p])), tuple(np.int32(uv[j])), SKELETON_BGR[joint_side(j)], thick,
                     cv2.LINE_AA)
    for j in range(len(uv)):
        cv2.circle(img, tuple(np.int32(uv[j])), thick + 1, SKELETON_BGR[joint_side(j)], -1, cv2.LINE_AA)


def wham_renderer(wham_root=WHAM_ROOT):
    """Module renderer của repo WHAM (có Renderer, get_global_cameras). Cần pytorch3d."""
    sys.path.insert(0, wham_root)
    from lib.vis import renderer
    return renderer
