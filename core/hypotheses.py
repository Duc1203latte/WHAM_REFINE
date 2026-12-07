"""Hai giả thuyết cho cùng một silhouette: pose của WHAM và pose "quay ngược" (soi gương).

Silhouette là hình chiếu của cơ thể theo các tia nhìn từ camera. Soi gương cơ thể qua mặt phẳng đi qua khung
chậu và vuông góc với tia nhìn tới khung chậu (ma trận M_ray = I - 2 r rᵀ) cho ra gần đúng silhouette đó. Cơ thể
soi gương là "người quay ngược lại, trái <-> phải đổi chỗ". Vì vậy chỉ nhìn silhouette thì không phân biệt
được hai giả thuyết; mọi bước sửa trong project đều chọn giữa hai giả thuyết này.

Với pose SMPL: điểm p = R_gốc · b (b trong hệ cơ thể). Soi gương: M_ray · R_gốc · b = (M_ray · R_gốc · M_x) ·
(M_x · b), mà M_x · b chính là cơ thể soi gương trong hệ cơ thể, tức 23 khớp đổi trái <-> phải và đổi dấu y, z
của axis-angle (giống flip test của WHAM).

Hướng thân (core/geometry.py): soi gương đổi θ thành 180° - θ. Hai giả thuyết trùng nhau khi người đứng nghiêng
(θ = ±90°) và ngược hẳn nhau khi nhìn thẳng / quay lưng.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

from core.wham_io import SMPL_FLIP_PERM, WhamTrack, joints_from_verts, smpl_forward

HYP_NAMES = ['wham', 'quay_nguoc']     # chỉ số 0 / 1 của giả thuyết, dùng trong các bảng csv
M_X = np.diag([-1.0, 1.0, 1.0])        # soi gương qua mặt phẳng đối xứng của cơ thể (trục x cơ thể)


def mirror_body(body_pose):
    """Soi gương 23 khớp (N, 69) qua mặt phẳng đối xứng của cơ thể: đổi khớp trái <-> phải, đổi dấu y, z."""
    n = len(body_pose)
    p = np.concatenate([np.zeros((n, 1, 3)), body_pose.reshape(n, 23, 3)], 1)[:, SMPL_FLIP_PERM]
    p[..., 1:] *= -1
    return p[:, 1:].reshape(n, 69)


def reflect_matrix(ray):
    """Ma trận soi gương M = I - 2 r rᵀ cho mỗi tia (N, 3) -> (N, 3, 3)."""
    r = ray / np.linalg.norm(ray, axis=-1, keepdims=True)
    return np.eye(3) - 2 * r[:, :, None] * r[:, None, :]


def turn_around(pose, pelvis_cam):
    """Giả thuyết "quay ngược": soi gương cơ thể qua mặt phẳng vuông góc tia nhìn tới khung chậu.

    pose (N, 72) gốc trong hệ camera; pelvis_cam (N, 3) vị trí khung chậu trong hệ camera.
    Khung chậu giữ nguyên vị trí; trên ảnh, khớp trái mới nằm gần chỗ khớp phải cũ.
    """
    M = reflect_matrix(pelvis_cam)
    root = R.from_rotvec(pose[:, :3]).as_matrix()
    out = np.empty_like(pose)
    out[:, :3] = R.from_matrix(M @ root @ M_X).as_rotvec()
    out[:, 3:] = mirror_body(pose[:, 3:])
    return out


def reflect_points(points, pelvis_cam):
    """Soi gương các điểm (N, K, 3) qua cùng mặt phẳng như turn_around (dùng để kiểm tra)."""
    M = reflect_matrix(pelvis_cam)
    rel = points - pelvis_cam[:, None]
    return np.einsum('nij,nkj->nki', M, rel) + pelvis_cam[:, None]


def make_hypotheses(track: WhamTrack, smpl):
    """Pose, khớp và mesh của cả hai giả thuyết, khung chậu giữ đúng chỗ của WHAM.

    Trả (poses (2, N, 72), joints (2, N, 24, 3), verts (2, N, 6890, 3)), hệ camera.
    """
    pelvis = joints_from_verts(track.verts, smpl)[:, 0]
    poses = np.stack([track.pose, turn_around(track.pose, pelvis)])
    verts, joints = [], []
    for p in poses:
        v, j = smpl_forward(smpl, p, track.betas)
        off = pelvis - j[:, 0]                 # dời mesh để khung chậu trùng khung chậu WHAM
        verts.append(v + off[:, None])
        joints.append(j + off[:, None])
    return poses, np.stack(joints), np.stack(verts)
