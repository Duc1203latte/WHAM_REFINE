"""[MỚI 2026-12-01] Fit SMPL cho một khoảng trống (các frame WHAM không có pose) giữa hai track của cùng một người.

Chuỗi tối ưu = K frame cuối của track trước (cố định) + M frame trống (biến) + K frame đầu của track sau (cố định).
Biến mỗi frame trống: hướng gốc (axis-angle, hệ camera), 23 khớp (axis-angle), tịnh tiến SMPL. Betas cố định.

Khởi tạo: SLERP từng khớp và hướng gốc giữa hai đầu, tịnh tiến nội suy tuyến tính. Nếu info có hướng mặt (độ tin
cao) thì xoay gốc quanh trục dọc cho đúng hướng đó (tránh kẹt ở hướng ngược 180°).

Hàm mất mát (mỗi số hạng đã chuẩn hoá về cỡ 0..1, nhân trọng số W[...]):
    kp     keypoint 2D của info (RGB): 17 điểm COCO (mũi / mắt / tai lấy đỉnh mesh, còn lại lấy khớp SMPL).
           Lệch r chia chiều cao bbox người, hàm chịu ngoại lai Geman-McClure ρ = r² / (r² + σ²) (σ = 30% chiều
           cao, đổi theo giai đoạn: xem STAGES), trọng số = conf. Frame nghi đổi trái / phải (lr_swap_suspect) lấy min giữa ghép thường và ghép đổi.
    sil    1 - IoU mềm giữa mesh render (pytorch3d, soft silhouette) và silhouette, trong vùng cắt quanh người.
    smooth gia tốc 24 khớp 3D (m/frame²) trên cả chuỗi, kể cả chỗ nối với hai track: làm khoảng lấp liền mạch.
    root   gia tốc quay của hướng gốc trên cả chuỗi (không cho gốc quay ngoắt).
    gmm    prior tư thế GMM của SMPLify (gap_fill/priors.py).
    angle  phạt khuỷu / gối gập ngược.
    head   1 - cos(hướng thân - hướng info), trọng số yaw_conf (0 ở frame nghi đổi trái / phải).
Ba giai đoạn (STAGES): (1) chỉ hướng gốc + tịnh tiến; (2) mọi biến, σ keypoint rộng, chưa silhouette;
(3) mọi biến, mọi số hạng, σ hẹp.
"""
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R, Slerp

from core.geometry import heading_deg, unwrap_deg, wrap
from core.info import COCO_SMPL
from gap_fill.priors import GMMPrior, angle_prior

# 17 điểm COCO: 0 mũi, 1-2 mắt T/P, 3-4 tai T/P (đỉnh mesh SMPL, như SPIN), 5-16 khớp (core/info.py: COCO_SMPL)
FACE_VERTS = [332, 2800, 6260, 583, 4071]
COCO_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
POINT_W = np.ones(17)
POINT_W[[0, 1, 2, 3, 4]] = 0.5            # mặt: hay bị che khi cúi
POINT_W[[11, 12]] = 0.5                   # hông: khớp SMPL lệch hông COCO theo định nghĩa

# Chọn bằng --holdout trên video_5 track 1 frame 1350–1394 (2026-12-01): gmm 2e-4 giữ tay không giơ lên được (lệch
# keypoint 70 px); gmm 5e-6, smooth 0.005: tay giơ đúng, lệch keypoint 38 px, IoU 0.76, PA-MPJPE so với WHAM 156 mm
# (chỉ nội suy: 203 mm). gmm = 0 bám ảnh tốt nhất nhưng pose 3D dễ thành tư thế lạ.
W_DEFAULT = dict(kp=1.0, sil=1.0, smooth=0.005, gmm=5e-6, angle=1e-3, head=0.2, root=0.02)
# Các giai đoạn tối ưu. sigma: σ của Geman-McClure (theo chiều cao bbox). σ rộng khi pose còn lệch xa (khớp lệch
# > σ thì ρ bão hoà, gần như hết gradient: tay giơ lên đầu mà khởi tạo đang buông xuống sẽ không kéo lên được).
STAGES = [
    dict(body=False, sil=False, sigma=0.3, lr=0.01),   # 1: hướng gốc + vị trí
    dict(body=True, sil=False, sigma=0.5, lr=0.02),    # 2: mọi khớp, σ rộng, kéo tay chân về gần keypoint
    dict(body=True, sil=True, sigma=0.15, lr=0.01),    # 3: tinh chỉnh với silhouette, σ hẹp
]
ACC_SCALE = 0.01        # m/frame²: thang gia tốc khớp
ROOT_ACC_SCALE = np.radians(5.0)   # rad/frame²: thang gia tốc quay của gốc


def init_gap(left, right, M, up, e1, e2, info_th=None, info_w=None, w_min=0.5):
    """Khởi tạo M frame trống từ hai đầu.

    left / right: namespace có pose (K, 72), trans (K, 3) (frame cuối của left, frame đầu của right được dùng).
    Trả (pose (M, 72), trans (M, 3)).
    """
    t = (np.arange(M) + 1) / (M + 1)
    a, b = left.pose[-1].reshape(24, 3), right.pose[0].reshape(24, 3)
    pose = np.zeros((M, 24, 3))
    for j in range(24):
        pose[:, j] = Slerp([0, 1], R.from_rotvec(np.stack([a[j], b[j]])))(t).as_rotvec()
    pose = pose.reshape(M, 72)
    trans = left.trans[-1][None] * (1 - t[:, None]) + right.trans[0][None] * t[:, None]
    if info_th is not None and (info_w >= w_min).sum() >= 2:
        h0 = heading_deg(pose[:, :3], e1, e2)
        ok = info_w >= w_min
        hi = unwrap_deg(info_th[ok])
        hi = np.interp(np.arange(M), np.flatnonzero(ok), hi)        # nội suy chỗ info kém tin
        d = wrap(hi - h0)
        turn = R.from_rotvec(np.radians(d)[:, None] * up[None])
        pose[:, :3] = (turn * R.from_rotvec(pose[:, :3])).as_rotvec()
    return pose, trans


class SilhouetteRenderer:
    """Render soft silhouette (pytorch3d) trong vùng cắt vuông quanh người, cỡ S x S."""

    def __init__(self, K_crop, S, faces, device):
        from pytorch3d.renderer import (BlendParams, MeshRasterizer, MeshRenderer, RasterizationSettings,
                                        SoftSilhouetteShader)
        self.S, self.device = S, device
        self.K = torch.as_tensor(K_crop, dtype=torch.float32, device=device)
        self.faces = torch.as_tensor(faces.astype(np.int64), device=device)
        # sigma nhỏ: tam giác SMPL nhỏ hơn 1 pixel ở cỡ ảnh này; sigma 1e-4 cho alpha ~0.5 khắp nơi (loang lổ)
        sigma = 1e-5
        raster = RasterizationSettings(image_size=S, blur_radius=np.log(1 / 1e-4 - 1) * sigma, faces_per_pixel=16,
                                       max_faces_per_bin=50000)
        self.renderer = MeshRenderer(MeshRasterizer(raster_settings=raster),
                                     SoftSilhouetteShader(BlendParams(sigma=sigma, gamma=1e-4)))

    def __call__(self, verts):
        """verts (B, 6890, 3) hệ camera OpenCV -> alpha (B, S, S), hàng 0 là mép trên ảnh."""
        from pytorch3d.structures import Meshes
        from pytorch3d.utils import cameras_from_opencv_projection
        B = len(verts)
        cam = cameras_from_opencv_projection(                      # camera đứng ở gốc, R = I, t = 0
            R=torch.eye(3, device=self.device).expand(B, 3, 3), tvec=torch.zeros(B, 3, device=self.device),
            camera_matrix=self.K.expand(B, 3, 3), image_size=torch.tensor([[self.S, self.S]], device=self.device)
            .expand(B, 2))
        mesh = Meshes(verts=verts, faces=self.faces[None].expand(B, -1, -1))
        return self.renderer(mesh, cameras=cam)[..., 3]


def fit_gap(smpl, g, device, iters=(150, 300, 300), W=None, log=print):
    """Tối ưu một khoảng trống.

    g: namespace (xem gap_fill/fill_gaps.py: make_gap) gồm
        left, right       namespace pose (K, 72), trans (K, 3): frame cố định hai bên
        pose0, trans0     (M, 72), (M, 3) khởi tạo
        betas             (10,)
        kp (M, 17, 3), bbox_h (M,), swap (M,) bool      keypoint info; kp NaN = không có
        info_th, info_w   (M,) hướng info (°) và độ tin
        masks (M, S, S) float, K (3, 3), K_crop (3, 3), S        silhouette trong vùng cắt
        up, e1, e2        trục dọc / trục đo hướng (hệ camera)
    Trả namespace: pose (M, 72), trans (M, 3), verts (M, 6890, 3), joints (M, 24, 3), alpha (M, S, S),
    loss từng số hạng (dict), kp_px (M,) lệch keypoint trung bình (pixel).
    """
    W = {**W_DEFAULT, **(W or {})}
    f32 = dict(dtype=torch.float32, device=device)
    K_l, M = len(g.left.pose), len(g.pose0)
    fix_pose_l = torch.tensor(g.left.pose, **f32)
    fix_pose_r = torch.tensor(g.right.pose, **f32)
    fix_tr_l = torch.tensor(g.left.trans, **f32)
    fix_tr_r = torch.tensor(g.right.trans, **f32)
    root = torch.tensor(g.pose0[:, :3], **f32).requires_grad_()
    body = torch.tensor(g.pose0[:, 3:], **f32).requires_grad_()
    trans = torch.tensor(g.trans0, **f32).requires_grad_()
    betas = torch.tensor(g.betas, **f32)[None]
    Kt = torch.tensor(g.K, **f32)
    Jreg = smpl.J_regressor.to(device)

    kp = torch.tensor(np.nan_to_num(g.kp), **f32)
    conf = np.nan_to_num(g.kp[..., 2]) * (np.nan_to_num(g.kp[..., 2]) >= 0.3) * POINT_W[None]
    conf = torch.tensor(conf, **f32)
    bh = torch.tensor(np.nan_to_num(g.bbox_h, nan=1.0).clip(1, None), **f32)
    swap = torch.tensor(g.swap, device=device)
    masks = torch.tensor(g.masks, **f32)
    up, e1, e2 = (torch.tensor(x, **f32) for x in (g.up, g.e1, g.e2))
    info_th = torch.tensor(np.radians(np.nan_to_num(g.info_th)), **f32)
    info_w = torch.tensor(g.info_w, **f32)
    gmm = GMMPrior(device=device)
    sil_r = SilhouetteRenderer(g.K_crop, g.S, smpl.faces, device)

    def forward():
        pose = torch.cat([fix_pose_l, torch.cat([root, body], 1), fix_pose_r])
        tr = torch.cat([fix_tr_l, trans, fix_tr_r])
        B = len(pose)
        out = smpl(global_orient=pose[:, :3], body_pose=pose[:, 3:], betas=betas.expand(B, -1), transl=tr)
        v = out.vertices
        j = torch.einsum('jv,bvc->bjc', Jreg, v)
        return v, j

    def project(x):
        p = x @ Kt.T
        return p[..., :2] / p[..., 2:3]

    def losses(st):
        v, j = forward()
        vg, jg = v[K_l:K_l + M], j[K_l:K_l + M]
        pts = torch.cat([vg[:, FACE_VERTS], jg[:, COCO_SMPL[:, 1]]], 1)            # (M, 17, 3)
        uv = project(pts)
        L = {}
        # keypoint
        sig = st['sigma']
        r2 = ((uv - kp[..., :2]) ** 2).sum(-1) / bh[:, None] ** 2
        rho = r2 / (r2 + sig ** 2)
        r2s = ((uv[:, COCO_FLIP] - kp[..., :2]) ** 2).sum(-1) / bh[:, None] ** 2
        rho_s = r2s / (r2s + sig ** 2)
        den = conf.sum(1).clamp(min=1e-6)
        lk = (conf * rho).sum(1) / den
        lks = (conf * rho_s).sum(1) / den
        lk = torch.where(swap, torch.minimum(lk, lks), lk)
        L['kp'] = lk[conf.sum(1) > 0].mean() if (conf.sum(1) > 0).any() else lk.sum() * 0
        # độ mượt (cả chuỗi)
        acc = j[2:] - 2 * j[1:-1] + j[:-2]
        L['smooth'] = (acc ** 2).sum(-1).mean() / ACC_SCALE ** 2
        # gia tốc quay của gốc (cả chuỗi, kể cả chỗ nối): ||R_{t+1} - 2 R_t + R_{t-1}||² (gần bằng góc² khi nhỏ).
        # Không có số hạng này thì gốc có thể quay ~150° trong 4 frame (video_5 frame 1750–1755) vì chỉ phạt khớp.
        Rall = _rotvec_to_matrix(torch.cat([fix_pose_l[:, :3], root, fix_pose_r[:, :3]]))
        racc = Rall[2:] - 2 * Rall[1:-1] + Rall[:-2]
        L['root'] = (racc ** 2).sum((1, 2)).mean() / ROOT_ACC_SCALE ** 2
        # hướng thân so với info
        Rm = _rotvec_to_matrix(root)
        f = Rm[:, :, 2]
        th = torch.atan2(f @ e2, f @ e1)
        L['head'] = (info_w * (1 - torch.cos(th - info_th))).mean()
        if st['body']:
            L['gmm'] = gmm(body).mean()
            L['angle'] = angle_prior(body).mean()
        if st['sil']:
            alpha = sil_r(vg)
            inter = (alpha * masks).sum((1, 2))
            union = (alpha + masks - alpha * masks).sum((1, 2)).clamp(min=1.0)
            L['sil'] = (1 - inter / union).mean()
        return L

    for k, (st, n_it) in enumerate(zip(STAGES, iters)):
        params = [root, body, trans] if st['body'] else [root, trans]
        opt = torch.optim.Adam(params, lr=st['lr'])
        for it in range(n_it):
            opt.zero_grad()
            L = losses(st)
            total = sum(W[name] * v for name, v in L.items())
            total.backward()
            opt.step()
            if it == n_it - 1 or it % 100 == 0:
                log(f'      giai đoạn {k + 1} vòng {it:3d}: tổng {total.item():.4f} | ' +
                    ', '.join(f'{name} {v.item():.4f}' for name, v in L.items()))

    with torch.no_grad():
        v, j = forward()
        vg, jg = v[K_l:K_l + M], j[K_l:K_l + M]
        pts = torch.cat([vg[:, FACE_VERTS], jg[:, COCO_SMPL[:, 1]]], 1)
        uv = project(pts)
        e = ((uv - kp[..., :2]) ** 2).sum(-1).sqrt()
        c = (conf > 0).float()
        kp_px = ((e * c).sum(1) / c.sum(1).clamp(min=1)).cpu().numpy()
        kp_px[c.sum(1).cpu().numpy() == 0] = np.nan
        alpha = sil_r(vg).cpu().numpy()
    return SimpleNamespace(pose=torch.cat([root, body], 1).detach().cpu().numpy().astype(np.float64),
                           trans=trans.detach().cpu().numpy().astype(np.float64),
                           verts=vg.cpu().numpy(), joints=jg.cpu().numpy(), alpha=alpha,
                           loss={k: float(v) for k, v in L.items()}, kp_px=kp_px)


def _rotvec_to_matrix(rv):
    """Axis-angle (B, 3) -> ma trận quay (B, 3, 3), torch (công thức Rodrigues)."""
    from pytorch3d.transforms import axis_angle_to_matrix
    return axis_angle_to_matrix(rv)
