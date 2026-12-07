"""[MỚI 2026-12-01] Prior tư thế cho bước fit SMPL (giống SMPLify, viết lại bằng torch).

- GMMPrior: hỗn hợp 8 Gauss trên 69 số axis-angle của 23 khớp, học từ dữ liệu mocap (file gmm_08.pkl của SMPLify,
  lấy trong D:\\mpips_smplify_public_v2.zip, đặt ở models/smplify/). Chi phí của pose x:
      min_k [ ½ (x - μ_k)ᵀ Σ_k⁻¹ (x - μ_k) - log c_k ],   c_k = w_k / sqrt((2π)^69 det Σ_k)
  tức -log của thành phần Gauss gần nhất. Pose lạ (khớp vặn kiểu người không làm được) có chi phí lớn.
- angle_prior: phạt khuỷu tay / gối gập ngược chiều: exp(±góc)², chỉ đáng kể khi gập sai chiều.
"""
import os
import pickle

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
GMM_PATH = os.path.join(ROOT, 'models', 'smplify', 'gmm_08.pkl')


class GMMPrior:
    """Prior GMM trên body pose (B, 69)."""

    def __init__(self, path=GMM_PATH, device='cpu'):
        with open(path, 'rb') as f:
            d = pickle.load(f, encoding='latin1')
        means = np.asarray(d['means'], np.float64)                     # (8, 69)
        covs = np.asarray(d['covars'], np.float64)                     # (8, 69, 69)
        w = np.asarray(d['weights'], np.float64)                       # (8,)
        prec = np.linalg.inv(covs)
        _, logdet = np.linalg.slogdet(covs)
        log_c = np.log(w) - 0.5 * (69 * np.log(2 * np.pi) + logdet)
        self.means = torch.tensor(means, dtype=torch.float32, device=device)
        self.prec = torch.tensor(prec, dtype=torch.float32, device=device)
        self.log_c = torch.tensor(log_c, dtype=torch.float32, device=device)

    def __call__(self, body_pose):
        """Chi phí (B,) cho body pose (B, 69)."""
        d = body_pose[:, None] - self.means[None]                      # (B, 8, 69)
        m = 0.5 * torch.einsum('bki,kij,bkj->bk', d, self.prec, d)     # (B, 8)
        return (m - self.log_c[None]).min(1).values


# chỉ số trong body_pose (69 số): khuỷu trái / phải (trục z), gối trái / phải (trục x), như SMPLify / SPIN.
# exp(sign · góc)² lớn khi góc cùng dấu với sign, tức gập sai chiều (gối gập đúng: góc x dương -> sign -1).
_ANGLE_IDX = [52, 55, 9, 12]
_ANGLE_SIGN = [1.0, -1.0, -1.0, -1.0]


def angle_prior(body_pose):
    """Phạt khuỷu / gối gập ngược (B,)."""
    sign = torch.tensor(_ANGLE_SIGN, device=body_pose.device)
    return (torch.exp(body_pose[:, _ANGLE_IDX] * sign) ** 2).sum(1)
