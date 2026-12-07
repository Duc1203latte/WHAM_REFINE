"""Hình học hướng thân: góc, trục thẳng đứng, hướng mặt so với camera.

Mọi phép đo hướng trong project dùng chung các hàm ở đây, để cùng một quy ước:

- Hệ camera của WHAM: x sang phải ảnh, y xuống dưới ảnh, z hướng vào cảnh.
- Trục thẳng đứng `up` (trong hệ camera) lấy từ phép quay camera -> world của WHAM (world có Y hướng lên).
- Hướng thân (heading) = hướng của trục z cơ thể SMPL (trục "mặt" của khung chậu) chiếu lên mặt ngang, đo
  bằng độ so với e1 = hướng nhìn của camera chiếu lên mặt ngang:
      0°    = quay lưng về camera (mặt cùng hướng với tia nhìn)
      ±180° = nhìn về camera
      ±90°  = đứng nghiêng
  Góc tăng = xoay ngược chiều kim đồng hồ nhìn từ trên xuống.
- Soi gương (giả thuyết "quay ngược", core/hypotheses.py) đổi hướng θ thành 180° - θ.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R


def wrap(a):
    """Đưa góc (°) về [-180, 180). Nhận số hoặc mảng."""
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def unwrap_deg(a):
    """Bỏ các bước nhảy 360° của dãy góc (°) để được đường liên tục (ví dụ -170 -> 175 thành -170 -> -185)."""
    return np.degrees(np.unwrap(np.radians(a)))


def vertical_axis(R_wc):
    """Trục thẳng đứng trong hệ camera (vector đơn vị, (3,)) từ phép quay camera -> world R_wc.

    World của WHAM có Y hướng lên, nên up_camera = R_wc⁻¹ · (0, 1, 0).
    """
    return R_wc.inv().apply([0.0, 1.0, 0.0])


def horiz(x, up):
    """Bỏ thành phần theo trục up của vector (..., 3), tức chiếu lên mặt ngang."""
    return x - (x @ up)[..., None] * up


def heading_basis(up):
    """Hai trục nằm ngang (e1, e2) để đo hướng thân.

    e1 = hướng nhìn của camera (trục z camera) chiếu lên mặt ngang, e2 = up × e1.
    Góc tăng = xoay theo quy tắc bàn tay phải quanh up = ngược chiều kim đồng hồ nhìn từ trên.
    """
    e1 = np.array([0.0, 0.0, 1.0]) - up[2] * up
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(up, e1)


def heading_deg(rotvec, e1, e2):
    """Hướng thân (°, trong [-180, 180]) từ hướng gốc khung chậu dạng axis-angle (N, 3) trong hệ camera."""
    f = R.from_rotvec(rotvec).apply([0.0, 0.0, 1.0])     # trục z cơ thể = hướng mặt
    return np.degrees(np.arctan2(f @ e2, f @ e1))


def facing(poses, pelvis, up):
    """Hướng mặt so với tia nhìn camera -> khung chậu, cho từng giả thuyết.

    poses (K, N, 72), pelvis (N, 3) hệ camera.
    Trục mặt (+z cơ thể) chiếu lên mặt ngang được f_h; tia nhìn chiếu lên mặt ngang được r_h.
    Trả (cos (K, N), |f_h| (K, N)):
      cos = f_h · r_h / |f_h|:  < 0 nhìn về camera, > 0 quay lưng, gần 0 đứng nghiêng;
      |f_h| nhỏ: thân không đứng (nằm, cúi gập) nên hướng mặt không rõ.
    Khác heading_deg ở chỗ so với tia nhìn tới chính người đó (người đứng lệch tâm ảnh vẫn đo đúng).
    """
    r = horiz(pelvis, up)
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    cos, norm = [], []
    for p in poses:
        f = horiz(R.from_rotvec(p[:, :3]).apply([0.0, 0.0, 1.0]), up)
        n = np.linalg.norm(f, axis=-1)
        cos.append(np.einsum('ni,ni->n', f, r) / np.maximum(n, 1e-6))
        norm.append(n)
    return np.array(cos), np.array(norm)


def parse_ranges(text):
    """Chuỗi đoạn frame '10-30,50-60' -> [(10, 30), (50, 60)] (gồm cả hai đầu). None hoặc '' -> []."""
    if not text:
        return []
    out = []
    for part in text.split(','):
        a, b = part.split('-')
        out.append((int(a), int(b)))
    return out


def in_ranges(frame_ids, ranges):
    """Mask (N,) bool: frame nằm trong một trong các đoạn (đầu, cuối)."""
    m = np.zeros(len(frame_ids), bool)
    for a, b in ranges:
        m |= (frame_ids >= a) & (frame_ids <= b)
    return m
