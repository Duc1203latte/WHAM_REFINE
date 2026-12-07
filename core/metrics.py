"""[MỚI 2026-12-01] Sai số khớp kiểu MPJPE / PA-MPJPE, dùng được cho cả 2D (pixel) và 3D (m).

- MPJPE (Mean Per Joint Position Error): trung bình khoảng cách giữa khớp dự đoán và khớp tham chiếu.
  Bản 3D thường căn khung chậu trước (trừ vị trí khung chậu của mỗi bên), để chỉ đo tư thế, không đo vị trí.
- PA-MPJPE (Procrustes-Aligned): trước khi đo, tìm phép đồng dạng (tỉ lệ s, phép quay R, tịnh tiến t) đưa khớp
  dự đoán sát khớp tham chiếu nhất (bình phương tối thiểu, thuật toán Umeyama), rồi mới đo. Bỏ qua lệch hướng toàn
  thân / kích thước / vị trí, chỉ còn lệch hình dạng tư thế.

Thuật toán Umeyama (X dự đoán, Y tham chiếu, K điểm, có trọng số w):
    μx, μy = trung bình có trọng số;  X0 = X - μx, Y0 = Y - μy
    Σ = Y0ᵀ diag(w) X0;   Σ = U S Vᵀ (SVD)
    D = diag(1, ..., 1, sign(det(U Vᵀ)))     (để R là phép quay, không phải phép soi gương)
    R = U D Vᵀ;  s = tr(S D) / Σ w ||X0||²;  t = μy - s R μx
"""
import numpy as np


def procrustes(X, Y, w=None):
    """Đưa X về sát Y bằng phép đồng dạng. X, Y (N, K, d), w (N, K) trọng số (0 = bỏ điểm), mặc định 1.

    Trả X đã căn (N, K, d). Frame có ít hơn d + 1 điểm trọng số > 0 thì trả NaN.
    """
    N, K, d = X.shape
    w = np.ones((N, K)) if w is None else np.asarray(w, float)
    out = np.full_like(X, np.nan, dtype=float)
    for n in range(N):
        m = w[n] > 0
        if m.sum() < d + 1:
            continue
        x, y, ww = X[n, m], Y[n, m], w[n, m] / w[n, m].sum()
        mx, my = ww @ x, ww @ y
        x0, y0 = x - mx, y - my
        S = (y0 * ww[:, None]).T @ x0
        U, sv, Vt = np.linalg.svd(S)
        D = np.eye(d)
        D[-1, -1] = np.sign(np.linalg.det(U @ Vt)) or 1.0
        Rm = U @ D @ Vt
        s = np.trace(np.diag(sv) @ D) / max(ww @ (x0 ** 2).sum(1), 1e-12)
        out[n] = s * (X[n] - mx) @ Rm.T + my
    return out


def joint_errors(P, G, w=None):
    """Khoảng cách từng khớp (N, K); điểm trọng số 0 (hoặc G là NaN) cho NaN."""
    e = np.linalg.norm(P - G, axis=-1)
    if w is not None:
        e = np.where(np.asarray(w) > 0, e, np.nan)
    return e


def frame_mean(e):
    """Trung bình theo khớp mỗi frame, bỏ NaN. (N, K) -> (N,), frame không có khớp nào: NaN."""
    ok = np.isfinite(e)
    return np.where(ok.any(1), np.nansum(np.where(ok, e, 0), 1) / np.maximum(ok.sum(1), 1), np.nan)


def mpjpe(P, G, w=None, root=None):
    """MPJPE từng frame (N,). root: chỉ số khớp gốc để căn (3D, thường 0 = khung chậu); None = không căn."""
    if root is not None:
        P = P - P[:, root:root + 1]
        G = G - G[:, root:root + 1]
    return frame_mean(joint_errors(P, G, w))


def pa_mpjpe(P, G, w=None):
    """PA-MPJPE từng frame (N,): căn Procrustes (đồng dạng) rồi đo."""
    return frame_mean(joint_errors(procrustes(P, G, w), G, w))
