"""Hướng thân lúc bay theo bảo toàn mô-men động lượng (dùng cho clip có cú nhảy, ví dụ trượt băng).

Lúc bay không có mô-men ngoài, nên L quanh trục dọc không đổi và hướng thân θ(t) phải theo đúng
    θ(t) = θ0 + L · ∫ dt / I(t)
với I(t) là quán tính quanh trục dọc (tính từ tư thế, rotation/physics.py). Cả đường θ(t) chỉ còn 2 ẩn (θ0, L),
luôn xoay một chiều và nhanh / chậm đúng theo tư thế (thu tay -> I giảm -> xoay nhanh).

Silhouette cho mỗi frame 2 hướng có thể (WHAM và soi gương, core/hypotheses.py); đường vật lý chỉ cần gần MỘT
trong hai. Silhouette không phân biệt được chiều xoay (soi gương cả đoạn bay cũng là một cú xoay hợp lệ theo
chiều kia), nên chiều xoay là tham số: ccw (ngược chiều kim đồng hồ nhìn từ trên), cw, hoặc auto.
"""
import numpy as np

from core.geometry import wrap

SIGN = {'ccw': 1, 'cw': -1}     # chiều xoay -> dấu của L; 'auto' không có trong dict


def fit_flight(obs, inv_I, fps, sign, L_max=60.0, L_step=0.25, cap=60.0):
    """Dò lưới (L, θ0) cho đường vật lý θ(t) = θ0 + L ∫dt/I.

    obs (2, M): hướng của 2 giả thuyết ở M frame bay (°). inv_I (M,): 1/I.
    sign: +1 chỉ thử L > 0, -1 chỉ thử L < 0.
    Sai số mỗi frame = khoảng cách góc tới giả thuyết gần hơn, cắt ở cap (°) rồi bình phương, nên vài frame lệch
    nhiều không kéo được cả đường.
    Trả (L, θ0, đường θ (M,) theo °, tổng sai số).
    """
    # ∫ dt / I theo hình thang, đổi rad -> ° để nhân với L ra °
    cum = np.degrees(np.r_[0.0, np.cumsum((inv_I[1:] + inv_I[:-1]) / 2.0)] / fps)
    th0 = np.arange(0.0, 360.0, 1.0)
    best = None
    for L in sign * np.arange(L_step, L_max + 1e-9, L_step):
        curve = th0[:, None] + L * cum[None]                                 # (360, M): mọi θ0 cùng lúc
        d = np.abs(wrap(curve[:, None, :] - obs[None])).min(1)               # (360, M): tới giả thuyết gần hơn
        cost = (np.minimum(d, cap) ** 2).sum(1)
        k = int(cost.argmin())
        if best is None or cost[k] < best[3]:
            best = (L, th0[k], curve[k], cost[k])
    return best


def trim_and_fit(obs, I_v, idx, fps, sign, cap, trim_deg, max_trim, min_len):
    """Fit đường vật lý, rồi cắt dần hai đầu pha bay khi đầu / cuối lệch > trim_deg so với cả hai giả thuyết.

    Đầu / cuối không khớp mô hình L không đổi nghĩa là còn đang đẩy khỏi mặt đất hoặc đã chạm đất. "Lệch" ở mỗi
    đầu là trung vị của 3 frame sát đầu đó, để một frame tình cờ khớp không giữ lại cả đoạn sai.
    Mỗi đầu cắt tối đa max_trim frame; dừng khi pha bay chỉ còn min_len frame.
    Trả (idx sau cắt, kết quả fit_flight).
    """
    a, b = 0, len(idx) - 1
    while True:
        sub = idx[a:b + 1]
        fit = fit_flight(obs[:, sub], 1.0 / I_v[sub], fps, sign, cap=cap)
        d = np.abs(wrap(fit[2][None] - obs[:, sub])).min(0)
        cut_a = np.median(d[:3]) > trim_deg and a < max_trim
        cut_b = np.median(d[-3:]) > trim_deg and len(idx) - 1 - b < max_trim
        if not (cut_a or cut_b) or b - a < min_len:
            return sub, fit
        a += int(cut_a)
        b -= int(cut_b)


def solve_flight(obs, I_v, idx, fps, chieu, cap, trim, trim_deg, max_trim_s):
    """Đường vật lý cho pha bay idx (chỉ số frame trong track).

    trim=True: cắt hai đầu pha bay theo mức khớp mô hình (khi pha bay tự suy; khai báo tay thì không cắt).
    Khi cắt dùng chiều --chieu (auto thì tạm dùng ccw: hai chiều đối xứng gương nên cho cùng kết quả cắt).
    Rồi fit cả hai chiều và chọn theo `chieu` (auto: chiều có sai số nhỏ hơn).
    Trả (idx sau cắt, dấu chiều được chọn, {dấu: kết quả fit_flight} của cả hai chiều).
    """
    sign = SIGN.get(chieu)
    if trim:
        idx, _ = trim_and_fit(obs, I_v, idx, fps, sign or 1, cap, trim_deg,
                              int(round(max_trim_s * fps)), int(round(0.2 * fps)))
    fits = {s: fit_flight(obs[:, idx], 1.0 / I_v[idx], fps, s, cap=cap) for s in (1, -1)}
    if sign is None:
        sign = min(fits, key=lambda s: fits[s][3])
    return idx, sign, fits
