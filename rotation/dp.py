"""Quy hoạch động tìm hướng thân θ(t) hợp lý cho cả một đoạn frame (lúc chạm đất / không có pha bay).

Trạng thái mỗi frame là (hướng θ, tốc độ xoay ω) trên lưới 1° x 1°/frame. Mỗi bước sang frame sau:
    ω' = ω + a,   |a| <= a_max               đổi tốc độ có giới hạn (gia tốc góc)
    θ' = θ + ω'
và cộng chi phí:
    (τ / σ_τ)²                                 mô-men từ mặt đất τ = (I' ω' - I ω) / dt  (bảo toàn L khi τ = 0)
  + (min(lệch tới giả thuyết gần nhất, cap) / σ_θ)²     bám silhouette (WHAM hoặc soi gương, đều được)
  + (ω / σ_ω)²                               [tuỳ chọn] ưu tiên đứng yên (video tập vận động)
  + w_info · (min(|θ - θ_info|, cap_info) / σ_info)²     [tuỳ chọn] bám hướng từ info.json (RGB)
Đường đi có tổng chi phí nhỏ nhất là hướng mục tiêu cho từng frame.

Ý nghĩa:
- Phạt τ làm chiều xoay không đổi qua lại khi chỉ cần mô-men nhỏ (sửa lỗi "đổi chiều xoay" của WHAM).
- Phạt ω làm người đứng yên không tự xoay (vấn đề A).
- Chi phí silhouette có ngưỡng cắt cap, nên vài frame WHAM giật mạnh không kéo được cả đường.
- Silhouette không phân biệt nhìn camera / quay lưng; info thì có, nên khi có info, DP chọn luôn được trước / sau.
"""
import numpy as np

from core.geometry import wrap


def track_heading(obs, I_v, frames, fps, sig_th, sig_tau, cap, anchor=None, th0=0.0, w0=0.0,
                  w_max_dps=2400.0, a_max_dps2=28800.0, sig_w=None,
                  info_th=None, info_w=None, sig_info=30.0, cap_info=60.0):
    """Hướng thân tối ưu cho các frame `frames` (theo thứ tự duyệt).

    obs (2, N)    hướng của 2 giả thuyết ở mọi frame của track (°).
    I_v (N,)      quán tính quanh trục dọc (kg·m²).
    frames        chỉ số frame (trong track) theo thứ tự duyệt; đi ngược thời gian thì truyền chỉ số giảm dần và
                  w0 đổi dấu.
    sig_th        σ_θ (°): một số, hoặc mảng (N,) theo frame (ví dụ nhìn thẳng thì bám silhouette yếu hơn).
    sig_tau       σ_τ (N·m).  cap: ngưỡng cắt lệch tới giả thuyết (°).
    anchor        None: không neo, frame đầu được chọn hướng và tốc độ tuỳ ý (track không có pha bay).
                  Khác None: chỉ số frame neo (frame bay sát frames[0]), nơi có trạng thái (th0 °, w0 °/frame).
    w_max_dps, a_max_dps2: giới hạn |ω| (°/s) và |a| (°/s²), đổi sang °/frame theo fps
                  (ở 60 fps mặc định là 40 °/frame và 8 °/frame mỗi frame).
    sig_w         σ_ω (°/s) phạt tốc độ xoay; None = tắt (trượt băng: xoay đều không tốn gì).
    info_th, info_w (N,): hướng từ info.json và độ tin 0..1; None = không dùng.
    Trả (θ (°, trong [0, 360)), ω (°/frame)) cho từng frame trong frames.
    """
    sig_th_f = np.broadcast_to(np.asarray(sig_th, float), (obs.shape[1],))
    w_max = int(round(w_max_dps / fps))                   # °/frame
    a_max = max(1, int(round(a_max_dps2 / fps ** 2)))     # °/frame mỗi frame
    TH = np.arange(360)                                   # lưới hướng
    W = np.arange(-w_max, w_max + 1)                      # lưới tốc độ

    # D[θ, ω]: chi phí nhỏ nhất của đường đi tới trạng thái (θ, ω) ở frame hiện tại.
    # Không neo: mọi trạng thái ban đầu đều miễn phí; prev_I = I của frame đầu nên bước đầu giữ ω không bị phạt τ.
    if anchor is None:
        D = np.zeros((360, len(W)))
    else:
        D = np.full((360, len(W)), np.inf)
        D[int(round(th0)) % 360, int(np.argmin(np.abs(W - w0)))] = 0.0
    k_tau = np.pi / 180.0 * fps * fps                     # (kg·m² · °/frame) / frame -> N·m
    prev_I = I_v[frames[0] if anchor is None else anchor]
    w_cost = np.zeros(len(W)) if sig_w is None else (W * fps / sig_w) ** 2   # chi phí theo ô ω, mỗi frame
    backs = []                                            # truy vết: ω ở frame trước cho từng (θ, ω)

    for f in frames:
        # chi phí dữ liệu của mọi hướng θ ở frame f
        dd = np.abs(wrap(TH[:, None] - obs[:, f][None])).min(1)
        data = (np.minimum(dd, cap) / sig_th_f[f]) ** 2
        if info_th is not None and info_w[f] > 0 and np.isfinite(info_th[f]):
            di = np.abs(wrap(TH - info_th[f]))
            data = data + info_w[f] * (np.minimum(di, cap_info) / sig_info) ** 2

        # chuyển trạng thái: với mỗi ω mới, lấy ω cũ tốt nhất (trong ±a_max) cho từng θ cũ, rồi dời θ theo ω mới.
        # roll chỉ dời theo θ, không phụ thuộc ω cũ, nên lấy min trước rồi roll cho nhanh.
        newD = np.full_like(D, np.inf)
        bk = np.zeros(D.shape, np.int16)
        for j, wn in enumerate(W):
            lo, hi = max(0, j - a_max), min(len(W), j + a_max + 1)
            tau = (I_v[f] * wn - prev_I * W[lo:hi]) * k_tau                  # (k,) N·m
            c = D[:, lo:hi] + (tau / sig_tau) ** 2                           # (360, k) theo θ cũ
            k = c.argmin(1)                                                  # ω cũ tốt nhất cho từng θ cũ
            newD[:, j] = np.roll(c[TH, k], int(wn)) + data + w_cost[j]       # θ' = θ + ω'
            bk[:, j] = np.roll(lo + k, int(wn))
        backs.append(bk)
        D = newD
        prev_I = I_v[f]

    # truy ngược từ trạng thái cuối tốt nhất
    i, j = np.unravel_index(np.argmin(D), D.shape)
    th = np.zeros(len(frames))
    w = np.zeros(len(frames))
    for k in range(len(frames) - 1, -1, -1):
        th[k], w[k] = TH[i], W[j]
        jp = backs[k][i, j]
        i = (i - int(W[j])) % 360
        j = jp
    return th, w
