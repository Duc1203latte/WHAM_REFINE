"""[MỚI 2026-12-01] Lấp các frame mất dấu người: nối track thành người, fit SMPL cho khoảng trống.

- link.py       nối các track của cùng một người
- priors.py     prior tư thế GMM (SMPLify) và phạt gập ngược khớp
- fit.py        fit SMPL một khoảng trống (keypoint info + silhouette + prior + độ mượt), GPU
- fill_gaps.py  script chạy cho cả clip, có chế độ kiểm chứng --holdout
"""
