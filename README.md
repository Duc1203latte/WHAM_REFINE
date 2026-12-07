# WHAM-REFINE

Tinh chỉnh pose / mesh 3D của [WHAM](https://github.com/yohanshin/WHAM) chạy trên **video silhouette** (người bị bôi đen trên nền trắng để bảo vệ riêng tư).

Vì chỉ thấy bóng đen, WHAM không phân biệt được người quay mặt hay quay lưng về camera. Kết quả là có những cú xoay vô lý: đang bay mà đổi chiều xoay, lật trước/sau, nhầm trái/phải. Project này phát hiện và sửa các lỗi đó, rồi xuất lại kết quả cùng format với output WHAM (`wham_output.pkl`), kèm bảng số liệu và video so sánh.

## Trạng thái

| Phần | Thư mục | Nội dung | Trạng thái |
|---|---|---|---|
| Sửa hướng xoay | `rotation/` | Vật lý (L không đổi lúc bay, mô-men giới hạn khi chạm đất), quy hoạch động, dùng info.json nếu có | **Đang dùng** |
| Trước / sau | `front_back/` | Chọn nhìn camera / quay lưng theo đoạn (hướng đi, bàn chân, info) | Dùng khi không có info |
| Làm mượt | `stabilize/` | Betas cố định, bỏ đột biến, lọc thông thấp phép quay / vị trí (bước C) | **Đang dùng** (từ 2026-12-01) |
| Lấp frame mất dấu | `gap_fill/` | Nối track thành người, fit SMPL theo keypoint info + silhouette cho frame WHAM mất dấu | **Đang dùng** (từ 2026-12-01) |
| Video | `render/` | Mesh kiểu WHAM (một track / cả clip), skeleton | Đang dùng |
| Đánh giá | `report/` | So các bản với info RGB, độ giật, MPJPE / PA-MPJPE, đọc info.json | Đang dùng |
| Góc khớp BSM (COMETH) | | IK, inverse dynamics | Chưa làm |

Chi tiết: [`rotation/README.md`](rotation/README.md), [`front_back/README.md`](front_back/README.md).

**Kết quả chính:**
- Toe loop (trượt băng): sau tiếp đất, số lần đổi chiều xoay 14 → 4; đúng 9/9 frame đối chiếu RGB.
- Video tập vận động: video_8_seg_5 tổng xoay 3801° → 250°; có info.json thì trước / sau đúng 100% (video_2 cam1,
  video_5 cam2), lệch hướng tới RGB 31° → 13° (video_2), 87° → 8° (video_5 track 1).
- Làm mượt (bước C, video_5 track 1): số ô khớp giật > 30°/frame² 77 → 0, bước quay gốc lớn nhất 45° → 11°,
  gia tốc khung chậu 22 → 3.5 m/s²; IoU với silhouette và lệch keypoint RGB gần như giữ nguyên.

## Cấu trúc thư mục

```
WHAM-REFINE/
├── run_clip.py        chạy cả clip: mọi track → sửa xoay (→ trước / sau) → nối track + lấp → làm mượt → video
├── core/              thư viện dùng chung (không có script chạy)
│   ├── wham_io.py         đọc / ghi pkl WHAM, keypoint 2D, camera, SMPL, phép quay camera → world
│   ├── geometry.py        góc, trục dọc, hướng thân (heading), hướng mặt so với camera (facing)
│   ├── hypotheses.py      2 giả thuyết của một silhouette: WHAM / soi gương ("quay ngược")
│   ├── mass.py            khối lượng, khối tâm, quán tính, mô-men động lượng từ mesh SMPL
│   ├── silhouette.py      điểm thấp nhất, mask, frame đứng yên
│   ├── info.py            đọc <clip>_info.json (thông tin từ RGB), ghép keypoint COCO ↔ khớp SMPL
│   ├── jitter.py          chỉ số độ giật (gia tốc góc khớp, bước quay gốc, gia tốc khung chậu)
│   ├── metrics.py         MPJPE / PA-MPJPE (căn Procrustes), dùng cho 2D và 3D
│   └── plot_style.py      style biểu đồ chung
├── rotation/          sửa hướng xoay quanh trục dọc
│   ├── physics.py         quán tính / L theo frame, độ cao chân, pha bay
│   ├── flight.py          đường vật lý lúc bay
│   ├── dp.py              quy hoạch động (hướng, tốc độ)
│   ├── hyp_select.py      chọn giả thuyết cho cả chuỗi (Viterbi, phạt tay chân nhảy chỗ)
│   ├── fix_rotation.py    script sửa một track (--preset truot_bang | tap_van_dong)
│   └── measure.py         script chỉ đo
├── front_back/        chọn nhìn camera / quay lưng
│   ├── votes.py           các dấu hiệu, chia đoạn
│   ├── front_back.py      script
│   └── detect_flips.py    cách cũ (Viterbi), giữ để tham khảo
├── gap_fill/          link.py (nối track), keypoints.py (sắp nhãn trái / phải), priors.py (GMM SMPLify),
│                      fit.py (fit SMPL một khoảng trống, GPU), fill_gaps.py (script, có --holdout để kiểm chứng)
├── stabilize/         bước C: filters.py (bộ lọc quaternion / vị trí), stabilize.py (script)
├── render/            render_mesh.py (một track), render_clip.py (cả clip), check.py (skeleton), draw.py
├── report/            eval_rgb.py (so các bản với info RGB), eval_mpjpe.py (MPJPE / PA-MPJPE), read_info.py
├── env/               cài đặt môi trường: setup_env.sh, check_env.py, prepare_smpl.py, conda_spec.txt, requirements.txt
├── data/              dữ liệu đầu vào     ┐
├── models/            model SMPL, prior GMM (models/smplify/gmm_08.pkl) ├ không đưa lên git
└── output/            kết quả chạy        ┘
```

Mọi script chạy từ thư mục project, có `--help` tiếng Việt, và đầu mỗi file có mô tả + ví dụ lệnh.

## Cài đặt môi trường

Project chạy trong **WSL (Ubuntu)** với một env conda tên `wham-refine` (Python 3.9). Env này gom mọi thứ cần dùng:

| Thành phần | Phiên bản | Dùng cho |
|---|---|---|
| torch + CUDA | 1.11 + CUDA 11.3 | SMPL, render |
| pytorch3d | 0.7.2 | Render mesh kiểu WHAM |
| smplx | 0.1.28 | Dựng mesh SMPL |
| nimblephysics | 0.10.36 | Mô hình BSM (COMETH) |
| cvxpy (OSQP, Clarabel, SCS) | 1.6 | Tối ưu |
| numpy, scipy, pandas, matplotlib, opencv, imageio-ffmpeg | xem `env/requirements.txt` | Tính toán, biểu đồ, video H.264 |
| COMETH | cài editable | Mô hình BSM |

### Cần có trước

1. **WSL Ubuntu + GPU NVIDIA** với driver hỗ trợ CUDA 11.3.
2. **Miniconda** trong WSL.
3. **Repo WHAM đã cài theo hướng dẫn của WHAM,** gồm env conda `wham` có pytorch3d build sẵn và chumpy. Script lấy pytorch3d và chumpy từ env này, vì build pytorch3d từ source rất mất công. Renderer cũng lấy từ repo WHAM (`lib/vis/renderer.py`).
4. **Repo [COMETH](https://github.com/PARCO-LAB/Biomechanical-Model).**
5. **File zip SMPLify** (`mpips_smplify_public_v2.zip`, tải từ trang SMPLify sau khi đăng ký), chứa model SMPL neutral. Model SMPL có giấy phép riêng nên không có trong repo này.

### Dựng env

Mặc định script dùng đường dẫn của máy phát triển. Đặt biến môi trường cho đúng máy bạn trước khi chạy:

```bash
export CONDA=$HOME/miniconda3/bin/conda                 # conda dùng để tạo env
export WHAM_ENV=$HOME/miniconda3/envs/wham              # env của WHAM (lấy pytorch3d, chumpy)
export COMETH_DIR=/path/to/COMETH                       # repo COMETH
export SMPL_ZIP=/path/to/mpips_smplify_public_v2.zip    # zip SMPLify
export ENV_NAME=wham-refine                             # tên env sẽ tạo (tuỳ chọn)

bash env/setup_env.sh            # tạo env nếu chưa có, cài đặt, rồi kiểm tra
bash env/setup_env.sh --force    # xoá env cũ và tạo lại từ đầu
```

Từ Git Bash trên Windows, gọi qua WSL (cần `MSYS_NO_PATHCONV=1` để đường dẫn `/mnt/...` không bị đổi sai):

```bash
MSYS_NO_PATHCONV=1 wsl -e bash /mnt/d/WHAM-REFINE/env/setup_env.sh
```

**Script làm lần lượt:**
1. **Tạo env từ `env/conda_spec.txt`,** danh sách package conda (linux-64) giống env `wham`, trừ `cudatoolkit-dev`. Gói này chỉ cần khi build pytorch3d, và làm đầy `/tmp`.
2. **Cài package pip** từ `env/requirements.txt` (đã ghim phiên bản).
3. **Chép pytorch3d** từ env `wham` sang (cùng Python 3.9, torch 1.11 cu113 nên tương thích).
4. **Cài COMETH kiểu editable** (`pip install --no-deps -e $COMETH_DIR`).
5. **Chuẩn bị SMPL** bằng `env/prepare_smpl.py` (chạy bằng Python của env `wham`, vì cần chumpy):
   - giải nén `SMPL_NEUTRAL.pkl` vào `models/smpl/` và kiểm tra md5;
   - đổi sang `SMPL_NEUTRAL.npz` (mảng numpy thuần), nhờ vậy env `wham-refine` không cần chumpy.
6. **Kiểm tra** bằng `env/check_env.py`.

Không làm `conda create --clone wham` được, vì `lib64` của env `wham` có thể là symlink tạo tay và làm clone hỏng.

**Kết quả kiểm tra khi env đã đủ:**

```
[OK]   SMPL: verts WHAM sai 0.65 mm
[OK]   COMETH: BSM 49 DOF
[OK]   QP: OSQP OK
[OK]   render: raster CUDA OK (<tên GPU>)
[OK]   video: H.264 OK
Env sẵn sàng.
```

Chỉ kiểm tra lại env mà không cài: `$PY env/check_env.py`.

## Dữ liệu đầu vào

Mỗi clip đặt trong `data/<clip>/`. `run_clip.py` tự tìm file theo tên:

| File | Nội dung |
|---|---|
| `wham_*.pkl` hoặc `wham_output.pkl` | Output của WHAM (nhiều track) |
| `*_sil.mp4` hoặc `input_silhouette.mp4` | Video silhouette đã đưa vào WHAM |
| `calib.txt` | Thông số nội camera `fx fy cx cy` (WHAM ước lượng) |
| `tracking_results*.pth` | Keypoint 2D của WHAM (cần cho bước trước / sau) |
| `*_info.json` | [tuỳ chọn] Thông tin từng frame lấy từ RGB lúc tạo silhouette (hướng mặt, keypoint, ...). Dùng như dữ liệu mềm có trọng số |
| `rgb.mp4` | [tuỳ chọn] Video RGB thật. **Chỉ để kiểm chứng bằng mắt;** thuật toán không đọc |

`data/`, `models/`, `output/` không đưa lên git: video RGB là hình người thật, file pkl của WHAM nặng, và model SMPL có giấy phép riêng.

## Chạy

Trong WSL, từ thư mục project:

```bash
PY=$HOME/miniconda3/envs/wham-refine/bin/python

# Cả clip (mặc định preset tap_van_dong; có *_info.json thì tự dùng)
$PY run_clip.py --data data/video_2_seg_3_sil_cam1
# Clip trượt băng: preset truot_bang, không chạy bước trước / sau
$PY run_clip.py --data data/toeloop9_cam4 --preset truot_bang --front-back off
```

`run_clip.py` chạy lần lượt từng track, mỗi bước là một tiến trình riêng có chốt RAM (`--mem-limit`, mặc định 6000 MB).
Output trong `output/<clip>/`:

| File | Nội dung |
|---|---|
| `wham_refined.pkl` | Mọi track đã sửa, **cùng format output WHAM** |
| `tom_tat.csv` | Trạng thái, thời gian, RAM đỉnh từng track |
| `mesh_camera.mp4` | Video cả clip: trái WHAM gốc, phải đã sửa (frame được sửa có mesh cam) |
| `track_<id>/A/` | `fix_rotation.py`: `wham_step2.pkl`, `rotation_fix.csv` (hướng / tốc độ / L trước-sau từng frame), `rotation_fix.png`, `log.txt` |
| `track_<id>/AB/` | `front_back.py` (nếu chạy): `wham_step1.pkl`, `front_back.csv` (phiếu từng frame), `front_back.png` |
| `nguoi/` | Bước lấp (mặc định, bỏ bằng `--no-fill`): `wham_AB.pkl` (kết quả A / B gộp), `wham_filled.pkl`, `fill_gaps.csv` (nguồn từng frame: track / `lap_fit` / `noi_suy`, lệch keypoint, IoU), `nguoi_<id>/C/` (làm mượt theo người) |
| `track_<id>/C/` | `stabilize.py` (bỏ bằng `--no-stabilize`): `wham_stable.pkl`, `stabilize.csv` (khớp đột biến đã thay, góc / vị trí đổi từng frame) |

Chạy từng phần (ví dụ):

```bash
D=data/video_2_seg_3_sil_cam1; O=output/video_2_seg_3_sil_cam1/track_0
$PY rotation/fix_rotation.py --wham $D/wham_video_2_seg_3_sil_cam1.pkl --track 0 --silhouette $D/video_2_seg_3_sil.mp4     --calib $D/calib.txt --preset tap_van_dong --info $D/video_2_seg_3_info.json --out $O/A
$PY report/eval_rgb.py --run WHAM $D/wham_video_2_seg_3_sil_cam1.pkl --run da_sua $O/A/wham_step2.pkl     --info $D/video_2_seg_3_info.json --silhouette $D/video_2_seg_3_sil.mp4 --calib $D/calib.txt
$PY stabilize/stabilize.py --wham $O/A/wham_step2.pkl --track 0 --silhouette $D/video_2_seg_3_sil.mp4 --out $O/C
$PY report/eval_mpjpe.py --run WHAM $D/wham_video_2_seg_3_sil_cam1.pkl --run C $O/C/wham_stable.pkl     --info $D/video_2_seg_3_info.json --calib $D/calib.txt
$PY report/read_info.py $D/video_2_seg_3_info.json --csv output/video_2_seg_3_sil_cam1/info/info.csv
```

## Ghi chú

- **Giả định camera:** camera đứng yên. Mọi tính toán vật lý làm trong hệ camera, coi là hệ quán tính.
- **RAM:** từ 2026-12-01 `core/mass.py` và SMPL trong các bước mới chạy theo khối frame; track ~1400 frame: bước A ~1.9 GB (trước ~6 GB), bước C ~1.1 GB.
- **Ngôn ngữ:** tài liệu, comment và `--help` viết bằng tiếng Việt; tên biến và thuật ngữ giữ tiếng Anh.

## Lịch sử thay đổi

| Ngày | Thay đổi |
|---|---|
| 2026-10-27 | Bước 1 (`detect_flips.py`, Viterbi) và bước 2 (sửa xoay bằng vật lý) trên clip toe loop |
| 2026-11-05 | Ngưỡng thời gian tính theo giây (chạy được ở 25 fps); quy hoạch động viết dạng vector; track không có pha bay; cache điểm thấp nhất silhouette; `render_mesh.py --track-range` |
| 2026-11-08 | `render_clip.py`: video cả clip, gộp mọi track |
| 2026-11-09 | Video tập vận động: phạt tốc độ xoay, σ_θ theo hướng, giới hạn tốc độ (vấn đề A); `front_back.py` chọn trước / sau theo đoạn (vấn đề B) |
| 2026-11-17 | Dùng `<clip>_info.json` (RGB) trong quy hoạch động và bỏ phiếu; `eval_rgb.py`, `read_info.py` |
| 2026-11-30 | Sắp xếp lại code: `angles/` → `rotation/`, `flips/` → `front_back/` + `render/`, gom hàm chung vào `core/`, thêm `run_clip.py`, `--preset`. Kết quả số giống hệt bản trước (đã so từng ô). Code cũ dạng `[CŨ]` bỏ khỏi file, xem lịch sử git (commit `5f58861`) |
| 2026-12-01 | Chống giật: `rotation/hyp_select.py` (Viterbi chọn giả thuyết, `--hyp-select`, preset tap_van_dong dùng mặc định), bước C `stabilize/`, `core/mass.py` chạy theo khối (giảm RAM, số không đổi); đánh giá `core/jitter.py`, `core/metrics.py`, `report/eval_mpjpe.py`, thêm cột vào `eval_rgb.py` |
