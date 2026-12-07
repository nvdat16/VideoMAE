# VideoMAE / Diving48 — train trên server GPU

Chuyển từ `Diving48_VideoMAE_Small_v8_share.ipynb` và các notebook
`Diving48_VideoMAE_{Small,Base,Large}_v8_clip2_OnlyProposed*.ipynb` (xem mục
[Notebook clip2](#notebook-clip2--only-proposed-small-base-large)) và
`Diving48_TimeSformer_Base_v8_clip2_OnlyProposed_local` (xem mục
[TimeSformer](#notebook-timesformer-base--only-proposed-2-3-5-clip)) sang script Python độc lập,
không cần Colab hay Google Drive. Chạy baseline mean pooling và proposed event-level
Transformer lần lượt, export kết quả rồi giải phóng GPU trước khi nạp model tiếp theo.

Giữ pipeline v8: gộp annotation train/test V2, chia theo lớp 70/15/15, seed 42;
16 frame × 4 clip/video; effective batch 48; LR 2e-5; weight decay 0.05;
dropout 0.25; label smoothing 0.05; tối đa 30 epoch; early stopping patience 3,
chọn best checkpoint theo validation macro F1. Label smoothing thực hiện một lần
trong loss của model. Giữ `accepts_loss_kwargs=False` để gradient accumulation đúng.

**Lưu ý về kết quả:** split v8 theo clip có thể đưa các clip cùng video gốc vào
train/val/test. Đây là cấu hình tái lập notebook v8, có nguy cơ rò rỉ dữ liệu;
không so sánh trực tiếp với kết quả trên split chính thức Diving48 V2.

## 1. Cài đặt (Linux, Python 3.10–3.12, NVIDIA GPU)

```bash
git clone https://github.com/nvdat16/VideoMAE.git
cd VideoMAE
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
nvidia-smi
# Ví dụ CUDA 12.4: chọn wheel CUDA phù hợp driver của server.
python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### NVIDIA GB10 / DGX Spark (Linux ARM64)

GB10 cần bản PyTorch hỗ trợ Blackwell. Không dùng lệnh cài torch 2.6 / cu124 ở trên.
Với Python 3.10–3.12, cài wheel CUDA 13.0 chính thức trước khi cài requirements:

```bash
python -m pip install --upgrade pip
python -m pip install --upgrade 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -m pip check
python - <<'PYCODE'
import platform
import torch
print("Architecture:", platform.machine())
print("Torch:", torch.__version__, "CUDA runtime:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA unavailable"
print("GPU:", torch.cuda.get_device_name(0))
print("Capability:", torch.cuda.get_device_capability(0))
x = torch.randn(256, 256, device="cuda", requires_grad=True)
(x @ x).square().mean().backward()
torch.cuda.synchronize()
print("CUDA forward/backward OK")
PYCODE
```

`nvidia-smi` hiển thị mức CUDA driver hỗ trợ; không xác nhận phiên bản runtime
mà PyTorch đang dùng. Kiểm tra bằng `torch.version.cuda` và phép tính CUDA ở trên.
Bản torch 2.9.1 cu130 có [wheel Linux aarch64 chính thức](https://download.pytorch.org/whl/cu130/torch/).
Chưa kiểm thử train CUDA trên GB10 trong môi trường phát triển này.

Bắt đầu với batch nhỏ, tăng sau khi xác nhận mức dùng bộ nhớ thực tế:

```bash
CUDA_VISIBLE_DEVICES=0 python -u train.py \
  --data-dir /path/to/Dataset --work-dir ./runs/diving48_gb10 \
  --batch-size 2 --eval-batch-size 2 --precision bf16
```

Lần đầu cần mạng để tải checkpoint/processor công khai
`MCG-NJU/videomae-small-finetuned-kinetics` (hoặc `videomae-base` ~380 MB, `videomae-large`
~1.3 GB với `--backbone`) vào Hugging Face cache.
Dùng `HF_HOME=/path/to/cache` nếu muốn chọn nơi lưu cache.

## 2. Dataset đúng cấu trúc trong ảnh

```text
/path/to/Dataset/
├── .cache/                    # bỏ qua
├── Blur/                      # bỏ qua
├── england_epl/               # bỏ qua
├── Original1206_COCO/         # bỏ qua
├── Original1206-YOLO/         # bỏ qua
├── UAV-YOLO/                  # bỏ qua
├── Diving48_rgb.tar.gz
├── Diving48_V2_train.json
├── Diving48_V2_test.json
└── Diving48_vocab.json        # cần có thêm file này nếu chưa có
```

Truyền đường dẫn tới **Dataset**, không phải tới thư mục cha. Chỉ đọc ba file JSON
và archive Diving48, không quét các dataset khác. JSON annotation phải là danh sách
record có `vid_name` và `label`; vocabulary là danh sách các danh sách từ mô tả lớp,
đúng định dạng notebook gốc.

Mặc định archive được giải nén một lần vào `<work-dir>/videos/`; cần khoảng 10–12 GB
cho video, cộng dung lượng checkpoint và kết quả. Nên dành ít nhất 25 GB trống.
Script tạo symlink để chia tập, không nhân ba dữ liệu video. Dataset gốc chỉ cần quyền đọc;
`work-dir` phải ghi được và filesystem hỗ trợ symlink. Không xóa hoặc di chuyển video
đã giải nén trong lúc sử dụng split.

## 3. Train

```bash
CUDA_VISIBLE_DEVICES=0 python -u train.py \
  --data-dir /path/to/Dataset \
  --work-dir ./runs/diving48_v8_small
```

Mặc định chạy cả hai model trên **một GPU**. Chọn GPU bằng `CUDA_VISIBLE_DEVICES`,
không chạy bằng `torchrun`. Batch tự chọn 8/4/2 theo bộ nhớ GPU, accumulation tương ứng
6/12/24 để giữ effective batch = 48. Đây là heuristic; nếu OOM, dùng batch nhỏ hơn
với **work-dir mới**, ví dụ `--batch-size 1`. Có thể giảm `--eval-batch-size 1`.

```bash
# Chỉ proposed, batch 2 x accumulation 24, 8 workers
CUDA_VISIBLE_DEVICES=0 python -u train.py \
  --data-dir /path/to/Dataset --work-dir ./runs/proposed_gpu0 \
  --model proposed --batch-size 2 --num-workers 8

# Chuẩn bị dữ liệu trước, không cần CUDA hay thư viện ML
python train.py --data-dir /path/to/Dataset \
  --work-dir ./runs/diving48_v8_small --prepare-only

# Đã giải nén: không cần file tar.gz
python train.py --data-dir /path/to/Dataset \
  --videos-dir /path/to/Diving48/rgb \
  --work-dir ./runs/diving48_extracted

# Chạy nền, giữ log sau khi ngắt SSH
nohup env CUDA_VISIBLE_DEVICES=0 python -u train.py \
  --data-dir /path/to/Dataset --work-dir ./runs/diving48_v8_small \
  > train.log 2>&1 &
tail -f train.log
```

### Notebook clip2 / Only Proposed (Small, Base, Large)

`Diving48_VideoMAE_{Small,Base,Large}_v8_clip2_OnlyProposed*.ipynb` dùng chung pipeline v8 ở trên,
chỉ khác: **2 clip** × 16 frame mỗi video, **chỉ train/test model proposed**, và đổi backbone.

| Notebook | `--backbone` | Checkpoint Hugging Face | Batch mặc định (A100 40GB) |
|---|---|---|---|
| `..._Small_v8_clip2_OnlyProposed_local` | `small` | `MCG-NJU/videomae-small-finetuned-kinetics` | 8 × accumulation 6 |
| `..._Base_v8_clip2_OnlyProposed_local` | `base` | `MCG-NJU/videomae-base` | 4 × accumulation 12 |
| `..._Large_v8_clip2_OnlyProposed` | `large` | `MCG-NJU/videomae-large` | 2 × accumulation 24 |

Batch tự chọn theo backbone và bộ nhớ GPU (small 8/4/2, base 4/2/1, large 2/1), luôn giữ
effective batch 48. Chạy bằng script (mỗi backbone một work-dir riêng; video giải nén một lần vào
`runs/diving48_data/videos` rồi dùng chung):

```bash
# Một lượt, cùng một GPU: base -> small -> large (all = base small large)
DATA_DIR=/path/to/Dataset GPU=0 scripts/train_clip2_proposed.sh base small large

# Chạy nền, giữ sau khi ngắt SSH; mỗi backbone có log riêng, run_all.log có cả tổng kết
DATA_DIR=/path/to/Dataset GPU=0 nohup scripts/train_clip2_proposed.sh all > run_all.log 2>&1 &
tail -f run_all.log

# Một backbone; hoặc mỗi GPU một backbone song song
DATA_DIR=/path/to/Dataset GPU=0 scripts/train_clip2_proposed.sh small
DATA_DIR=/path/to/Dataset GPU=1 scripts/train_clip2_proposed.sh large

# Tải từ Hugging Face như bản notebook _local (repo private: export HF_TOKEN=hf_...)
HF_REPO=username/diving48 GPU=0 scripts/train_clip2_proposed.sh all
```

Nhiều backbone chạy tuần tự, mỗi backbone một tiến trình nên GPU được giải phóng hoàn toàn trước
model sau. Backbone lỗi (ví dụ OOM) không chặn các backbone còn lại; cuối cùng script in tổng kết
OK/LỖI, thời gian và `model_comparison.csv` của từng backbone, trả mã 1 nếu có lỗi. Chạy lại đúng lệnh:
backbone đã xong chỉ nạp best checkpoint và export lại, backbone dở thì train tiếp từ checkpoint.

**4 clip, 5 clip** (hoặc số clip khác) dùng cùng script; video đã giải nén được dùng lại:

```bash
DATA_DIR=/path/to/Dataset GPU=0 nohup scripts/train_clip4_proposed.sh all --num-workers 12 > run_clip4.log 2>&1 &
DATA_DIR=/path/to/Dataset GPU=0 nohup scripts/train_clip5_proposed.sh all --num-workers 12 > run_clip5.log 2>&1 &
# tương đương: NUM_CLIPS=4 (hoặc 5) scripts/train_clip2_proposed.sh all ...
# baseline + proposed như notebook v8 gốc: thêm MODEL=both
# chạy clip4 sau khi clip2 xong: scripts/train_clip2_proposed.sh all && scripts/train_clip4_proposed.sh all
```

Work-dir là `runs/diving48_v8_<backbone>_clip<NUM_CLIPS>_<MODEL>` (clip2 proposed giữ tên cũ). Mỗi
epoch với 4 clip tốn khoảng gấp đôi thời gian và bộ nhớ so với 2 clip, 5 clip khoảng gấp 2,5 lần. Batch
tự chọn chỉ theo backbone và GPU, không theo số clip: nếu OOM thì truyền `--batch-size` nhỏ hơn (ước của 48). Nếu một backbone đang được tiến
trình khác train vào cùng work-dir, script bỏ qua backbone đó để không ghi chồng checkpoint.

### Notebook TimeSformer-Base / Only Proposed (2, 3, 5 clip)

`Diving48_TimeSformer_Base_v8_clip2_OnlyProposed_local (1).ipynb` dùng chung pipeline v8 và cùng
model proposed, chỉ đổi backbone sang **TimeSformer-Base** (`facebook/timesformer-base-finetuned-k400`,
~490 MB, tự tải vào Hugging Face cache lần đầu) với **8 frame/clip** (TimeSformer được pretrain 8 frame).
Trong script đây là `--backbone timesformer`; batch tự chọn như notebook: 4 × accumulation 12 trên GPU
≥ 35 GB (2 × 24 khi ≥ 20 GB, còn lại 1 × 48).

```bash
# 2 -> 3 -> 5 clip lần lượt trên GPU 0 (không truyền số clip = 2 3 5), chạy nền
DATA_DIR=/path/to/Dataset GPU=0 nohup scripts/train_timesformer_proposed.sh 2 3 5 --num-workers 12 \
  > run_timesformer.log 2>&1 &
tail -f run_timesformer.log

# Mỗi GPU một số clip, song song
DATA_DIR=/path/to/Dataset GPU=0 scripts/train_timesformer_proposed.sh 2
DATA_DIR=/path/to/Dataset GPU=1 scripts/train_timesformer_proposed.sh 3
DATA_DIR=/path/to/Dataset GPU=2 scripts/train_timesformer_proposed.sh 5

# Tương đương: NUM_CLIPS=3 scripts/train_clip2_proposed.sh timesformer
```

Work-dir là `runs/diving48_v8_timesformer_clip<N>_proposed`, run name
`proposed_timesformer_base_v8_clip<N>_diving48`; video giải nén ở `runs/diving48_data/videos` dùng chung
với các run VideoMAE. Mỗi số clip là một tiến trình riêng; số clip lỗi (ví dụ OOM) không chặn số clip sau,
cuối cùng in tổng kết và trả mã 1. Bộ nhớ và thời gian mỗi step tỉ lệ với số clip (5 clip ≈ 2,5 lần
2 clip); nếu OOM ở 5 clip, chạy lại riêng `... train_timesformer_proposed.sh 5 --batch-size 2` với
work-dir mới (xoá `runs/diving48_v8_timesformer_clip5_proposed` hoặc đặt `RUNS_DIR` khác). Kết quả tương ứng
`proposed_only_results_top1_top5_clip<N>.csv` của notebook là `final_outputs/model_comparison.csv`
(`num_frames` = 8).

### Notebook ViViT-Base (baseline + proposed, 4 clip)

`Diving48_ViViT_Base_v8.ipynb` dùng chung pipeline v8, đổi backbone sang **ViViT-Base**
(`google/vivit-b-16x2-kinetics400`, nạp không có pooler, processor `VivitImageProcessor`) với **32 frame/clip**,
**4 clip**, train **cả baseline lẫn proposed**. Trong script đây là `--backbone vivit`. Mỗi clip có 3136 token với
attention toàn cục nên rất tốn bộ nhớ: batch tự chọn 2 × accumulation 24 trên GPU ≥ 35 GB (như notebook), còn lại 1 × 48.

```bash
# Giống notebook: 4 clip, baseline -> proposed, cùng một GPU (chạy trong tmux)
DATA_DIR=/path/to/Dataset GPU=0 scripts/train_vivit.sh --num-workers 12 2>&1 | tee -a run_vivit.log

# Số clip khác / chỉ proposed
MODEL=proposed DATA_DIR=/path/to/Dataset GPU=0 scripts/train_vivit.sh 2 3 5 --num-workers 12

# Tương đương: MODEL=both NUM_CLIPS=4 scripts/train_clip2_proposed.sh vivit
# Trên Modal (từ Mac): baseline và proposed song song, mỗi model một H100
#   scripts/modal_train_vivit.sh                # = modal run --detach modal_train.py --backbone vivit --clips 4 --model baseline,proposed
#   MODEL=both scripts/modal_train_vivit.sh     # nối tiếp trên 1 H100 như notebook (lâu gấp đôi, dễ quá 24h/container)
```

Work-dir là `runs/diving48_v8_vivit_clip4_both`, run name `baseline_vivit_base_v8_diving48` và
`proposed_vivit_base_v8_diving48`. 32 frame × 4 clip khiến mỗi epoch lâu hơn VideoMAE-Base và TimeSformer nhiều lần.

Tham số sau tên backbone được chuyển cho `train.py` và áp dụng cho **mọi** backbone (ví dụ
`--num-workers 8`, `--precision bf16`). Không truyền `--batch-size` thì batch tự chọn riêng theo
từng backbone; `--batch-size` cố định nên chỉ dùng khi chạy một backbone. Nếu chạy song song nhiều backbone ngay lần đầu, script khóa bước giải nén
bằng `flock` (nếu có); không có `flock` thì chạy một backbone trước để giải nén xong. Tương đương
gọi trực tiếp:

```bash
CUDA_VISIBLE_DEVICES=0 python -u train.py --data-dir /path/to/Dataset \
  --videos-dir ./runs/diving48_data/videos \
  --work-dir ./runs/diving48_v8_base_clip2_proposed \
  --backbone base --num-clips 2 --model proposed
```

Từ Hugging Face trực tiếp bằng `train.py`: `--hf-repo user/ds` thay cho `--data-dir`; thêm
`--hf-subfolder` nếu file nằm trong thư mục con, `--hf-videos rgb` nếu video là thư mục `.mp4` thay vì
`Diving48_rgb.tar.gz`. File tải về nằm trong `<work-dir>/hf_download` và tự tải tiếp nếu bị ngắt.

Kết quả tương ứng `proposed_only_results_top1_top5_clip2.csv` của notebook nằm ở
`final_outputs/model_comparison.csv` (có cột `backbone`, `num_clips`, `num_frames`). Run name là
`proposed_videomae_<backbone>_v8_clip2_diving48`. Checkpoint Colab/notebook không resume được bằng
script; train lại từ đầu trên server.

Xem `python train.py --help` cho các tùy chọn. Mặc định fp16; GPU hỗ trợ có thể dùng
`--precision bf16`, hoặc `--precision fp32`. Giảm `--num-workers 0` khi RAM hạn chế
hoặc cần xem lỗi decode trực tiếp. Video lỗi sẽ dừng với tên file thay vì thay bằng
frame đen như notebook.

## Train trên Modal (H100)

`modal_train.py` chạy đúng script ở trên trong container Modal với GPU H100 80GB. Dữ liệu, video đã giải
nén, checkpoint và kết quả nằm trên Modal Volume `diving48`. Mỗi số clip chạy trên một H100 riêng, song song.

```bash
pip install modal
modal setup            # server không có trình duyệt: mở link in ra trên máy khác để đăng nhập

# Upload dữ liệu một lần (chỉ 4 file Diving48, ~10 GB)
D=/home/hieutb/NVDat/Dataset
for f in Diving48_rgb.tar.gz Diving48_V2_train.json Diving48_V2_test.json Diving48_vocab.json; do
  modal volume put diving48 "$D/$f" /Dataset/
done

# TimeSformer proposed, 2/3/5 clip; --detach: vẫn chạy khi ngắt kết nối sau khi các job đã khởi động
modal run --detach modal_train.py
modal run --detach modal_train.py --clips 4 --model both          # baseline + proposed, 4 clip
modal run --detach modal_train.py --backbone base --clips 2,4     # VideoMAE-Base
modal run --detach modal_train.py --args "--num-workers 12 --precision bf16"
# Dữ liệu từ Hugging Face thay vì upload (repo private: export HF_TOKEN=hf_... trước)
modal run --detach modal_train.py --hf-repo user/diving48
```

Lần đầu, hàm `prepare` giải nén video vào volume (10–30 phút) trước khi bắt đầu train; giữ lệnh chạy
(ví dụ trong tmux) tới khi in dòng "Train ...". Xem log trên dashboard Modal hoặc `modal app logs diving48-train`.
Mỗi container tối đa 24 giờ; volume được commit sau mỗi checkpoint epoch, nên chạy lại đúng lệnh là train
tiếp. Lấy kết quả về:

```bash
modal volume ls diving48 /runs
modal volume get diving48 /runs/diving48_v8_timesformer_clip2_proposed/final_outputs ./modal_results/clip2
```

Chi phí tính theo giây GPU (xem bảng giá H100 trên modal.com/pricing). Chạy song song 3 số clip không tốn
hơn chạy lần lượt, chỉ xong sớm hơn. Dừng: `modal app stop diving48-train`.

Hết credit / quá 24h: tải checkpoint về server (chạy trên server, cần `pip install modal && modal token new`)
rồi train tiếp bằng script server. Không tải `training_config.json`; đường dẫn best checkpoint được sửa tự động:

```bash
scripts/modal_pull.sh diving48_v8_vivit_clip4_baseline diving48_v8_vivit_clip4_proposed   # -> runs/..._clip4_both
DATA_DIR=/home/hieutb/NVDat/Dataset GPU=0 scripts/train_vivit.sh                          # resume từ epoch đã tải
```

Nhiều tài khoản Modal (mỗi tài khoản một profile, volume `diving48` riêng):

```bash
scripts/modal_accounts.sh list                  # dấu • là tài khoản đang dùng
scripts/modal_accounts.sh add acc3              # đăng nhập tài khoản mới qua trình duyệt
scripts/modal_accounts.sh use acc3              # chuyển tài khoản
scripts/modal_accounts.sh rename acc3 lab       # đổi tên profile
scripts/modal_accounts.sh remove lab            # xoá khỏi máy (sao lưu ~/.modal.toml.bak)
MODAL_PROFILE=lab modal run --detach modal_train.py ...   # dùng tài khoản khác cho một lệnh
```

## 4. Resume và kết quả

Chạy lại **cùng lệnh, cùng work-dir** để resume checkpoint đầy đủ mới nhất. Lưu mỗi epoch,
giữ tối đa hai checkpoint (best + latest). Mất phần epoch đang dở nếu tiến trình bị ngắt.
Khôi phục optimizer, scheduler, RNG và callback early stopping; run hoàn tất sẽ nạp best
checkpoint rồi đánh giá/export lại, không train lại.

`training_config.json` khóa cấu hình train và fingerprint split; script từ chối resume
nếu đổi cấu hình. Batch tự chọn lần đầu được giữ lại. Nếu đã dùng các flag khác mặc định
(epochs, precision, learning rate, seed, patience), giữ các flag đó khi chạy lại.
Muốn thí nghiệm mới, dùng `--work-dir` mới. Chỉ chạy **một tiến trình mỗi work-dir**.

```text
runs/diving48_v8_small/
├── videos/                          # giải nén một lần
├── prepared_70_15_15/                # symlink train/val/test, annotations.csv, label_map.json
├── training_config.json
├── checkpoints/<run>/
│   ├── checkpoint-<step>/
│   ├── epoch_metrics.csv
│   └── TRAINING_DONE.json
└── final_outputs/
    ├── model_comparison.csv
    ├── baseline/
    └── proposed/
        ├── metrics.json
        ├── classification_report.csv
        ├── confusion_matrix.csv
        ├── confusion_matrix.png
        ├── test_predictions.npz       # logits và labels
        ├── test_samples.csv           # đường dẫn video theo đúng thứ tự dự đoán
        └── model/                    # weights, processor, config, label map, tham số train
```

Hai model là `torch.nn.Module` tùy chỉnh, không nạp bằng `AutoModelForVideoClassification`.
Để nạp weights đã export, khởi tạo lớp tương ứng trong `videomae_local.models` với
`num_labels` lấy từ label map, rồi `load_state_dict(safetensors.torch.load_file(...))`.
Cần cùng backbone và cấu hình model; model proposed dùng `max_num_clips=max(num_clips, 8)`
(= 8 với 2 hoặc 4 clip) và `backbone_family="timesformer"` cho TimeSformer. Backbone, số clip và số
frame lưu trong `model/training_config.json`.

## Kiểm tra cục bộ

```bash
python -m unittest discover -s tests -v
python -m compileall -q train.py prepare_data.py videomae_local tests
bash -n scripts/train_clip2_proposed.sh scripts/train_timesformer_proposed.sh scripts/train_vivit.sh
```

Các test dữ liệu kiểm tra giải nén an toàn, split tất định, cache và phát hiện thiếu video.
Nếu đã cài requirements, smoke test CPU dùng VideoMAE nhỏ khởi tạo ngẫu nhiên để thử cả
hai kiến trúc, Trainer, lưu/nạp weights và resume sau một epoch, không tải model từ mạng.
Các test không xác nhận chất lượng model; train thực tế cần dataset và GPU.
Notebook gốc được giữ trong repo để đối chiếu.
