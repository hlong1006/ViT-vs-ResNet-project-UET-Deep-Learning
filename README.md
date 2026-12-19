# ViT, ResNet, DeiT và Swin

Dự án phân tích **inductive bias** và **khả năng học theo lượng dữ liệu** của SmallViT và ResNet-18 tùy chỉnh, mở rộng với DeiT và Swin.

- **Dataset:** CIFAR-10, CIFAR-100, Tiny-ImageNet
- **Mốc dữ liệu train:** 10%, 50%, 100%

[Google Drive chung](https://drive.google.com/drive/folders/1MlTVdPWpktIs8tFy2v8-Z1Us7uvJbutn?usp=sharing)

## Mục lục

1. [Cài đặt chung](#1-cài-đặt-chung)
2. [Cấu trúc thư mục](#2-cấu-trúc-thư-mục)
3. [Dữ liệu và tiền xử lý](#3-dữ-liệu-và-tiền-xử-lý)
4. [Huấn luyện với các mốc dữ liệu](#4-huấn-luyện-với-các-mốc-dữ-liệu)
5. [Kết quả và checkpoint](#5-kết-quả-và-checkpoint)
6. [Ablation và phân tích](#6-ablation-và-phân-tích)

## 1. Cài đặt chung

Chạy mọi lệnh trong README từ **thư mục gốc dự án** (nơi có `src/` và `requirements.txt`).

- Python 3.10 trở lên.
- PyTorch 2.4 trở lên và torchvision 0.19 trở lên.
- GPU CUDA là tốt nhất; chạy CPU vẫn được nhưng rất chậm, và AMP chỉ bật khi có CUDA.

```bash
python -m pip install -r requirements.txt
```


## 2. Cấu trúc thư mục

```text
README.md
requirements.txt
configs/
  default_config.yaml      # Siêu tham số chung của 4 mô hình
scripts/
  train_resnet.py          # Chạy full ResNet-18 (9 mốc + ablation + analysis)
  train_vit.py             # Chạy full SmallViT (9 mốc + 6 ablation)
  train_deit.py            # Chạy full SmallDeiT (3 dataset, 100%)
  train_swin.py            # Chạy full Swin (3 dataset, 100%)
notebooks/
  resnet_results.ipynb     # Tổng hợp bảng kết quả & đường cong ResNet-18
  vit_results.ipynb        # Tổng hợp bảng kết quả & đường cong SmallViT
  deit_results.ipynb       # Tổng hợp bảng kết quả & loss DeiT
  swin_results.ipynb       # Tổng hợp bảng kết quả Swin & so sánh 4 mô hình
outputs/
data/
src/
  data_utils.py            # Dữ liệu dùng chung
  analysis_utils.py        # Phân tích attention, Grad-CAM
  ViT/
    model.py
    trainer.py
    train.py
    ablation.py
  ResNet/
    model.py
    trainer.py
    train.py
    ablation.py
    analysis.py
  DeiT/
    model.py
    vit.py
    resnet.py
    trainer.py
    training_utils.py
    prepare_data.py
    train.py
  Swin/
    model.py
    trainer.py
    training_utils.py
    prepare_data.py
    train.py
```


## 3. Dữ liệu và tiền xử lý

### 3.1. Cấu trúc thư mục dữ liệu

Cấu trúc chuẩn mà loader ViT/ResNet sử dụng:

```text
data/
  cifar-10-batches-py/
  cifar-100-python/
  tiny-imagenet-200/
    train/
    val/
  splits/
    cifar10/
      train_idx_10.npy
      train_idx_50.npy
      train_idx_100.npy
      val_idx.npy
    cifar100/
      train_idx_10.npy
      train_idx_50.npy
      train_idx_100.npy
      val_idx.npy
    tinyimagenet/
      train_idx_10.npy
      train_idx_50.npy
      train_idx_100.npy
      val_idx.npy
```

- File `.npy` trong `splits/` chỉ chứa chỉ số ảnh, không chứa ảnh hay embedding. Cần dữ liệu gốc đã giải nén và cùng một bộ split đã chốt để so sánh công bằng giữa các mô hình.

### 3.2. Chia dữ liệu

| Dataset | Ảnh | Số class | Train/class gốc | Val/class |
|---|---|---|---|---|
| CIFAR-10 | 32×32 | 10 | 5000 | 500 |
| CIFAR-100 | 32×32 | 100 | 500 | 50 |
| Tiny-ImageNet | 64×64 | 200 | 500 | 50 |

Quy ước:

- Nếu chưa có file split, code tạo split stratified theo class bằng seed 42. Nếu bộ split dùng chung đã có đủ bốn file `.npy`, code xác thực rồi giữ nguyên; seed huấn luyện không thay đổi split đó. Train và validation không giao nhau.
- Nếu chỉ có một phần các file split, code dừng với lỗi thay vì tự tạo lại và ghi đè bộ split chung.
- Các tập train lồng nhau: 10% ⊂ 50% ⊂ 100%.
- Val được tách từ train gốc trước, sau đó các mốc 10/50/100% được tính trên phần còn lại. Vì vậy "100%" tương ứng 90% train gốc và "10%" tương ứng khoảng 9% train gốc. 
- Test là tập test chính thức. Với Tiny-ImageNet, thư mục `val/` được dùng làm test vì `test/` không có nhãn.

| Dataset | Val | 100% | 50% | 10% |
|---|---|---|---|---|
| CIFAR-10 | 5,000 | 45,000 | 22,500 | 4,500 |
| CIFAR-100 | 5,000 | 45,000 | 22,500 | 4,500 |
| Tiny-ImageNet | 10,000 | 90,000 | 45,000 | 9,000 |



### 3.3. Tiền xử lý và augmentation

| Giai đoạn | Các bước |
|---|---|
| Train (`basic`, mặc định) | ToRGB → RandomCrop (padding = kích thước/8) → RandomHorizontalFlip → ToTensor → Normalize |
| Train (`strong`) | Thêm RandAugment (2 ops, magnitude 9) và RandomErasing (p=0.25) |
| Val / Test | ToRGB → ToTensor → Normalize, không augmentation |

- Mean/std được cố định riêng cho từng dataset trong `DATASET_CONFIGS`.
- Không resize ảnh: giữ 32×32 (CIFAR) hoặc 64×64 (Tiny-ImageNet).
- Chọn checkpoint bằng Val Top-1. Sau khi train, nạp checkpoint tốt nhất rồi mới đánh giá test.

## 4. Huấn luyện với các mốc dữ liệu

```bash
python -m src.ViT.train --dataset cifar100 --ratio 100
python -m src.ResNet.train --dataset cifar100 --ratio 100
python -m src.DeiT.train --dataset cifar100 --ratio 100
python -m src.Swin.train --dataset cifar100 --ratio 100
```

Thay `cifar100` bằng `cifar10` hoặc `tinyimagenet`.

| Mô hình | `--dataset all` | `--ratio` |
|---|---|---|
| ViT | Không (chạy từng dataset) | Bắt buộc chỉ định |
| ResNet | Có | Bỏ trống sẽ chạy cả ba tỷ lệ |
| DeiT | Có | Mặc định 100% |
| Swin | Có | Mặc định 100% |

```bash
python -m src.DeiT.train --dataset all --ratio 100
python -m src.Swin.train --dataset all --ratio 100
```

### 4.1. Cấu hình ViT và ResNet

**ViT**
- `SmallViT`: patch embedding bằng Conv2d, CLS token, learned positional embedding, 12 block pre-LN, `embed_dim=256`, 8 head.
- Patch size tự chọn theo ảnh: ảnh 32 dùng patch 4, ảnh 64 dùng patch 8, nên luôn có lưới 8×8 = 64 patch.
- Tối ưu: AdamW, `lr=1e-3`, `weight_decay=0.05` (không áp dụng cho bias, norm, pos_embed, cls_token). Warmup 5 epoch rồi cosine decay, grad clip 1.0, AMP khi có CUDA.
- Mặc định: 60 epoch, batch 128, seed 42.

**ResNet (`CIFARResNet18`)**
- ResNet-18 tùy chỉnh với `base_width=60` (độ rộng các stage 60/120/240/480, khoảng 9,87M tham số theo chú thích trong code, nhằm khớp với ViT).
- Stem mặc định `cifar` (conv 3×3, stride 1, không maxpool). Có thêm `imagenet` (7×7 s=2 + MaxPool) và `patchify` (4×4 s=4) dùng cho ablation.
- Tối ưu: SGD momentum 0,9, `lr=0.1`, `weight_decay=5e-4`, label smoothing 0,1, `CosineAnnealingLR` (`eta_min=1e-5`, không warmup), AMP khi có CUDA, không grad clip.
- Mặc định: 60 epoch, batch 128 (CIFAR-10/100) / 64 (Tiny-ImageNet), seed 42, augmentation `basic` (đổi bằng `--aug_type strong`), `--num_workers 2`.
- Chạy `python -m src.ResNet.train` không có tham số sẽ train CIFAR-100 với cả ba mốc 10/50/100%; dùng `--dataset all --ratio all` để chạy đủ 9 cấu hình.
- Đầu ra: `outputs/checkpoints/resnet_<dataset>_<ratio>_best.pth` (kèm `dataset`, `ratio`, `num_classes`, `base_width` và điểm test), `_last.pth` khi dùng `--resume`, log `outputs/logs/resnet_<dataset>_<ratio>_best_log.csv`, và bảng `outputs/tables/resnet_scaling_summary.csv` (gộp với các lần chạy trước, trùng dataset và ratio thì giữ dòng mới nhất).
- Các file `resnet_*_best.pth` này chính là teacher của DeiT.



### 4.2. Kiến trúc DeiT và Swin

**DeiT (`SmallDeiT`)**
- Kế thừa `SmallViT`: cùng 12 block, `embed_dim=256`, 8 head, patch size = `img_size // 8`.
- Thêm distillation token và head phụ `head_dist`; positional embedding dài `num_patches + 2`.
- Hard distillation: `loss = (1 - α)·CE(head cls, nhãn thật) + α·CE(head dist, nhãn teacher dự đoán)`, với `α = 0,5` (đổi bằng `--alpha`).
- Khi train model trả về `(cls, dist)`; khi eval trả về trung bình logits hai head.

**Swin** (`torchvision.models.swin_transformer.SwinTransformer` thu nhỏ)
- Patch size = `img_size // 16` (2 cho ảnh 32, 4 cho ảnh 64), `embed_dim=56`, `depths=[2, 2, 6, 2]`, `num_heads=[2, 4, 8, 16]`, window 4×4.
- Dropout 0,1, stochastic depth 0,1. Chỉ hỗ trợ ảnh 32 hoặc 64, cần `torchvision` có Swin.

**Chung cho DeiT/Swin**
- AdamW, warmup + cosine decay, grad clip 1.0, AMP khi có CUDA, không label smoothing.
- Không weight decay cho bias, norm, `pos_embed`, `cls_token`, `dist_token`, `relative_position_bias_table`.
- Augmentation cố định là `basic`.

### 4.3. Teacher và cấu hình DeiT/Swin

DeiT cần checkpoint ResNet cùng dataset và cùng tỷ lệ, ví dụ:

```text
outputs/checkpoints/
  ├── resnet_cifar10_100_best.pth
  ├── resnet_cifar100_100_best.pth
  └── resnet_tinyimagenet_100_best.pth
```

- `--teacher-dir` mặc định là `outputs/checkpoints/`. Có thể dùng `--teacher-path` khi chạy một dataset (không dùng được với `--dataset all`).
- Dùng checkpoint baseline `*_best.pth` đúng kiến trúc, không dùng checkpoint ablation khác kiến trúc.
- Teacher là ResNet-18 tùy chỉnh (stem CIFAR 3×3, `base_width` đọc từ checkpoint, mặc định 60, khoảng 10M tham số). Checkpoint được nạp với `strict=True`, sau đó đóng băng và chuyển sang eval.
- Nếu checkpoint có metadata `dataset`, `ratio`, `num_classes` mà không khớp thì báo lỗi; nếu thiếu metadata thì chỉ in cảnh báo, cần tự kiểm tra nguồn gốc checkpoint.
- Student khởi tạo ngẫu nhiên. DeiT không cần checkpoint ViT. Swin không cần teacher.

| Tham số | Mặc định | Ghi chú |
|---|---|---|
| `--epochs` | 60 | |
| `--warmup-epochs` | 5 | |
| `--batch-size` | 128 | Dùng 64 nếu thiếu VRAM và ghi lại khi báo cáo |
| `--lr` | 0,001 | |
| `--weight-decay` | 0,05 | |
| `--seed` | 42 | |
| `--num-workers` | 0 | Phù hợp Windows; dùng 2 trên Kaggle |
| `--no-amp` | tắt | Thêm để tắt mixed precision |
| `--alpha` | 0,5 | Chỉ DeiT |
| `--teacher-dir` / `--teacher-path` | `outputs/checkpoints/` | Chỉ DeiT |

Thiết bị tự chọn CUDA nếu có.

### 4.4. Luồng dữ liệu của DeiT/Swin

- `--data-source` (mặc định `data/`): thư mục đầu vào, chỉ đọc. Cần có đúng một thư mục ảnh (`splits/<folder>` hoặc `<folder>`) và đúng một thư mục split (`<dataset>/` hoặc `splits/<dataset>/`), với `<folder>` là `cifar-10-batches-py`, `cifar-100-python` hoặc `tiny-imagenet-200`.
- Trước khi train, `prepare_data` kiểm tra: đủ file ảnh, chỉ số split là số nguyên không trùng và nằm trong giới hạn, các split lồng nhau 10% ⊂ 50% ⊂ 100%, train và val không giao nhau.
- Khi loader đọc split, `data_utils.py` còn xác thực số mẫu mỗi class theo cấu hình dataset.
- Sau đó ảnh và split được **copy** sang `--data-dir` (mặc định `outputs/prepared_data/`). Chạy lại sẽ không copy lại nếu nguồn không đổi; nếu split khác bản đã copy hoặc nguồn ảnh đổi thì báo lỗi, cần chọn `--data-dir` mới.
- Bước này không tự tải dữ liệu: ảnh gốc phải có sẵn trong `--data-source`.

### 4.5. Kiểm tra trước khi chạy dài

```bash
python -m src.DeiT.train --dataset cifar100 --check-only
python -m src.Swin.train --dataset cifar100 --check-only
python -m src.DeiT.train --dataset cifar100 --smoke
python -m src.Swin.train --dataset cifar100 --smoke
```

- `--check-only`: kiểm tra cấu trúc input/split và teacher của DeiT; không copy dữ liệu, không train, không kiểm tra tính toàn vẹn của từng ảnh.
- `--smoke`: chạy hai epoch, tối đa hai batch train/validation mỗi epoch, không chấm test.
- ViT/ResNet có `--dummy`: chạy hai epoch nhưng không giới hạn hai batch như `--smoke`.

### 4.6. Chạy lại từ đầu bằng `scripts/` và tái tạo bảng kết quả

Để chạy huấn luyện lại từ đầu (60 epoch, xuất đầy đủ checkpoint trong `outputs/checkpoints/`, log từng epoch trong `outputs/logs/` và bảng tổng hợp trong `outputs/tables/`), chạy theo đúng thứ tự (ResNet trước DeiT vì DeiT cần checkpoint teacher ResNet):

```bash
# 1. ResNet-18: 9 mốc scaling + 6 ablation + analysis (tự tải CIFAR-10/100 và tạo splits/)
python scripts/train_resnet.py

# 2. SmallViT: 9 mốc scaling + 6 ablation
python scripts/train_vit.py

# 3. SmallDeiT: 3 dataset ở mốc 100% (dùng teacher ResNet từ bước 1)
python scripts/train_deit.py

# 4. Swin tùy chỉnh: 3 dataset ở mốc 100%
python scripts/train_swin.py
```

- Với Tiny-ImageNet, cần giải nén sẵn `tiny-imagenet-200/` vào `data/` trước khi chạy (hoặc tải từ Google Drive chung ở đầu README).
- Mỗi script đều hỗ trợ `--dry-run` (in danh sách lệnh không chạy) và `--smoke` (chạy thử nhanh 2 epoch trên CIFAR-100, lưu riêng hậu tố `_dummy`/`_smoke`, không ghi đè kết quả chính).
- Sau khi có log và bảng CSV trong `outputs/tables/` và `outputs/logs/` (đã có sẵn trong repo), mở 4 notebook `notebooks/resnet_results.ipynb`, `notebooks/vit_results.ipynb`, `notebooks/deit_results.ipynb`, `notebooks/swin_results.ipynb` và chạy **Run All** để tái tạo các bảng kết quả chính (Bảng 2–5) và đường cong hội tụ.


## 5. Kết quả và checkpoint

**ViT/ResNet** lưu checkpoint trong `outputs/checkpoints/` và log trong `outputs/logs/`.

- Checkpoint baseline ViT: `vit_<dataset>_<ratio>_best.pth` (kèm test loss, Top-1, Top-5 và cấu hình mô hình).
- Checkpoint ablation ViT: `vit_ablation_<dataset>_<ratio>_<tag>_best.pth`.
- Checkpoint baseline ResNet: `resnet_<dataset>_<ratio>_best.pth`; khi bật `--resume`, checkpoint gần nhất là `resnet_<dataset>_<ratio>_last.pth`.
- Log CSV của ViT gồm: `epoch, train_loss, val_loss, val_top1, val_top5, lr, time_sec`; log của ResNet có thêm `train_acc`.
- Ablation ResNet ghi `outputs/checkpoints/ablation_<tag>_<dataset>_<ratio>_best.pth`, log tương ứng dưới `outputs/logs/` và bảng `outputs/tables/resnet_ablation_<dataset>_<ratio>.csv`.

**DeiT/Swin** lưu theo layout checkpoint, log và bảng dùng trong workspace:

```text
outputs/checkpoints/<model>_<dataset>_<ratio>_best.pth
outputs/logs/<model>_<dataset>_<ratio>_best_log.csv
outputs/tables/<model>_<dataset>_scaling_summary.csv
```

- Checkpoint của run đầy đủ lưu cấu hình, epoch tốt nhất, validation metrics và test metrics; checkpoint smoke không có test metrics. Summary lưu cấu hình, metric và teacher path (DeiT); smoke không ghi summary.
- Log gồm `epoch, train_loss, train_acc, val_loss, val_top1, val_top5, lr, time_sec`; DeiT thêm `cls_loss, dist_loss`.
- Với seed mặc định 42, file dùng tên như trên; seed khác thêm `_seed<seed>` trước `_best`. Smoke dùng hậu tố `_smoke` và không ghi summary.
- `--archive` tạo `outputs/deit_results.zip` hoặc `outputs/swin_results.zip` (đổi sang thư mục `--output-dir` nếu có).
- DeiT/Swin không hỗ trợ resume và mặc định chặn ghi đè; `--overwrite` huấn luyện lại từ đầu và thay kết quả của run tương ứng. ResNet có `--resume` theo runner riêng.
- Có thể lấy Test Top-1 để viết báo cáo; log vẫn giữ các metric khác để kiểm tra.


## 6. Ablation và phân tích

```bash
python -m src.ViT.ablation --help
python -m src.ResNet.ablation --help
python -m src.ResNet.analysis --only all
```

### 6.1. Ablation ViT

`src/ViT/ablation.py` chứa ablation kiến trúc và positional embedding, chọn bằng `--preset`:

| Preset | Thay đổi so với baseline |
|---|---|
| `no_pos` | Bỏ positional embedding |
| `conv_stem` | Thay patch embedding bằng stem conv + BatchNorm + GELU |
| `ps2` / `ps8` | Patch size 2 / 8 |
| `shallow_wide` | Depth 8, embed_dim 320 |
| `deep_narrow` | Depth 16, embed_dim 224 |

```bash
python -m src.ViT.ablation --dataset cifar100 --ratio 100 --preset no_pos
python -m src.ViT.ablation --dataset cifar100 --ratio 100 --patch_size 2
```

Có thể ghi đè riêng lẻ bằng `--conv_stem`, `--no_pos_embed`, `--patch_size`, `--depth`, `--embed_dim`, `--num_heads`, và đặt tên run bằng `--tag`.

### 6.2. Ablation ResNet

`src/ResNet/ablation.py` so sánh 6 biến thể với baseline (stem `cifar`, `base_width=60`, layers 2-2-2-2). Chọn nhóm bằng `--exp {stem,depth_width,all}` (mặc định `all`, chạy cả 6 biến thể).

| Tên | Nhóm | Thay đổi |
|---|---|---|
| `stem_imagenet` | Convolutional Stem | Conv 7×7 s=2 + MaxPool 3×3 s=2 |
| `stem_patchify` | Convolutional Stem | Conv 4×4 s=4 kiểu ViT, không chồng lấn |
| `width_32_d18` | Model Width | ResNet-18, W=32 (khoảng 2,82M tham số) |
| `width_96_d18` | Model Width | ResNet-18, W=96 (khoảng 25,20M tham số) |
| `depth_10_w60` | Model Depth | ResNet-10 (layers 1-1-1-1), W=60 (khoảng 4,35M tham số) |
| `depth_34_w44` | Model Depth | ResNet-34 (layers 3-4-6-3), W=44 (khoảng 10,10M tham số, cùng cỡ baseline) |

```bash
python -m src.ResNet.ablation --exp stem --dataset cifar100 --ratio 100
python -m src.ResNet.ablation --exp depth_width --dataset cifar100 --ratio 100
```

- Mặc định `--dataset cifar100`, `--ratio 100`, `--lr 0.1`, `--weight_decay 5e-4`, 60 epoch; có `--resume` và `--dummy`. Ablation luôn dùng augmentation `basic`.
- Cần train baseline trước (`resnet_<dataset>_<ratio>_best.pth`) thì bảng kết quả mới có dòng Baseline.
- Đầu ra: `outputs/checkpoints/ablation_<tên>_<dataset>_<ratio>_best.pth`, log tương ứng trong `outputs/logs/`, và bảng `outputs/tables/resnet_ablation_<dataset>_<ratio>.csv` (không ghi khi `--dummy`).
- Checkpoint ablation không lưu `base_width`, `layers`, `stem_type`; muốn nạp lại phải tự dựng mô hình theo bảng trên. Không dùng làm teacher cho DeiT.

### 6.3. Phân tích (`analysis_utils.py`)

- **Attention Rollout** và **Mean Attention Distance** cho ViT.
- **Grad-CAM** (layer3, layer4) cho ResNet.
- **Translation invariance:** dịch ảnh 0/1/2/4/6 px, đo accuracy và consistency.
- **Locality sensitivity:** xáo patch theo lưới 1/2/4/8.



### 6.4. `ResNet.analysis`

```bash
python -m src.ResNet.analysis --only all   
```

| `--only` | Nội dung | Đầu ra chính |
|---|---|---|
| `curves` | Đường Val Top-1 theo epoch, 3 dataset × 3 mốc dữ liệu | `outputs/figures/resnet_learning_curves.png` |
| `ablation` | Biểu đồ cột Test Top-1 của ablation CIFAR-100 100% | `outputs/figures/resnet_ablation_chart.png` |
| `error` | CIFAR-100 100%: accuracy từng lớp, 15 cặp lớp nhầm nhiều nhất, ví dụ đúng/sai độ tự tin cao kèm Grad-CAM layer3 | `outputs/tables/resnet_cifar100_per_class_acc.csv`, `resnet_cifar100_top_confusions.csv`, `outputs/figures/resnet_cifar100_good_vs_bad.png` |
| `gradcam` | Grad-CAM layer3 và layer4 cho 5 ảnh test đầu tiên của mỗi dataset (100%) | `outputs/figures/resnet_<dataset>_100_gradcam.png` |
| `inductive` | Translation invariance (dịch 0/1/2/4/6 px) và locality sensitivity (xáo patch lưới 1/2/4/8) cho 3 dataset | `outputs/tables/resnet_inductive_bias_translation.csv`, `resnet_inductive_bias_locality.csv`, `outputs/figures/resnet_inductive_bias.png` |

- Cần có dữ liệu trong `data/` và checkpoint `outputs/checkpoints/resnet_<dataset>_100_best.pth` của cả ba dataset (riêng `error` chỉ cần CIFAR-100). Đường dẫn `data/` đang được cố định trong code.
- `ablation` và `curves` chỉ dùng các bảng và log đã có; nếu thiếu `resnet_ablation_cifar100_100.csv` thì `ablation` bỏ qua, nếu thiếu log nào thì `curves` bỏ qua đường đó.

