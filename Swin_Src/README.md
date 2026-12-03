# SWIN — chạy Python thay notebook

Code trích từ `notebooks/swin-scaling.ipynb`, gồm model, DataLoader, trainer và CLI. Thư mục này độc lập: có thể copy riêng sang máy khác, không cần `src/` hoặc Jupyter. Chạy từ thư mục cha của `Swin_Src`:

```bash
python -m pip install -r Swin_Src/requirements.txt
python Swin_Src/train.py --help
python Swin_Src/train.py --dataset cifar100 --check-only
python Swin_Src/train.py --dataset cifar100 --smoke
python Swin_Src/train.py --dataset cifar100
```

Mặc định **ratio=100, epochs=200, warmup=15, batch=128, lr=0.001, weight decay=0.05, seed=42**. Đổi `--dataset` thành `cifar10` hoặc `tinyimagenet`. Chạy tuần tự cả ba:

```bash
python Swin_Src/train.py --dataset all --ratio 100
```

`--check-only` kiểm tra input, không copy ảnh và không train. `--smoke` chạy 2 epoch × tối đa 2 batch, không đánh giá test. Dùng `--batch-size 64` nếu thiếu VRAM; ghi lại thay đổi trong báo cáo. `--num-workers 0` an toàn trên Windows; có thể dùng 2 trên Kaggle. Code hỗ trợ CPU để kiểm tra nhưng train đầy đủ nên dùng GPU. Trên Kaggle nên giữ torch/torchvision CUDA có sẵn, không cài lại tùy tiện.

## Input

`--data-source` mặc định là `data/` cạnh thư mục code; chấp nhận cấu trúc upload hiện tại:

```text
data/
  cifar10/*.npy
  cifar100/*.npy
  tinyimagenet/*.npy
  splits/cifar-10-batches-py/
  splits/cifar-100-python/
  splits/tiny-imagenet-200/train/
  splits/tiny-imagenet-200/val/
```

Mỗi dataset cần đủ `train_idx_10.npy`, `train_idx_50.npy`, `train_idx_100.npy`, `val_idx.npy`. Ảnh phải được giải nén; file chỉ số không thay thế ảnh. Cũng chấp nhận cấu trúc chuẩn: ảnh trực tiếp dưới data/ và chỉ số dưới data/splits/<dataset>/.

Input được copy vào `--data-dir` (mặc định `outputs/prepared_data/`), để Tiny validation có thể được sắp xếp mà không sửa Input Kaggle. Không trộn nguồn khác vào cùng nơi staging. Chỉ số đã tồn tại phải khớp byte-for-byte. Không tạo lại split theo seed mới.

## Kaggle

Upload thư mục `Swin_Src` dưới dạng dataset code, Add Input DATA_DL và chạy trong cell Kaggle (thay đường dẫn code bằng Copy path):

```bash
!python /kaggle/input/<code-dataset>/Swin_Src/train.py --dataset tinyimagenet --ratio 100 --data-source /kaggle/input/datasets/sonloshuke/data-dl/data --data-dir /kaggle/working/prepared_data --output-dir /kaggle/working/outputs/extensions --num-workers 2
```

## Kết quả

Lưu `config.json`, `log.csv`, `best.pth`, `result.json` tại `<output-dir>/swin/<dataset>/ratio100_seed42/`. Smoke có hậu tố `_smoke`. Sau train ghi `swin_scaling_summary.csv`, bỏ qua smoke. Thêm `--archive` để đóng gói riêng kết quả mô hình thành ZIP.

Checkpoint chọn bằng Val Top-1; test chỉ đánh giá khi train đầy đủ kết thúc. Giữ schema metric như notebook để tương thích kết quả cũ. Không hỗ trợ resume; mặc định chặn ghi đè. `--overwrite` là train lại từ đầu và thay kết quả run đó.

Giữ nguyên cấu hình/kiến trúc từ snapshot notebook; chuyển sang script không bảo đảm số đo giống tuyệt đối khi GPU, phiên bản thư viện hoặc ngẫu nhiên thực thi thay đổi. Không tự train khi import module.
