# Hướng Dẫn Chạy Distill `Omni-MTP-VIEN-55M` Trên Colab / Kaggle T4 (16GB VRAM)

Tài liệu này tối ưu riêng cho hạn mức của **Google Colab T4** (15–16GB VRAM, ngắt kết nối theo phiên) và **Kaggle T4 ×2 / P100** (30 giờ/tuần, tối đa ~9–12 giờ/phiên, ổ đĩa giới hạn).

---

## 1. Chiến lược vượt giới hạn T4 (VRAM 16GB & Disk & Timeout)

1. **Không vừa load OmniVoice/Mimi vừa train Student trong cùng 1 phiên:**
   - **Tách riêng 2 pha:** Pha 1 sinh/tải audio và **nén trước thành Mimi 12.5 Hz RVQ tokens (`int16 .npz`)**; Pha 2 chỉ train Student trên các file `.npz` siêu nhẹ (**100 giờ audio ≈ 72 MB** thay vì 15–20 GB WAV!).
   - Trên Kaggle, sau khi chạy xong Pha 1, đẩy thư mục `data/tokens/` thành **Kaggle Dataset** riêng để mọi phiên train sau gắn vào là chạy ngay, không mất công tải lại audio.
2. **Ngân sách VRAM trên T4 16GB:**
   - Model `Omni-MTP-VIEN-55M` (~57.2M params) ở **FP16 AMP** + AdamW + Gradient Checkpointing (`batch_size=4`, `grad_accum=16` → effective batch = 64) chỉ tốn khoảng **3.5 – 5.5 GB VRAM**, rất an toàn, không bị OOM.
   - Lưu ý: **T4 dùng kiến trúc Turing (`sm_75`), không hỗ trợ `bf16`**, luôn giữ `--precision fp16`.
3. **Chống mất tiến trình khi ngắt phiên:**
   - Lưu checkpoint định kỳ (`--save-every 500`, giữ 3 bản gần nhất) lên **Google Drive** (Colab) hoặc `/kaggle/working/` (Kaggle).
   - Dùng `--resume auto` và `--max-minutes 480` (ví dụ 8 tiếng trên Kaggle) để script tự lưu `checkpoint_latest.pt` và thoát êm trước khi bị hệ thống kill.

---

## 2. Quy trình chạy từng bước trên Colab / Kaggle

### Bước 0: Cài đặt môi trường
```bash
git clone <repo-cua-ban> TTS && cd TTS
pip install -q -r requirements-distill.txt
```

### Bước 1: Chuẩn bị dữ liệu thật (VI + EN, Streaming tiết kiệm ổ đĩa)
Giới hạn trước số giờ để không tràn disk Kaggle (~20–40 giờ VI + 20–40 giờ EN cho bản PoC):
```bash
python -m distill.data.prepare_open_data \
  --out-dir data \
  --max-hours-vi 30 \
  --max-hours-en 30
```

### Bước 2: Chạy OmniVoice Synthetic Voice Factory (trên T4 GPU)
Sinh dữ liệu đa giọng (Voice Design: Bắc/Trung/Nam, tuổi, giới tính, thì thầm, bán hàng) + **Code-switching VI–EN** có lọc `Whisper CER <= 3%` và `DNSMOS >= 3.0` (chạy resumable nếu bị ngắt giữa chừng):
```bash
python -m distill.data.omnivoice_factory \
  --out-dir data \
  --num-samples 10000 \
  --cer-threshold 0.03 \
  --min-dnsmos 3.0
```

### Bước 3: Train Tokenizer 6,000 BPE VI + EN
```bash
python -m distill.data.tokenizer_vi_en \
  --inputs data/manifests/real_vi_en.jsonl data/manifests/synthetic_vi_en.jsonl \
  --vocab-size 6000 \
  --out data/tokenizer/vi_en_bpe.json
```

### Bước 4: Nén audio sang Mimi 12.5 Hz RVQ Tokens (`int16 .npz`)
```bash
python -m distill.data.extract_tokens \
  --manifest data/manifests/real_vi_en.jsonl \
  --out-dir data/tokens_real \
  --device cuda --batch-size 16

python -m distill.data.extract_tokens \
  --manifest data/manifests/synthetic_vi_en.jsonl \
  --out-dir data/tokens_syn \
  --device cuda --batch-size 16
```
*(Sau bước này có thể xóa thư mục `data/audio_real` và `data/audio_synthetic` để giải phóng ổ đĩa trước khi train!)*

### Bước 5: Train Stage 2 SFT Distillation (60% Real / 40% Synthetic, Auto-Resume)
Trên Colab nhớ trỏ `--output-dir /content/drive/MyDrive/tts_runs/omni_mtp_sft`:
```bash
python -m distill.train_sft \
  --preset omni_mtp_55m \
  --device cuda \
  --precision fp16 \
  --real-manifest data/tokens_real/train_shards.jsonl \
  --synthetic-manifest data/tokens_syn/train_shards.jsonl \
  --real-ratio 0.6 \
  --tokenizer data/tokenizer/vi_en_bpe.json \
  --output-dir runs/omni_mtp_sft \
  --batch-size 4 \
  --grad-accum 16 \
  --max-steps 20000 \
  --save-every 500 \
  --max-minutes 480 \
  --resume auto
```

### Bước 6: Post-Training GRPO (Chống Mode Collapse & Hallucination)
Chạy nhẹ 200–500 steps sau khi SFT hội tụ:
```bash
python -m distill.train_grpo \
  --preset omni_mtp_55m \
  --device cuda \
  --checkpoint runs/omni_mtp_sft/checkpoint_latest.pt \
  --data-manifest data/tokens_syn/train_shards.jsonl \
  --tokenizer data/tokenizer/vi_en_bpe.json \
  --output-dir runs/omni_mtp_grpo \
  --group-size 4 \
  --max-steps 300
```
