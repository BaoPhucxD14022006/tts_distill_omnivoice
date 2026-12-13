# VI + EN CPU Streaming TTS Distillation & Benchmark Suite

Khung thiết kế kiến trúc và bộ benchmark tự động phục vụ bài toán **Distill OmniVoice (0.6B) → Causal Streaming Student (50M–70M)** chạy trên **CPU** cho **2 ngôn ngữ Tiếng Việt + Tiếng Anh (hỗ trợ Code-switching VI–EN, Zero-shot Voice Cloning & Voice Diversity)**.

## Cấu trúc thư mục

- [`docs/ARCHITECTURE_DISTILL.md`](docs/ARCHITECTURE_DISTILL.md): Thiết kế chi tiết 2 phương án Student (`Omni-CALM-VIEN-65M` và `Omni-MTP-VIEN-55M`), pipeline chưng cất 4 giai đoạn (OmniVoice Synthetic Voice Factory → Sequence-level Streaming → GRPO chống Mode Collapse → INT8/FP32 CPU Runtime) và danh sách model đối chứng VI+EN.
- [`benchmark/dataset/sample_eval_set.jsonl`](benchmark/dataset/sample_eval_set.jsonl): Bộ test mẫu 22 câu gồm 4 nhóm: `vi_clean`, `en_clean`, `vi_en_codeswitch_sales` (kèm `entities` brandname/giá tiền/mã đơn), và `unseen_speaker_vc`.
- [`benchmark/adapters/`](benchmark/adapters/registry.py): Adapter chuẩn (`BaseTTSAdapter`), `MockStreamingTTSAdapter` chạy không cần weights, và skeleton tích hợp sẵn cho `omnivoice`, `omni_student_distill`, `vieneu_v3nano`, `vtts`, `supertonic3`, `zipvoice_vn`, `zerotts`, `moss_tts_nano`, `pocket_tts`, `m5_tts`.
- [`benchmark/metrics/`](benchmark/metrics/intelligibility.py): Đo **CER, WER, Entity-CER, Hallucination Rate, SIM, Voice Diversity, Prosody, Emph, DNSMOS**, hiệu năng streaming CPU (**TTFA Cold/Warm P50/P95/P99, RTF, Underrun%, Peak RAM**) và hỗ trợ giả lập **Telephony 8kHz G.711**.
- [`benchmark/run_benchmark.py`](benchmark/run_benchmark.py): CLI chạy benchmark và xuất bảng `report.md` + `report.json`.

## Chạy thử nhanh (Dry-run không cần tải weights)

```bash
python -m benchmark.run_benchmark \
  --models mock_omni_student_65m mock_vieneu_v3nano_48m mock_omnivoice_600m \
  --threads 4 \
  --dry-run
```

Tùy chọn hữu ích:
- `--subset vi_en_codeswitch_sales unseen_speaker_vc`: Chỉ chạy riêng tập bán hàng code-switching hoặc zero-shot VC.
- `--telephony-8k`: Kiểm tra độ bền thanh điệu/âm sắc khi hạ xuống kênh tổng đài 8kHz.
- `--output-dir results/exp_01`: Lưu kết quả ra thư mục riêng.
