# Kiến Trúc & Pipeline Distill OmniVoice → Streaming CPU Student (VI + EN, 50M–70M)

Tài liệu này mô tả bản thiết kế chi tiết để chưng cất (distill) mô hình **OmniVoice (0.6B NAR Masked Diffusion)** sang một mô hình **Causal Streaming TTS gọn nhẹ (50M–70M tham số)** chạy mượt trên **CPU** cho đúng **2 ngôn ngữ: Tiếng Việt (VI) + Tiếng Anh (EN)**, giữ lại tối đa khả năng **Zero-shot Voice Cloning (VC)**, **đa dạng giọng (Voice Diversity)** và **Code-switching Việt–Anh**.

---

## 1. Tại sao cắt từ 600+ ngôn ngữ xuống VI + EN lại tạo đột phá cho CPU?

1. **Cắt bỏ >100M tham số Embedding "chết":**
   - OmniVoice gốc khởi tạo từ backbone Qwen3-0.6B với bảng từ vựng ~151k token cho 600+ ngôn ngữ; riêng tầng token embedding + LM head chiếm dung lượng RAM và chi phí truy xuất lớn.
   - Khi thu hẹp về **VI + EN**, thay bằng bộ **6k VI+EN BPE** (hoặc **VI+EN IPA/Phoneme ~200 token + BPE phụ cho từ mượn/brandname**), kích thước bảng embedding giảm từ >100M xuống còn **~3.4M** (với `d_model=576`).
2. **Dồn 100% dung lượng 50M–70M vào chất giọng & thanh điệu:**
   - Student không phải chia sức chứa cho 600 hệ âm vị khác nhau, mà tập trung toàn bộ trọng số vào: 6 thanh điệu tiếng Việt, trọng âm tiếng Anh, **Code-switching VI–EN** (tránh *accent bleed*), và **Zero-shot timbre matching**.
3. **Chuyển từ NAR Masked Diffusion sang Causal Streaming:**
   - OmniVoice gốc dùng NAR Bidirectional Diffusion (16–32 steps, không có KV-cache) → **TTFA (Time-to-First-Audio)** trên CPU rất cao, không đáp ứng voice agent thời gian thực.
   - Student dùng kiến trúc **Causal Autoregressive (AR)** ở framerate cực thấp (**12.5 Hz**), hỗ trợ **KV-cache**, cho phép streaming ngay sau 2–3 frame đầu (~160–240 ms audio).

---

## 2. Hai cấu hình Student đề xuất (50M–70M)

### Lựa chọn chính (Primary): `Omni-CALM-VIEN-65M` *(Khuyên dùng cho tốc độ CPU & độ tự nhiên)*
Lấy cảm hứng từ **CALM / Pocket TTS**, hoạt động trên không gian **Continuous Audio Latents (12.5 Hz)** của codec **Mimi** (1 frame = 80 ms audio 24 kHz):

| Thành phần | Cấu hình chi tiết | Ước lượng tham số |
| :--- | :--- | :---: |
| **Text Tokenizer** | 6,000 BPE (train cân bằng trên corpus VI + EN + Brandnames/Code-switching) | — |
| **Text + Style Embedding** | `vocab=6000`, `d_model=576` (shared/projected) + Style/Attribute token | ~3.5M |
| **Causal Backbone (`FlowLM`)** | 12 layers, `d_model=576`, `n_heads=9` (`head_dim=64`), GQA `n_kv_heads=3`, SwiGLU `d_ff=1536`, RoPE, RMSNorm | ~46.2M |
| **Latent Adapter + Flow/Consistency Head** | 4-layer MLP/ResBlock (`d_model=576`, conditioning vector $z$ + noise $t \in \{1, 2\}$ steps) | ~15.3M |
| **Tổng LM Streaming** | *(Chưa tính Mimi Decoder chạy FP32 riêng)* | **~65.0M** |

- **Ưu điểm:** 1 giây tiếng nói chỉ cần **12.5 bước AR** (thay vì 50–75 bước ở codec 50–75 Hz) → CPU 4-core dễ đạt **RTF 0.15–0.30** và **Warm TTFA < 180 ms**. Không bị lỗi lượng tử hóa RVQ.
- **Lưu ý kỹ thuật:** Cần giữ Flow Head + Mimi Decoder ở **FP32** (chỉ lượng tử hóa **INT8** cho 12-layer Causal Backbone) để tránh rè/mờ âm ở bước consistency 1–2 steps.

---

### Lựa chọn thay thế (Alternative): `Omni-MTP-VIEN-55M` *(Khuyên dùng nếu ưu tiên dễ train + GRPO chống sai chữ)*
Lấy cảm hứng từ **M5-TTS**, dùng **Discrete Causal RVQ Codec** ở framerate thấp (**12.5–16 Hz**, 8–16 codebooks):

| Thành phần | Cấu hình chi tiết | Ước lượng tham số |
| :--- | :--- | :---: |
| **Text Tokenizer & Embedding** | 6,000 VI+EN BPE, `d_model=512` | ~3.1M |
| **Temporal Causal LM** | 10 layers, `d_model=512`, GQA (`8q / 2kv`), SwiGLU `d_ff=1408`, RoPE (dự đoán codebook 0) | ~39.5M |
| **Local MTP Head** | 3-layer Transformer/MLP (`d_model=384`) dự đoán song song các codebook 1..15 trong 1 frame | ~12.4M |
| **Tổng LM Streaming** | | **~55.0M** |

- **Ưu điểm:** Train thuần **Cross-Entropy** cực kỳ ổn định, dễ hội tụ hơn Flow/Consistency Head, và cực dễ chạy **GRPO post-training** (tối ưu đồng thời `SIM`, `CER` guardrail và `Prosody`).

---

## 3. Pipeline Distillation 4 giai đoạn

Vì chuyển từ **NAR Masked Diffusion (higgs-audio / multi-codebook)** sang **Causal Streaming (Mimi / Low-Hz RVQ)** là bài toán **Cross-Architecture Distillation**, ta thực hiện theo 4 giai đoạn:

### Giai đoạn 1: OmniVoice Synthetic Voice Factory (Data-Level Distillation)
Dùng OmniVoice 0.6B (chạy GPU batching) làm Teacher sinh tập dữ liệu tổng hợp sạch, phủ toàn bộ không gian giọng mà dataset thật thường thiếu:
1. **Voice Design Sweep (Đa dạng giọng):** Sinh hàng nghìn speaker ảo bằng thuộc tính mô tả:
   - Giới tính (nam/nữ), độ tuổi (trẻ em, thanh niên, trung niên, người lớn tuổi).
   - Vùng miền VI (Bắc, Trung, Nam) & chất giọng (trầm ấm, trong trẻo, khàn, nhanh nhẹn, thì thầm, hào hứng bán hàng).
   - Cảm xúc (vui, xin lỗi, nhấn mạnh khuyến mãi, hỏi đáp tự nhiên).
2. **Zero-shot VC & Code-Switching Augmentation:**
   - Dùng OmniVoice clone các giọng thật (VI & EN) sang kịch bản khó: **tên thương hiệu (ShopeeFood, Techcombank, iPhone 16 Pro Max), giá tiền, số điện thoại, mã đơn hàng, câu chêm từ tiếng Anh**.
3. **Bộ lọc chất lượng tự động (Bắt buộc):**
   - **ASR Guardrail:** Whisper large-v3 / PhoWhisper → loại mẫu có `CER > 3%` hoặc lặp từ.
   - **Audio Quality:** `DNSMOS OVRL >= 3.0`.
   - **Speaker Consistency:** `SIM (WavLM-SV) >= 0.70` với cặp VC.
   - **Tỷ lệ trộn cuối cùng:** **60% dữ liệu thu âm thật (VI + EN sạch) + 40% dữ liệu tổng hợp chất lượng cao từ OmniVoice**.

### Giai đoạn 2: Sequence-Level Training & Streaming Layout
1. **Format chuỗi In-Context Zero-shot VC:**
   ```text
   [BOS] [Ref_Audio_Latents (3–5s)] [Style_Tag (optional)] [Text_Tokens] [SEP] [Target_Audio_Latents] [EOS]
   ```
   - Đưa thẳng 3–5s audio tham chiếu vào prefix thay vì chỉ nén thành 1 vector cố định → giữ nguyên timbre, nhịp thở và ngữ điệu đặc trưng của giọng mẫu.
2. **Hỗ trợ 2 chế độ Streaming:**
   - *Sentence-level Streaming (Text-Complete → Audio-Stream):* Prefill toàn bộ câu text (~10–20 ms trên CPU) → sinh 2 frames audio đầu là phát ngay.
   - *Full-duplex Interleaved Streaming (Text-Stream → Audio-Stream):* Dùng layout đan xen `N text tokens : M audio frames` (ví dụ lookahead 4 text tokens trước khi bắt đầu phát audio) để nối trực tiếp sau token stream từ LLM.
3. **Voice State Caching:** Lưu lại KV-cache sau khi prefill `[Ref_Audio_Latents (3–5s)]`. Trong cùng một phiên hội thoại hoặc với giọng hệ thống định sẵn, **Warm TTFA** bỏ qua hoàn toàn chi phí encode reference audio.

### Giai đoạn 3: Post-Training chống Mode Collapse & Hallucination (GRPO)
Model nhỏ 50M–70M rất dễ bị 2 bệnh: **(1) giọng đọc phẳng/một màu** và **(2) nuốt chữ / lặp từ / không dừng EOS**. Chạy 1 vòng **GRPO** nhẹ trên tập prompt đa giọng với tổ hợp reward cân bằng:
- **R_SIM (trọng số cao):** Cosine similarity trên **WavLM-SV / ECAPA-TDNN** với đoạn audio mẫu → ép giữ bản sắc từng giọng.
- **R_CER_Guardrail (dạng ngưỡng phạt, KHÔNG tối ưu tuyến tính tuyệt đối):** Chỉ phạt nặng khi `CER > ngưỡng` (ví dụ > 2%) hoặc sai **Entity/Brandname** — tránh tối ưu mù quáng CER khiến prosody bị bẹp thành robot.
- **R_Prosody & Emph:** Thưởng theo phương sai cao độ ($F_0$ variance hợp lý), độ tương khớp nhấn trọng âm từ khóa, và phạt nặng **EOS failure / lặp n-gram** (Hallucination penalty).

### Giai đoạn 4: CPU Streaming Runtime (Tối ưu cho Production)
1. **Quantization có chọn lọc:**
   - Backbone Causal Transformer (`40M–46M`): **Dynamic / Static INT8 (W8A8)** qua **ONNX Runtime** (tận dụng AVX-512 VNNI / AVX-VNNI) hoặc **GGUF Q4_K_M / Q8_0** qua `llama.cpp`.
   - Flow/Consistency Head + Codec Decoder (Mimi/RVQ): Giữ **FP32** để bảo toàn chi tiết âm sắc và thanh điệu hỏi/ngã tiếng Việt.
2. **Kiến trúc 2 luồng Producer–Consumer:**
   - **Thread 1 (Producer):** Chạy Causal LM với static KV-cache (khóa `OMP_NUM_THREADS=2..4`), đẩy từng 1–2 latent frames (80–160 ms) vào ring buffer.
   - **Thread 2 (Consumer):** Chạy Causal Codec Decoder streaming giải mã ngay lập tức ra PCM 16-bit và đẩy xuống Audio/WebRTC/SIP stream, không chờ xong cả câu.

---

## 4. Khung đối chứng đề xuất (VI + EN trên CPU)

| Nhóm | Model | Params | Vai trò đối chứng |
| :--- | :--- | :---: | :--- |
| **Teacher (Upper Bound)** | **OmniVoice** | ~600M | Trần chất lượng & đa dạng giọng (NAR Diffusion, nặng CPU) |
| **Student (Đề xuất)** | **Omni-CALM-VIEN / Omni-MTP-VIEN** | **55M–65M** | Model distill VI+EN chuyên biệt, streaming + zero-shot VC |
| **Đối thủ VI+EN trực tiếp** | **VieNeu-TTS (`v3nano` / `v3turbo`)** | 48M / Medium | Baseline ONNX VI+EN phổ biến, TTFA ~115 ms |
| **Đối thủ VI+EN siêu nhẹ** | **V-TTS (Valtec-TTS)** | ~74.8M | Baseline CPU RTF ~0.24 + prosody transfer |
| **Đối thủ Multilingual ONNX** | **Supertonic 3** | ~99M | Baseline ONNX hỗ trợ VI (`lang="vi"`) + EN |
| **Đối thủ cùng nhà k2-fsa** | **ZipVoice-Distill (VN)** | ~123M | Baseline NAR Flow-Matching `NFE=8` |
| **Đối thủ Voice Agent** | **ZeroTTS** | ~202M | Baseline TTFA ~70 ms cho Vietnamese Voice Agent |
| **Baseline EN-only** *(tùy chọn)* | **Pocket TTS (100M) / M5-TTS (50M) / MOSS-TTS-Nano (100M)** | 50M–100M | Đối chứng thuần nhánh tiếng Anh & tốc độ kiến trúc CALM/MTP |
