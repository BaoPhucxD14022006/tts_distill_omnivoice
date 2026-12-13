from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Sequence


_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize Vietnamese/English text for fair CER/WER comparison."""
    text = unicodedata.normalize("NFC", text).lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def _levenshtein_distance(seq_a: Sequence[str] | str, seq_b: Sequence[str] | str) -> int:
    """Standard O(min(N, M)) space Levenshtein edit distance."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    if n < m:
        seq_a, seq_b = seq_b, seq_a
        n, m = m, n

    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        a_item = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if a_item == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            )
        prev = curr
    return prev[m]


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (0.0 .. 1.0+) after text normalization."""
    ref_norm = normalize_text(reference).replace(" ", "")
    hyp_norm = normalize_text(hypothesis).replace(" ", "")
    if not ref_norm:
        return 0.0 if not hyp_norm else 1.0
    return _levenshtein_distance(ref_norm, hyp_norm) / float(len(ref_norm))


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (0.0 .. 1.0+) after text normalization."""
    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein_distance(ref_words, hyp_words) / float(len(ref_words))


def _best_substring_edit_distance(target: str, haystack: str) -> int:
    """Find minimum edit distance of `target` against any contiguous substring of `haystack`."""
    if not target:
        return 0
    if not haystack:
        return len(target)
    if target in haystack:
        return 0

    t_len = len(target)
    h_len = len(haystack)
    min_dist = t_len
    min_w = max(1, t_len - 2)
    max_w = min(h_len, t_len + 3)

    for w in range(min_w, max_w + 1):
        for start in range(0, h_len - w + 1):
            sub = haystack[start : start + w]
            d = _levenshtein_distance(target, sub)
            if d < min_dist:
                min_dist = d
                if min_dist == 0:
                    return 0
    return min_dist


def compute_entity_cer(entities: list[str], hypothesis: str) -> float | None:
    """Compute CER specifically on brand names, codes, prices, and code-switched entities."""
    if not entities:
        return None

    hyp_compact = normalize_text(hypothesis).replace(" ", "")
    total_chars = 0
    total_edits = 0

    for ent in entities:
        ent_compact = normalize_text(ent).replace(" ", "")
        if not ent_compact:
            continue
        total_chars += len(ent_compact)
        total_edits += _best_substring_edit_distance(ent_compact, hyp_compact)

    if total_chars == 0:
        return None
    return total_edits / float(total_chars)


def _has_repeated_ngram(words: list[str], n: int = 3, min_repeats: int = 3) -> bool:
    if len(words) < n * min_repeats:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - n + 1):
        gram = tuple(words[i : i + n])
        counts[gram] = counts.get(gram, 0) + 1
        if counts[gram] >= min_repeats:
            return True
    return False


def detect_hallucination(
    ref_text: str,
    hyp_text: str,
    audio_duration_s: float,
) -> tuple[bool, list[str]]:
    """Flag catastrophic TTS failures: repeated n-gram loops, severe drops, or bad duration."""
    reasons: list[str] = []
    ref_words = normalize_text(ref_text).split()
    hyp_words = normalize_text(hyp_text).split()

    if _has_repeated_ngram(hyp_words, n=3, min_repeats=3) or _has_repeated_ngram(
        hyp_words, n=2, min_repeats=4
    ):
        reasons.append("ngram_loop")

    cer = compute_cer(ref_text, hyp_text)
    if cer > 0.50:
        reasons.append(f"high_cer({cer:.2f})")

    if len(ref_words) >= 4 and len(hyp_words) < max(1, int(0.45 * len(ref_words))):
        reasons.append("severe_word_drop")

    if len(ref_words) >= 3 and audio_duration_s > 0.0:
        sec_per_word = audio_duration_s / float(len(ref_words))
        if sec_per_word < 0.08:
            reasons.append("premature_eos")
        elif sec_per_word > 1.80:
            reasons.append("runaway_duration")

    return (len(reasons) > 0), reasons


def _simulate_asr_output(model_name: str, ref_text: str, entities: list[str], lang: str) -> str:
    """Deterministic ASR simulation for dry-run verification reflecting realistic model trade-offs."""
    seed = int(hashlib.md5(f"{model_name}:{ref_text}".encode("utf-8")).hexdigest()[:8], 16)
    words = ref_text.split()
    if not words:
        return ""

    # Larger teacher & distilled student have very low error rates in dry-run simulation
    if "omnivoice" in model_name:
        error_mod = 40  # ~2.5% chance of single-char perturbation
    elif "student" in model_name:
        error_mod = 25  # ~4% chance
    else:
        error_mod = 12  # ~8% chance for smaller baseline

    hyp_words = list(words)
    if (seed % error_mod) == 0:
        # Perturb one non-trivial word slightly to yield realistic non-zero CER/Entity-CER
        idx = seed % len(hyp_words)
        w = hyp_words[idx]
        if len(w) > 3:
            hyp_words[idx] = w[:-1] + ("x" if w[-1].isalpha() else "")
    elif lang == "vi-en" and entities and (seed % (error_mod * 2)) == 1:
        # Occasional minor entity typo on code-switching baselines
        ent = entities[seed % len(entities)]
        for i, w in enumerate(hyp_words):
            if ent.split()[0].lower() in w.lower() and len(w) > 3:
                hyp_words[i] = w[:-1]
                break

    return " ".join(hyp_words)


def run_asr_transcription(
    pcm: list[float],
    sample_rate: int,
    ref_text: str,
    model_name: str,
    entities: list[str] | None = None,
    lang: str = "vi",
    dry_run: bool = False,
) -> str:
    """Transcribe synthesized audio via faster-whisper, or deterministic mock in dry-run."""
    if dry_run:
        return _simulate_asr_output(model_name, ref_text, entities or [], lang)

    try:
        import numpy as np  # type: ignore
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Real ASR evaluation requires 'faster-whisper' and 'numpy'. "
            "Install them or pass --dry-run."
        ) from exc

    audio_np = np.asarray(pcm, dtype=np.float32)
    # Resample to 16 kHz if needed using linear interpolation (lightweight fallback)
    if sample_rate != 16000 and len(audio_np) > 1:
        target_len = int(len(audio_np) * 16000 / float(sample_rate))
        x_old = np.linspace(0.0, 1.0, len(audio_np))
        x_new = np.linspace(0.0, 1.0, target_len)
        audio_np = np.interp(x_new, x_old, audio_np).astype(np.float32)

    whisper_lang = "vi" if lang == "vi" else ("en" if lang == "en" else None)
    asr = WhisperModel("small", device="cpu", compute_type="int8")
    segments, _ = asr.transcribe(audio_np, language=whisper_lang, beam_size=1)
    return " ".join(seg.text.strip() for seg in segments).strip()
