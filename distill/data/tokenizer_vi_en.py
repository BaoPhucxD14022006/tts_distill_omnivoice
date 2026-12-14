from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from distill.data.phonemizer_vi_en import VI_PHONEME_SPECIAL_TOKENS, phonemize_vi_en_text

SPECIAL_TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<sep>",
    "<vi>",
    "<en>",
    "<vi-en>",
    "<style_neutral>",
    "<style_sales>",
    "<style_whisper>",
    "<style_cheerful>",
    *VI_PHONEME_SPECIAL_TOKENS,
]


def _iter_texts_from_paths(paths: list[Path], phonemize: bool = True) -> Iterable[str]:
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Input file not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            if p.suffix.lower() == ".jsonl":
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    text = row.get("text", "").strip()
                    if text:
                        lang = str(row.get("lang", "vi"))
                        yield phonemize_vi_en_text(text, lang=lang) if phonemize else text
            else:
                for line in f:
                    line = line.strip()
                    if line:
                        yield phonemize_vi_en_text(line, lang="vi-en") if phonemize else line


def _collect_vi_rhyme_tokens(paths: list[Path]) -> list[str]:
    import re

    rhyme_re = re.compile(r"<vr:[^>]+>")
    rhymes: set[str] = set()
    for text in _iter_texts_from_paths(paths, phonemize=True):
        rhymes.update(rhyme_re.findall(text))
    return sorted(rhymes)


def train_vi_en_tokenizer(
    input_paths: list[Path],
    out_path: Path,
    vocab_size: int = 2500,
    min_frequency: int = 1,
    phonemize: bool = True,
) -> Tokenizer:
    """
    Train a compact VI+EN tokenizer:
    - Vietnamese syllables use atomic `<vo:onset>`, `<vr:rhyme>`, `<T1..T6>` phonemic tokens (zero UTF-8 tone splitting!).
    - English & code-switching loanwords use clean ByteLevel BPE subwords.
    """
    tok = Tokenizer(models.BPE(unk_token="<pad>"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    extra_specials = _collect_vi_rhyme_tokens(input_paths) if phonemize else []
    all_specials = list(dict.fromkeys([*SPECIAL_TOKENS, *extra_specials]))
    eff_vocab_size = max(int(vocab_size), len(all_specials) + 256)

    trainer = trainers.BpeTrainer(
        vocab_size=eff_vocab_size,
        min_frequency=min_frequency,
        special_tokens=all_specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(_iter_texts_from_paths(input_paths, phonemize=phonemize), trainer=trainer)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    return tok


def is_phonemic_tokenizer(tokenizer: Tokenizer) -> bool:
    """Detect whether a loaded tokenizer uses v2 explicit VI phonemic tone tokens (<T1>..<T6>)."""
    return tokenizer.token_to_id("<T1>") is not None and tokenizer.token_to_id("<T2>") is not None


def encode_prompt(
    tokenizer: Tokenizer,
    text: str,
    lang: str = "vi",
    style: str = "neutral",
) -> list[int]:
    """Encode text prefixed by language and style tags (auto-detects v2 phonemic vs legacy raw BPE)."""
    lang_tag = f"<{lang}>" if f"<{lang}>" in SPECIAL_TOKENS else "<vi>"
    style_tag = f"<style_{style}>" if f"<style_{style}>" in SPECIAL_TOKENS else "<style_neutral>"
    body = phonemize_vi_en_text(text, lang=lang) if is_phonemic_tokenizer(tokenizer) else str(text)
    formatted = f"{lang_tag}{style_tag}{body}"
    return tokenizer.encode(formatted).ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Train compact VI+EN phonemic+BPE tokenizer.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        required=True,
        help="Input .jsonl (with 'text' field) or .txt files.",
    )
    parser.add_argument("--vocab-size", type=int, default=2500, help="Target vocabulary size.")
    parser.add_argument("--min-frequency", type=int, default=1, help="Minimum BPE merge frequency.")
    parser.add_argument("--no-phonemize", action="store_true", help="Disable VI phonemic decomposition (legacy raw BPE).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/tokenizer/vi_en_bpe.json"),
        help="Output tokenizer JSON path.",
    )
    args = parser.parse_args()

    tok = train_vi_en_tokenizer(
        input_paths=args.inputs,
        out_path=args.out,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        phonemize=not args.no_phonemize,
    )
    print(f"Saved tokenizer (vocab_size={tok.get_vocab_size()}, phonemic={not args.no_phonemize}) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
