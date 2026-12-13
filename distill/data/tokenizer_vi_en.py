from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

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
]


def _iter_texts_from_paths(paths: list[Path]) -> Iterable[str]:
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
                        yield text
            else:
                for line in f:
                    line = line.strip()
                    if line:
                        yield line


def train_vi_en_tokenizer(
    input_paths: list[Path],
    out_path: Path,
    vocab_size: int = 6000,
    min_frequency: int = 1,
) -> Tokenizer:
    """Train a compact ByteLevel BPE tokenizer tailored for Vietnamese + English + Code-switching."""
    tok = Tokenizer(models.BPE(unk_token="<pad>"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(_iter_texts_from_paths(input_paths), trainer=trainer)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    return tok


def encode_prompt(
    tokenizer: Tokenizer,
    text: str,
    lang: str = "vi",
    style: str = "neutral",
) -> list[int]:
    """Encode text prefixed by language and style tags."""
    lang_tag = f"<{lang}>" if f"<{lang}>" in SPECIAL_TOKENS else "<vi>"
    style_tag = f"<style_{style}>" if f"<style_{style}>" in SPECIAL_TOKENS else "<style_neutral>"
    formatted = f"{lang_tag}{style_tag}{text}"
    return tokenizer.encode(formatted).ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Train compact VI+EN BPE tokenizer.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        required=True,
        help="Input .jsonl (with 'text' field) or .txt files.",
    )
    parser.add_argument("--vocab-size", type=int, default=6000, help="Target vocabulary size.")
    parser.add_argument("--min-frequency", type=int, default=1, help="Minimum BPE merge frequency.")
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
    )
    print(f"Saved tokenizer (vocab_size={tok.get_vocab_size()}) -> {args.out}")


if __name__ == "__main__":
    main()
