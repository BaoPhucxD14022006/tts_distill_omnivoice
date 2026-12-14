from __future__ import annotations

import re
import unicodedata

# Explicit Vietnamese 6-tone vowel decomposition map: char -> (toneless_vowel, tone_id 1..6)
# 1=ngang, 2=sắc, 3=huyền, 4=hỏi, 5=ngã, 6=nặng
_VI_TONE_GROUPS: list[tuple[str, str]] = [
    ("a", "aáàảãạ"),
    ("ă", "ăắằẳẵặ"),
    ("â", "âấầẩẫậ"),
    ("e", "eéèẻẽẹ"),
    ("ê", "êếềểễệ"),
    ("i", "iíìỉĩị"),
    ("o", "oóòỏõọ"),
    ("ô", "ôốồổỗộ"),
    ("ơ", "ơớờởỡợ"),
    ("u", "uúùủũụ"),
    ("ư", "ưứừửữự"),
    ("y", "yýỳỷỹỵ"),
]

_CHAR_TO_BASE_TONE: dict[str, tuple[str, int]] = {}
for _base, _variants in _VI_TONE_GROUPS:
    for _t_idx, _ch in enumerate(_variants, start=1):
        _CHAR_TO_BASE_TONE[_ch] = (_base, _t_idx)

_VI_VOWELS = set("aăâeêioôơuưy")

# Sorted longest-first for greedy matching; canonicalizes k->c, gh->g, ngh->ng
_VI_ONSETS: tuple[tuple[str, str], ...] = (
    ("ngh", "ng"),
    ("ng", "ng"),
    ("nh", "nh"),
    ("ch", "ch"),
    ("tr", "tr"),
    ("th", "th"),
    ("ph", "ph"),
    ("kh", "kh"),
    ("gh", "g"),
    ("qu", "qu"),
    ("gi", "gi"),
    ("b", "b"),
    ("c", "c"),
    ("d", "d"),
    ("đ", "đ"),
    ("g", "g"),
    ("h", "h"),
    ("k", "c"),
    ("l", "l"),
    ("m", "m"),
    ("n", "n"),
    ("p", "p"),
    ("r", "r"),
    ("s", "s"),
    ("t", "t"),
    ("v", "v"),
    ("x", "x"),
)

_VI_CODAS = ("", "c", "ch", "m", "n", "ng", "nh", "p", "t")

# Common valid Vietnamese vowel nuclei (after stripping tone)
_VI_NUCLEI = {
    "a", "ă", "â", "e", "ê", "i", "o", "ô", "ơ", "u", "ư", "y",
    "ai", "ao", "au", "ay", "âu", "ây", "eo", "êu", "ia", "iê", "iu",
    "oa", "oă", "oe", "oi", "oo", "ôi", "ơi", "ua", "uâ", "uê", "ui",
    "uô", "uơ", "uy", "ưa", "ưi", "ươ", "ưu", "ya", "yê",
    "iêu", "oai", "oao", "oay", "oeo", "uai", "uây", "uôi", "uya", "uyê", "uyu", "ươi", "ươu", "yêu",
}

_VI_DIACRITIC_CHARS = set("ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")
_TOKEN_RE = re.compile(r"[A-Za-zÀ-ỹà-ỹĐđ0-9]+|[.,?!:;—–\-\(\)\"']+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])")

CANONICAL_VI_ONSETS: tuple[str, ...] = tuple(dict.fromkeys(canon for _, canon in _VI_ONSETS))
VI_TONE_TOKENS: tuple[str, ...] = tuple(f"<T{i}>" for i in range(1, 7))
VI_PUNCT_TOKENS: tuple[str, ...] = (",", ".", "?", "!", ":", ";")

# Pre-build complete canonical Vietnamese phonemic vocabulary tokens (~200 atomic tokens)
VI_PHONEME_SPECIAL_TOKENS: list[str] = (
    [f"<vo:{o}>" for o in CANONICAL_VI_ONSETS]
    + list(VI_TONE_TOKENS)
    + ["<ew>"]
)

_VI_DIGITS = {
    "0": "không",
    "1": "một",
    "2": "hai",
    "3": "ba",
    "4": "bốn",
    "5": "năm",
    "6": "sáu",
    "7": "bảy",
    "8": "tám",
    "9": "chín",
}


def decompose_vi_syllable(word: str) -> tuple[str, str, int] | None:
    """
    Decompose a Vietnamese syllable into (canonical_onset, toneless_rhyme, tone_id 1..6).
    Returns None if the word is not a valid Vietnamese syllable (e.g., an English word).
    """
    w = unicodedata.normalize("NFC", word).lower()
    if not w or not all(ch.isalpha() for ch in w):
        return None
    # Reject letters absent from Vietnamese orthography
    if any(ch in "fwjz" for ch in w):
        return None

    tone = 1
    chars: list[str] = []
    for ch in w:
        if ch in _CHAR_TO_BASE_TONE:
            base, t = _CHAR_TO_BASE_TONE[ch]
            if t != 1:
                if tone != 1 and tone != t:
                    return None
                tone = t
            chars.append(base)
        else:
            chars.append(ch)
    toneless = "".join(chars)

    onset = ""
    rem = toneless
    if toneless.startswith("gi"):
        if len(toneless) == 2:
            # "gì", "gi" -> onset gi, rhyme i
            onset, rem = "gi", "i"
        elif toneless[2] in _VI_VOWELS:
            # "giá" -> gi + a; "giêng" -> gi + iêng (or êng -> iêng)
            onset = "gi"
            rem = toneless[2:]
            if rem.startswith("ê"):
                rem = "i" + rem
        else:
            # "gìn", "giữ" -> gi + i + coda
            onset = "gi"
            rem = "i" + toneless[2:]
    elif toneless.startswith("qu") and len(toneless) > 2:
        onset = "qu"
        rem = toneless[2:]
    else:
        for raw_o, canon_o in _VI_ONSETS:
            if raw_o in ("gi", "qu"):
                continue
            if toneless.startswith(raw_o):
                onset = canon_o
                rem = toneless[len(raw_o) :]
                break

    if not rem:
        return None

    # Validate rhyme = valid Vietnamese nucleus + valid Vietnamese coda
    coda_matched = None
    for coda in sorted(_VI_CODAS, key=len, reverse=True):
        if coda == "" or rem.endswith(coda):
            nuc = rem[: len(rem) - len(coda)] if coda else rem
            if nuc in _VI_NUCLEI:
                coda_matched = coda
                break
    if coda_matched is None:
        return None

    return onset, rem, tone


def _has_vi_diacritic(word: str) -> bool:
    return any(ch in _VI_DIACRITIC_CHARS for ch in unicodedata.normalize("NFC", word).lower())


def _expand_short_number_vi(num_str: str) -> list[str]:
    if len(num_str) <= 4:
        return [_VI_DIGITS[ch] for ch in num_str if ch in _VI_DIGITS]
    return [_VI_DIGITS[ch] for ch in num_str[:8] if ch in _VI_DIGITS]


def phonemize_vi_en_text(text: str, lang: str = "vi") -> str:
    """
    Convert raw VI / EN / VI-EN code-switching text into a phonemic token sequence:
    - Vietnamese syllables -> explicit `<vo:onset> <vr:rhyme> <T1..T6>` tokens (preserving 6 tones!).
    - English / loanwords -> `<ew>word` lowercase pieces so BPE handles English cleanly.
    - Punctuation (`, . ? ! : ;`) -> preserved verbatim as explicit prosody/pause tokens.
    """
    norm = unicodedata.normalize("NFC", str(text)).strip()
    if not norm:
        return ""

    lang_norm = (lang or "vi").lower()
    raw_tokens = _TOKEN_RE.findall(norm)
    out: list[str] = []

    for tok in raw_tokens:
        if len(tok) == 1 and tok in ",.?!:;":
            out.append(tok)
            continue
        if all(ch in ".,?!:;—–-()\"'" for ch in tok):
            if any(ch in ",.?!" for ch in tok):
                out.append(tok[0])
            continue

        # Split camelCase / alphanumeric code-switching tokens like ShopeeFood, iPhone16, 299k, GIAM50K
        subtokens = _CAMEL_SPLIT_RE.split(tok)
        for sub in subtokens:
            if not sub:
                continue
            if sub.isdigit():
                if lang_norm == "en":
                    out.append(f"<ew>{sub} ")
                else:
                    for digit_word in _expand_short_number_vi(sub):
                        dec = decompose_vi_syllable(digit_word)
                        if dec is not None:
                            o, r, t = dec
                            out.append((f"<vo:{o}>" if o else "") + f"<vr:{r}><T{t}>")
                continue

            # In pure English mode, treat words without Vietnamese diacritics as English
            if lang_norm == "en" and not _has_vi_diacritic(sub):
                out.append(f"<ew>{sub.lower()} ")
                continue

            # In VI or VI-EN mode, try Vietnamese phonemic syllable decomposition first
            dec = decompose_vi_syllable(sub)
            if dec is not None and (_has_vi_diacritic(sub) or lang_norm == "vi" or len(sub) <= 5):
                o, r, t = dec
                out.append((f"<vo:{o}>" if o else "") + f"<vr:{r}><T{t}>")
            else:
                out.append(f"<ew>{sub.lower()} ")

    return "".join(out).strip()
