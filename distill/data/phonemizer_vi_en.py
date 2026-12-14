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
# Split ShopeeFood/TikTok/GrabFood, but keep iPhone/iPad/eBay/MoMo intact (needs >= 2 lowercase letters before the capital)
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z]{2})(?=[A-Z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])")
_SPACE_RE = re.compile(r"\s+")

CANONICAL_VI_ONSETS: tuple[str, ...] = tuple(dict.fromkeys(canon for _, canon in _VI_ONSETS))
VI_TONE_TOKENS: tuple[str, ...] = tuple(f"<T{i}>" for i in range(1, 7))
VI_PUNCT_TOKENS: tuple[str, ...] = (",", ".", "?", "!", ":", ";")

# Every rhyme the decomposer can possibly emit (valid nucleus x valid coda). Registered up-front so the
# tokenizer vocabulary is independent of the training corpus (no '<','vr',':' fragmentation on rare rhymes).
VI_RHYME_TOKENS: tuple[str, ...] = tuple(
    sorted({f"<vr:{n}{c}>" for n in _VI_NUCLEI for c in _VI_CODAS})
)

# Pre-build complete canonical Vietnamese phonemic vocabulary tokens
VI_PHONEME_SPECIAL_TOKENS: list[str] = (
    [f"<vo:{o}>" for o in CANONICAL_VI_ONSETS]
    + list(VI_RHYME_TOKENS)
    + list(VI_TONE_TOKENS)
    + ["<ew>"]
)

_VI_DIGITS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")
_EN_DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_EN_TEENS = (
    "ten", "eleven", "twelve", "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
)
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")

# Unmistakable English loanwords/tech words even inside Vietnamese sentences (never bare unaccented VI)
_EN_LOANWORDS_IN_VI: frozenset[str] = frozenset({
    "app", "api", "atm", "auto", "bot", "bug", "chat", "code", "cpu", "data", "deal",
    "demo", "doc", "fan", "free", "git", "gpu", "hot", "hub", "id", "job", "key", "kit",
    "lab", "lag", "link", "log", "mail", "mall", "max", "mic", "mix", "mod", "momo",
    "net", "ok", "otp", "paris", "pay", "pin", "pod", "pop", "pro", "pub", "ram", "rap",
    "rep", "rom", "sale", "ship", "shop", "sim", "sql", "ssd", "tag", "team", "tech",
    "test", "text", "tip", "top", "tts", "url", "usb", "user", "vip", "web", "wifi",
})

# Strict English-only words that happen to match VI syllable phonotactics (applied in lang="vi-en")
# Carefully excludes genuine common unaccented VI words (em, anh, cho, con, ngay, qua, nha, khi, sau, hai, ba, nam, may, tin, to, tan, son, in, ...)
_EN_FUNCTION_AND_SHORT_WORDS: frozenset[str] = _EN_LOANWORDS_IN_VI | frozenset({
    "the", "then", "that", "than", "them", "they", "this", "there", "these", "those",
    "man", "men", "ten", "one", "two", "six", "air", "all", "and", "any", "are", "bad",
    "bag", "bar", "bat", "bed", "bet", "big", "bit", "box", "boy", "bus", "but", "buy",
    "can", "cap", "car", "cat", "cup", "cut", "dad", "day", "did", "dip", "dog", "dot",
    "dry", "due", "ear", "eat", "egg", "end", "eye", "far", "fat", "few", "fit", "fix",
    "fly", "for", "fun", "gap", "gas", "get", "god", "got", "gun", "guy", "had", "has",
    "hat", "her", "hey", "him", "his", "hit", "hop", "how", "hug", "ice", "ill", "its",
    "is", "it", "jam", "jar", "jaw", "jet", "joy", "kid", "lap", "law", "lay", "led",
    "leg", "let", "lid", "lie", "lip", "lot", "low", "mad", "map", "mat", "met", "mid",
    "mob", "mom", "mud", "mug", "nap", "new", "nil", "nod", "non", "nor", "not", "now",
    "nut", "odd", "off", "oil", "old", "on", "opt", "our", "out", "owe", "own", "pad",
    "pal", "pan", "par", "pat", "paw", "pea", "pen", "per", "pet", "pic", "pie", "pig",
    "pit", "pot", "put", "rag", "ran", "rat", "raw", "red", "rid", "rig", "rim", "rip",
    "rob", "rod", "rot", "row", "rub", "rug", "sad", "sat", "saw", "say", "sea", "see",
    "set", "she", "shy", "sip", "sir", "sit", "ski", "sky", "sob", "sum", "sun", "sup",
    "tab", "tap", "tar", "tax", "tea", "tie", "toe", "ton", "too", "toy", "try", "tub",
    "tug", "use", "van", "vat", "vet", "via", "war", "was", "way", "wet", "who", "why",
    "win", "won", "yes", "yet", "you", "bank", "bill", "call", "card", "cash", "core",
    "cost", "date", "fast", "fine", "good", "help", "high", "home", "host", "info",
    "item", "live", "load", "menu", "mini", "mode", "name", "node", "note", "open",
    "pack", "page", "pass", "plan", "plus", "post", "rate", "scan", "sign", "site",
    "slot", "step", "stop", "sync", "task", "time", "tool", "vibe",
})

# Ambiguous short ASCII words (could be VI or EN) -> become <ew> in vi-en ONLY when adjacent to an EN token
_EN_CONTEXT_AMBIGUOUS: frozenset[str] = frozenset({
    "in", "to", "go", "or", "so", "no", "do", "be", "me", "we", "he", "by", "my",
    "up", "us", "as", "at", "an", "of", "if", "may", "run", "son", "tin", "tan", "ai",
})


def _read_vi_three_digits(n: int, full_hundreds: bool = False) -> str:
    hundreds = n // 100
    tens = (n % 100) // 10
    ones = n % 10
    parts: list[str] = []

    if hundreds > 0 or full_hundreds:
        parts.append(f"{_VI_DIGITS[hundreds]} trăm")
        if tens == 0 and ones > 0:
            parts.append("linh")

    if tens > 1:
        parts.append(f"{_VI_DIGITS[tens]} mươi")
        if ones == 1:
            parts.append("mốt")
        elif ones == 4:
            parts.append("tư")
        elif ones == 5:
            parts.append("lăm")
        elif ones > 0:
            parts.append(_VI_DIGITS[ones])
    elif tens == 1:
        parts.append("mười")
        if ones == 5:
            parts.append("lăm")
        elif ones > 0:
            parts.append(_VI_DIGITS[ones])
    else:
        if ones > 0:
            parts.append(_VI_DIGITS[ones])

    return " ".join(parts)


def int_to_vi_words(n: int) -> str:
    """Convert non-negative integer to natural spoken Vietnamese cardinal words."""
    if n == 0:
        return "không"
    if n < 0:
        return f"âm {int_to_vi_words(-n)}"

    units = ("", "nghìn", "triệu", "tỷ")
    groups: list[int] = []
    rem = n
    while rem > 0:
        groups.append(rem % 1000)
        rem //= 1000

    parts: list[str] = []
    highest = len(groups) - 1
    for idx in range(highest, -1, -1):
        g = groups[idx]
        if g == 0:
            continue
        full_h = idx < highest
        chunk = _read_vi_three_digits(g, full_hundreds=full_h)
        unit = units[idx] if idx < len(units) else ""
        parts.append(f"{chunk} {unit}".strip() if unit else chunk)

    return " ".join(parts)


def _read_en_three_digits(n: int) -> str:
    hundreds = n // 100
    rem = n % 100
    parts: list[str] = []
    if hundreds > 0:
        parts.append(f"{_EN_DIGITS[hundreds]} hundred")
    if rem >= 20:
        t = _EN_TENS[rem // 10]
        o = _EN_DIGITS[rem % 10] if rem % 10 > 0 else ""
        parts.append(f"{t} {o}".strip())
    elif rem >= 10:
        parts.append(_EN_TEENS[rem - 10])
    elif rem > 0:
        parts.append(_EN_DIGITS[rem])
    return " ".join(parts)


def int_to_en_words(n: int) -> str:
    """Convert non-negative integer to natural spoken English cardinal words."""
    if n == 0:
        return "zero"
    if n < 0:
        return f"minus {int_to_en_words(-n)}"

    units = ("", "thousand", "million", "billion")
    groups: list[int] = []
    rem = n
    while rem > 0:
        groups.append(rem % 1000)
        rem //= 1000

    parts: list[str] = []
    for idx in range(len(groups) - 1, -1, -1):
        g = groups[idx]
        if g == 0:
            continue
        chunk = _read_en_three_digits(g)
        unit = units[idx] if idx < len(units) else ""
        parts.append(f"{chunk} {unit}".strip() if unit else chunk)
    return " ".join(parts)


def _digits_to_words(digit_str: str, lang: str) -> str:
    table = _EN_DIGITS if lang == "en" else _VI_DIGITS
    return " ".join(table[int(ch)] for ch in digit_str if ch.isdigit())


def _verbalize_digit_token(num_str: str, lang: str) -> str:
    """
    Verbalize an unsigned integer token without truncation:
    - Leading-zero numbers (e.g. phone numbers '0901234567', '024') or >=10 digits -> digit-by-digit (all digits kept).
    - Normal numbers -> full natural Vietnamese or English cardinal words ('2024' -> 'hai nghìn không trăm hai mươi tư').
    """
    if not num_str or not num_str.isdigit():
        return num_str
    if (len(num_str) >= 2 and num_str.startswith("0")) or len(num_str) >= 10:
        return _digits_to_words(num_str, lang=lang)
    val = int(num_str)
    return int_to_en_words(val) if lang == "en" else int_to_vi_words(val)


def normalize_numbers_vi_en(text: str, lang: str = "vi") -> str:
    """
    Normalize digits, prices, percentages, decimals, and phone numbers into spoken words
    BEFORE phonemization (and optionally before Teacher generation so Teacher & Student match 100%).
    """
    norm = unicodedata.normalize("NFC", str(text)).strip()
    if not norm or not any(ch.isdigit() for ch in norm):
        return norm

    lang_norm = (lang or "vi").lower()
    is_en = lang_norm == "en"

    # 1. Dollar currency with optional decimal: "$29.99" or "29.99 dollars" / "89 dollars"
    def _repl_usd_prefix(m: re.Match[str]) -> str:
        whole, frac = m.group(1), m.group(2)
        if is_en or lang_norm == "vi-en":
            if frac is not None:
                return f"{int_to_en_words(int(whole))} point {_digits_to_words(frac, 'en')} dollars"
            return f"{int_to_en_words(int(whole))} dollars"
        if frac is not None:
            return f"{int_to_vi_words(int(whole))} phẩy {_digits_to_words(frac, 'vi')} đô la"
        return f"{int_to_vi_words(int(whole))} đô la"

    norm = re.sub(r"\$(\d+)(?:\.(\d+))?", _repl_usd_prefix, norm)

    def _repl_usd_suffix(m: re.Match[str]) -> str:
        whole, frac, unit = m.group(1), m.group(2), m.group(3)
        if is_en or lang_norm == "vi-en":
            if frac is not None:
                return f"{int_to_en_words(int(whole))} point {_digits_to_words(frac, 'en')} {unit}"
            return f"{int_to_en_words(int(whole))} {unit}"
        if frac is not None:
            return f"{int_to_vi_words(int(whole))} phẩy {_digits_to_words(frac, 'vi')} {unit}"
        return f"{int_to_vi_words(int(whole))} {unit}"

    norm = re.sub(r"\b(\d+)(?:\.(\d+))?\s+(dollars?|usd)\b", _repl_usd_suffix, norm, flags=re.IGNORECASE)

    # 2. Vietnamese price shorthand: "299k", "500K", "199k" (standalone, not glued inside codes like GIAM50K)
    if not is_en:
        norm = re.sub(
            r"(?<![A-Za-zÀ-ỹà-ỹĐđ0-9])(\d{1,4})[kK](?![A-Za-zÀ-ỹà-ỹĐđ0-9])",
            lambda m: f"{int_to_vi_words(int(m.group(1)))} nghìn",
            norm,
        )

    # 3. Percentages: "15%", "3.5%", "3,5%"
    def _repl_percent(m: re.Match[str]) -> str:
        whole, frac = m.group(1), m.group(2)
        if is_en:
            if frac is not None:
                return f"{int_to_en_words(int(whole))} point {_digits_to_words(frac, 'en')} percent"
            return f"{int_to_en_words(int(whole))} percent"
        if frac is not None:
            return f"{int_to_vi_words(int(whole))} phẩy {_digits_to_words(frac, 'vi')} phần trăm"
        return f"{int_to_vi_words(int(whole))} phần trăm"

    norm = re.sub(r"\b(\d+)(?:[.,](\d+))?%", _repl_percent, norm)

    # 4. Thousands-separated numbers (e.g. "1.500.000" in VI, "1,500,000" in EN)
    if is_en:
        norm = re.sub(r"\b(\d{1,3}(?:,\d{3})+)\b", lambda m: int_to_en_words(int(m.group(1).replace(",", ""))), norm)
    else:
        norm = re.sub(r"\b(\d{1,3}(?:\.\d{3})+)\b", lambda m: int_to_vi_words(int(m.group(1).replace(".", ""))), norm)

    # 5. Decimal numbers (e.g. "29.99", "3,5")
    def _repl_decimal(m: re.Match[str]) -> str:
        whole, frac = m.group(1), m.group(2)
        if is_en:
            return f"{int_to_en_words(int(whole))} point {_digits_to_words(frac, 'en')}"
        return f"{int_to_vi_words(int(whole))} phẩy {_digits_to_words(frac, 'vi')}"

    norm = re.sub(r"\b(\d+)[.,](\d+)\b", _repl_decimal, norm)

    # 6. All remaining digit runs (standalone numbers, phone numbers, years, or embedded in codes like FLASH20 / GIAM50K)
    norm = re.sub(
        r"\d+",
        lambda m: " " + _verbalize_digit_token(m.group(0), lang="en" if is_en else "vi") + " ",
        norm,
    )

    return _SPACE_RE.sub(" ", norm).strip()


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
            # "giá" -> gi + a; "giêng" -> gi + iêng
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


def phonemize_vi_en_text(text: str, lang: str = "vi") -> str:
    """
    Convert raw VI / EN / VI-EN code-switching text into a phonemic token sequence:
    - Numbers/prices/phone numbers are first verbalized into full spoken words (no digit truncation).
    - Vietnamese syllables -> explicit `<vo:onset><vr:rhyme><T1..T6>` tokens (preserving 6 tones!).
    - English / loanwords -> `<ew>word ` lowercase pieces so BPE handles English cleanly.
    - Punctuation (`, . ? ! : ;`) -> preserved verbatim as explicit prosody/pause tokens.
    """
    norm = normalize_numbers_vi_en(text, lang=lang)
    if not norm:
        return ""

    lang_norm = (lang or "vi").lower()
    alpha_chars = [c for c in norm if c.isalpha()]
    is_all_caps_sentence = bool(alpha_chars) and all(c.isupper() for c in alpha_chars)

    raw_tokens = _TOKEN_RE.findall(norm)
    # Build intermediate tagged items: (kind, payload, raw_lower)
    # kind in {"punct", "vi", "en", "ambig_vi"}
    items: list[tuple[str, str, str]] = []

    for tok in raw_tokens:
        if len(tok) == 1 and tok in ",.?!:;":
            items.append(("punct", tok, tok))
            continue
        if all(ch in ".,?!:;—–-()\"'" for ch in tok):
            if any(ch in ",.?!" for ch in tok):
                items.append(("punct", tok[0], tok[0]))
            continue

        # Split camelCase compounds like ShopeeFood, GrabFood, TechReview, iPhone
        subtokens = [s for s in _CAMEL_SPLIT_RE.split(tok) if s]
        is_camel_compound = len(subtokens) > 1 and not _has_vi_diacritic(tok)

        for sub in subtokens:
            sub_low = sub.lower()

            # Pure English mode: everything without Vietnamese diacritics is English
            if lang_norm == "en" and not _has_vi_diacritic(sub):
                items.append(("en", f"<ew>{sub_low} ", sub_low))
                continue

            # Explicit Vietnamese diacritics always win if valid syllable
            if _has_vi_diacritic(sub):
                dec = decompose_vi_syllable(sub)
                if dec is not None:
                    o, r, t = dec
                    items.append(("vi", (f"<vo:{o}>" if o else "") + f"<vr:{r}><T{t}>", sub_low))
                else:
                    items.append(("en", f"<ew>{sub_low} ", sub_low))
                continue

            # From here on: ASCII-only token in VI or VI-EN mode
            # 1) CamelCase brand/tech compound (ShopeeFood, VNPay, TechReview, MacBook) -> English
            if is_camel_compound:
                items.append(("en", f"<ew>{sub_low} ", sub_low))
                continue

            # 2) Mixed-case sentence ALL-CAPS ASCII acronym (AI, VIP, CPU, API, TTS, FPT, GIAM, DH) -> English
            if not is_all_caps_sentence and len(sub) >= 2 and sub.isupper() and sub.isascii():
                items.append(("en", f"<ew>{sub_low} ", sub_low))
                continue

            # 3) Explicit English blacklist (strict loanwords in VI; full short-EN blacklist in VI-EN)
            if lang_norm == "vi-en" and sub_low in _EN_FUNCTION_AND_SHORT_WORDS:
                items.append(("en", f"<ew>{sub_low} ", sub_low))
                continue
            if lang_norm == "vi" and sub_low in _EN_LOANWORDS_IN_VI:
                items.append(("en", f"<ew>{sub_low} ", sub_low))
                continue

            # 4) Valid Vietnamese syllable (e.g. em, anh, cho, con, ngay, hai, ba, nam, Minh, Lan, ...)
            dec = decompose_vi_syllable(sub)
            if dec is not None:
                o, r, t = dec
                vi_repr = (f"<vo:{o}>" if o else "") + f"<vr:{r}><T{t}>"
                if lang_norm == "vi-en" and sub_low in _EN_CONTEXT_AMBIGUOUS:
                    items.append(("ambig_vi", vi_repr, sub_low))
                else:
                    items.append(("vi", vi_repr, sub_low))
            else:
                items.append(("en", f"<ew>{sub_low} ", sub_low))

    # Context pass for ambiguous short words in VI-EN (e.g. "in the", "to go", "may be", "AI model")
    if lang_norm == "vi-en" and any(k == "ambig_vi" for k, _, _ in items):
        resolved: list[tuple[str, str, str]] = list(items)
        for i, (kind, payload, sub_low) in enumerate(items):
            if kind != "ambig_vi":
                continue
            prev_en = i > 0 and items[i - 1][0] == "en"
            next_en = i + 1 < len(items) and items[i + 1][0] == "en"
            if prev_en or next_en:
                resolved[i] = ("en", f"<ew>{sub_low} ", sub_low)
            else:
                resolved[i] = ("vi", payload, sub_low)
        items = resolved

    return "".join(payload for _, payload, _ in items).strip()
