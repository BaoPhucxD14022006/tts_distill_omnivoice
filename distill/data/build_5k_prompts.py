from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any

_SPACE_RE = re.compile(r"\s+")

# Rich, grammatically coherent slot pools for Vietnamese, VI-EN Code-Switching, and English
VI_NAMES = [
    "anh Minh", "chị Lan", "bạn Nam", "cô Hoa", "chú Hùng", "em Thảo",
    "anh Tuấn", "chị Ngọc", "bác Bình", "cô Mai", "anh Khánh", "chị Linh",
]
VI_CITIES = [
    "Hà Nội", "Thành phố Hồ Chí Minh", "Đà Nẵng", "Hải Phòng", "Cần Thơ",
    "Huế", "Nha Trang", "Đà Lạt", "Vũng Tàu", "Bắc Ninh", "Quy Nhơn", "Vinh",
]
VI_WEATHERS = [
    "mát mẻ và có nắng nhẹ", "se lạnh vào sáng sớm", "có mưa rào thoáng qua",
    "trong xanh và gió nhẹ", "hơi oi bức vào buổi trưa", "ấm áp dễ chịu cả ngày",
]
VI_ACTIVITIES = [
    "đi dạo quanh hồ", "uống một ly cà phê sữa đá", "đọc vài trang sách hay",
    "tập thể dục ngoài công viên", "ghé thăm hiệu sách cũ", "gặp gỡ bạn bè thân thiết",
    "nấu một bữa cơm gia đình ấm cúng", "chụp vài bức ảnh kỷ niệm",
]
VI_TOPICS = [
    "quản lý thời gian", "dinh dưỡng buổi sáng", "an toàn giao thông", "kỹ năng giao tiếp",
    "chăm sóc sức khỏe tinh thần", "tiết kiệm chi tiêu hàng tháng", "lịch sử văn hóa địa phương",
    "bảo vệ môi trường xanh", "phương pháp học ngoại ngữ", "thói quen ngủ đủ giấc",
]
VI_TIMES = [
    "sáng nay lúc tám giờ", "chiều nay lúc ba giờ rưỡi", "tối mai lúc bảy giờ",
    "cuối tuần này", "đầu tuần tới", "mười lăm phút nữa", "thứ năm tuần sau",
]
VI_ITEMS = [
    "bộ ấm trà gốm sứ", "chiếc áo khoác chống nắng", "cuốn sổ tay bìa da",
    "hộp cà phê rang xay", "chiếc bình giữ nhiệt inox", "túi vải đựng tài liệu",
    "đôi giày chạy bộ êm ái", "chiếc đèn bàn chống cận", "hộp trà hoa cúc mật ong",
]
VI_PROFESSIONS = [
    "bác sĩ trực ca đêm", "giáo viên chủ nhiệm", "nhân viên điều phối vận hành",
    "kỹ thuật viên bảo trì", "chuyên viên tư vấn tài chính", "hướng dẫn viên du lịch",
]
VI_TONE_PHRASES = [
    "lão nông nhổ cỏ ngoài đồng rồi ngẩng đầu nhìn mây trắng lững lờ trôi",
    "người thợ mộc tỉ mỉ đục đẽo từng đường nét tinh xảo trên phiến gỗ lim",
    "những cơn gió mùa thu khẽ lay động hàng cây liễu rủ ven hồ tĩnh lặng",
    "tiếng chuông chùa ngân vang giữa buổi sớm mai sương phủ mờ sườn núi",
    "đàn chim én chao liệng ríu rít báo hiệu mùa xuân ấm áp đang về",
    "dòng sông hiền hòa uốn lượn qua cánh đồng lúa chín vàng óng ả",
]

# VI-EN Code-switching pools
CS_BRANDS = [
    "ShopeeFood", "Techcombank", "iPhone 16 Pro Max", "MoMo", "TikTok Shop",
    "Viettel", "L'Oreal Paris", "VNPay", "GrabFood", "FPT Shop",
    "Samsung Galaxy", "MacBook Air", "Lazada Mall", "ZaloPay", "Vietcombank",
]
CS_PRICES = [
    "199k", "299k", "499k", "500k", "850k", "1 triệu 290 nghìn đồng",
    "2 triệu 450 nghìn đồng", "29.99 dollars", "120k", "350k",
]
CS_CODES = [
    "GIAM50K", "DH2026", "VIPPRO99", "FREESHIP24", "ALPHA7",
    "SALE30", "ORDER88", "NEWUSER", "FLASH20", "PROMAX16",
]
CS_TECH_TERMS = [
    "pipeline streaming TTS", "micro-service API", "cluster Kubernetes",
    "database PostgreSQL", "model giọng nói AI", "hệ thống webhook thanh toán",
    "module xác thực OAuth", "cache Redis tốc độ cao", "bộ lọc chống ồn realtime",
]
CS_ACTIONS = [
    "deploy bản cập nhật mới", "rollback phiên bản ổn định", "kiểm tra log lỗi trên server",
    "chạy benchmark hiệu năng CPU", "tối ưu độ trễ xuống dưới hai trăm mili giây",
    "đồng bộ dữ liệu backup tự động", "bật chế độ monitoring cảnh báo sớm",
]
CS_SALES_PERKS = [
    "freeship toàn quốc trong ngày", "hoàn tiền mười phần trăm vào ví",
    "tặng kèm voucher giảm giá cho đơn sau", "bảo hành chính hãng mười hai tháng",
    "hỗ trợ đổi trả miễn phí trong bảy ngày", "ưu tiên giao hỏa tốc trong hai giờ",
]

# English pools
EN_NAMES = [
    "Alex", "Sophia", "Daniel", "Rachel", "Michael", "Hannah",
    "David", "Olivia", "Kevin", "Emily", "Nathan", "Claire",
]
EN_CITIES = [
    "Singapore", "Seattle", "London", "Toronto", "Melbourne",
    "Austin", "Chicago", "Boston", "Dublin", "Tokyo",
]
EN_TIMES = [
    "ten thirty tomorrow morning", "two fifteen this afternoon",
    "Thursday at four o'clock", "nine o'clock on Monday",
    "within the next fifteen minutes", "before the end of the day",
]
EN_TOPICS = [
    "quarterly revenue review", "edge speech synthesis", "customer onboarding",
    "cloud security audit", "product launch timeline", "distributed caching",
    "voice agent latency", "annual budget planning", "supply chain logistics",
]
EN_ITEMS = [
    "wireless headset", "mechanical keyboard", "stainless travel mug",
    "portable SSD drive", "ergonomic desk lamp", "noise-canceling earbuds",
    "smartwatch charger", "leather laptop sleeve",
]
EN_BRANDS = [
    "CloudVoice", "Northstar Bank", "Apex Logistics", "BlueWave Health",
    "Vertex Systems", "Metro Dental", "Harbor Books", "Summit Airlines",
]

VI_TEMPLATES: list[tuple[str, str, str]] = [
    # (style, domain, template)
    ("neutral", "vi_daily", "Chào buổi sáng, hôm nay thời tiết tại {city} {weather}, rất hợp để {activity}."),
    ("neutral", "vi_daily", "Mỗi khi có dịp công tác ở {city}, {name} lại tranh thủ {activity} trước khi trời tối."),
    ("cheerful", "vi_daily", "Cuối tuần này ở {city} dự báo trời {weather}, tụi mình hẹn nhau {activity} nhé!"),
    ("neutral", "vi_support", "Xin lỗi {name}, tổng đài đang tiếp nhận nhiều yêu cầu cùng lúc, vui lòng giữ máy trong giây lát."),
    ("neutral", "vi_support", "Dạ em đã kiểm tra thông tin cho {name}, {item} sẽ được giao tới {city} vào {time}."),
    ("cheerful", "vi_support", "Cảm ơn {name} đã tin tưởng sử dụng dịch vụ, đơn đặt {item} của mình đã được xác nhận thành công!"),
    ("neutral", "vi_question", "Tại sao đơn hàng {item} gửi về {city} từ hôm qua mà đến {time} vẫn chưa thấy bưu tá gọi vậy bạn?"),
    ("neutral", "vi_question", "Không biết {name} đã chuẩn bị xong tài liệu cho buổi trao đổi về {topic} vào lúc {time} chưa nhỉ?"),
    ("neutral", "vi_question", "Ở khu vực {city} dạo này thời tiết có còn {weather} như tuần trước không bạn?"),
    ("neutral", "vi_education", "Trong buổi thảo luận về {topic} tại {city}, mọi người đều đồng ý rằng cần thực hành đều đặn mỗi ngày."),
    ("neutral", "vi_profession", "Với vai trò {profession}, {name} luôn nhắc mọi người giữ trật tự và tuân thủ đúng quy định an toàn."),
    ("neutral", "vi_tones", "Khi hoàng hôn buông xuống, {tone_phrase} khiến khung cảnh trở nên bình yên lạ thường."),
    ("neutral", "vi_tones", "Giữa không gian tĩnh mịch buổi sớm, {tone_phrase} như một bức tranh thủy mặc sống động."),
    ("whisper", "vi_whisper", "Này {name}, nói nhỏ thôi kẻo mọi người nghe thấy, lịch hẹn ở {city} đã dời sang {time} rồi đấy."),
    ("whisper", "vi_whisper", "Bạn nhớ giữ kín thông tin cá nhân và chỉ kiểm tra lại hợp đồng {item} khi ở nơi yên tĩnh nhé."),
    ("cheerful", "vi_exclaim", "Tuyệt vời quá {name} ơi! Hôm nay trời {weather}, lại vừa kịp nhận {item} đúng hẹn luôn!"),
    ("neutral", "vi_advice", "Để giữ sức khỏe ổn định khi làm việc căng thẳng, {name} nên tìm hiểu thêm về {topic} và nghỉ ngơi hợp lý."),
    ("neutral", "vi_travel", "Chuyến tàu khởi hành từ {city} dự kiến sẽ đến ga cuối vào {time}, quý khách vui lòng kiểm tra lại hành lý."),
]

CS_TEMPLATES: list[tuple[str, str, str]] = [
    ("sales", "cs_ecommerce", "Dạ bên em đang có flash sale cho {brand} giá chỉ {price}, {name} nhập mã {code} để được {perk} ạ."),
    ("sales", "cs_ecommerce", "Chỉ trong hôm nay trên {brand}, khi đặt đơn giá từ {price} với mã {code}, khách hàng sẽ được {perk}."),
    ("sales", "cs_banking", "{name} chuyển khoản qua {brand} số tiền {price}, phần nội dung ghi đúng mã {code} để hệ thống auto confirm nhé."),
    ("neutral", "cs_logistics", "Nếu khách bấm cancel order trước khi shipper pickup tại {city}, {brand} sẽ auto refund về thẻ trong ba ngày."),
    ("cheerful", "cs_feedback", "Cảm ơn {name} đã để lại review năm sao trên {brand}, đơn {code} trị giá {price} đang được ưu tiên đóng gói!"),
    ("neutral", "cs_tech", "Đội ngũ engineering tại {city} vừa {action} cho {tech} nhằm phục vụ lượng truy cập tăng cao."),
    ("neutral", "cs_tech", "Hệ thống đã tiếp nhận ticket từ khách hàng {brand}, bộ phận kỹ thuật sẽ {action} vào {time}."),
    ("neutral", "cs_podcast", "Chào mừng các bạn quay lại podcast {brand}, hôm nay chúng ta cùng phân tích cách tối ưu {tech} trên CPU."),
    ("sales", "cs_subscription", "Gói hội viên VIP Pro của {brand} giá {price} một tháng đã bao gồm data tốc độ cao và customer support liên tục."),
    ("neutral", "cs_support", "Khi mở app {brand}, {name} nhớ bật notification và kiểm tra email xác nhận mã {code} để hoàn tất onboarding."),
    ("neutral", "cs_security", "Hệ thống {brand} vừa phát hiện đăng nhập lạ trên {tech}, vui lòng kiểm tra lại mã bảo mật {code} ngay."),
    ("sales", "cs_promo", "Đừng bỏ lỡ deal hot từ {brand}! Nhập nhanh voucher {code} khi thanh toán {price} để được {perk}."),
]

EN_TEMPLATES: list[tuple[str, str, str]] = [
    ("neutral", "en_schedule", "Good morning {name}, your meeting with {brand} in {city} is confirmed for {time}."),
    ("neutral", "en_support", "Please hold on for just a moment while I pull up your {brand} account and verify the latest transaction."),
    ("neutral", "en_shipping", "Wait, let me double check that {city} address so the courier delivers your {item} to the right gate."),
    ("neutral", "en_question", "Did you seriously finish the entire {topic} report before {time} without using any templates?"),
    ("neutral", "en_question", "Could you confirm whether {name} already received the replacement {item} from {brand}?"),
    ("cheerful", "en_welcome", "Welcome to our {topic} briefing! Let us walk through the key highlights before taking questions from {city}."),
    ("cheerful", "en_exclaim", "That is fantastic news, {name}! Our team in {city} just wrapped up the {topic} milestone ahead of schedule!"),
    ("neutral", "en_tech", "Our lightweight streaming voice engine delivers natural speech with low latency directly on standard consumer CPUs."),
    ("neutral", "en_tech", "During the {topic} test in {city}, the streaming pipeline maintained sub-second latency under four CPU threads."),
    ("sales", "en_sales", "Upgrade to the {brand} annual plan before {time} and get priority support plus a complimentary {item}."),
    ("whisper", "en_whisper", "Keep your verification code confidential, {name}, and never read your password out loud in a crowded room."),
    ("neutral", "en_travel", "Attention passengers in {city}: boarding for the express service will begin at {time} near the main concourse."),
    ("neutral", "en_order", "Your {brand} order for the {item} has been packed and is scheduled to arrive by {time}."),
    ("neutral", "en_alert", "Warning! Unexpected traffic spike detected on the {city} gateway. Initiating automatic load balancing now."),
]


def _clean_sentence(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def _is_valid_sentence(text: str) -> bool:
    if "{" in text or "}" in text:
        return False
    if re.search(r"\b(\w+)\s+\1\b", text, flags=re.IGNORECASE | re.UNICODE):
        return False
    words = text.split()
    if len(words) < 7 or len(words) > 36:
        return False
    if text[-1] not in ".?!":
        return False
    return True


def _sample_from_templates(
    templates: list[tuple[str, str, str]],
    lang: str,
    target_count: int,
    rng: random.Random,
    seen_texts: set[str],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = target_count * 40

    while len(items) < target_count and attempts < max_attempts:
        attempts += 1
        style, domain, tpl = templates[attempts % len(templates)]
        raw = tpl.format(
            name=rng.choice(VI_NAMES if lang != "en" else EN_NAMES),
            city=rng.choice(VI_CITIES if lang != "en" else EN_CITIES),
            weather=rng.choice(VI_WEATHERS),
            activity=rng.choice(VI_ACTIVITIES),
            topic=rng.choice(VI_TOPICS if lang != "en" else EN_TOPICS),
            time=rng.choice(VI_TIMES if lang != "en" else EN_TIMES),
            item=rng.choice(VI_ITEMS if lang != "en" else EN_ITEMS),
            profession=rng.choice(VI_PROFESSIONS),
            tone_phrase=rng.choice(VI_TONE_PHRASES),
            brand=rng.choice(CS_BRANDS if lang != "en" else EN_BRANDS),
            price=rng.choice(CS_PRICES),
            code=rng.choice(CS_CODES),
            tech=rng.choice(CS_TECH_TERMS),
            action=rng.choice(CS_ACTIONS),
            perk=rng.choice(CS_SALES_PERKS),
        )
        # Capitalize first letter cleanly without distorting Vietnamese/brand casing
        txt = _clean_sentence(raw)
        if txt and txt[0].islower():
            txt = txt[0].upper() + txt[1:]

        if not _is_valid_sentence(txt) or txt in seen_texts:
            continue
        seen_texts.add(txt)
        items.append(
            {
                "lang": lang,
                "style": style,
                "domain": domain,
                "text": txt,
            }
        )

    if len(items) < target_count:
        raise RuntimeError(
            f"Generated only {len(items)}/{target_count} unique sentences for lang={lang}. Expand slot pools."
        )
    return items


def generate_5k_prompts(out_path: Path, count: int = 5000, seed: int = 2026) -> Path:
    rng = random.Random(seed)
    n_vi = int(round(count * 0.45))
    n_cs = int(round(count * 0.30))
    n_en = count - n_vi - n_cs

    seen_texts: set[str] = set()
    vi_items = _sample_from_templates(VI_TEMPLATES, "vi", n_vi, rng, seen_texts)
    cs_items = _sample_from_templates(CS_TEMPLATES, "vi-en", n_cs, rng, seen_texts)
    en_items = _sample_from_templates(EN_TEMPLATES, "en", n_en, rng, seen_texts)

    all_items = vi_items + cs_items + en_items
    rng.shuffle(all_items)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(all_items):
            row = {
                "id": f"script_{idx:05d}",
                **item,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"Generated {len(all_items)} clean unique prompts -> {out_path} "
        f"(vi={n_vi}, vi-en={n_cs}, en={n_en})"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate clean 5,000-sentence VI + VI-EN + EN prompt corpus.")
    parser.add_argument("--out", type=Path, default=Path("distill/data/prompts_vi_en_5000.jsonl"))
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    generate_5k_prompts(out_path=args.out, count=args.count, seed=args.seed)


if __name__ == "__main__":
    main()
