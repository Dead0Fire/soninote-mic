"""Deterministic, zero-hallucination Chinese punctuation normalization & ITN (Inverse Text Normalization).

Designed specifically for Chinese-English technical voice dictation:
  - Normalizes half-width punctuation adjacent to CJK characters (e.g. Cohere's ASCII `,` -> `，`)
    without corrupting numbers (`1,000`), URLs (`https://...`), decimals (`3.14`), or English phrases.
  - Converts spoken Chinese numbers into clean Arabic numerals for percentages, scientific notation,
    years/dates, decimals, clock times, and technical/measurement units while strictly protecting
    everyday Chinese idioms and phrases (`一下`, `一起`, `一位朋友`, `一般`, `一直`, `一度`, etc.).
"""
from __future__ import annotations

import re

_CJK = r"[\u4e00-\u9fff]"
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}


def parse_cn_int(s: str) -> int | None:
    """Parse a Chinese integer expression (0 .. 999,999,999) or digit string."""
    s = s.strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    # Pure digit-by-digit sequence like "二零二六" or "四零一"
    if len(s) >= 2 and all(ch in _CN_DIGITS for ch in s):
        return int("".join(str(_CN_DIGITS[ch]) for ch in s))

    def _parse_section(sec: str) -> int | None:
        total = 0
        num = 0
        seen = False
        for ch in sec:
            if ch in _CN_DIGITS:
                num = _CN_DIGITS[ch]
                seen = True
            elif ch in _CN_UNITS:
                unit = _CN_UNITS[ch]
                if num == 0 and not seen:
                    num = 1  # "十二" -> 12
                total += num * unit
                num = 0
                seen = True
            else:
                return None
        return total + num if seen else None

    if "万" in s:
        hi, _, lo = s.partition("万")
        hi_v = _parse_section(hi) if hi else 1
        if hi_v is None:
            return None
        if not lo:
            return hi_v * 10000
        lo_v = _parse_section(lo)
        if lo_v is None:
            return None
        # Handle colloquial "三万五" -> 35000
        if len(lo) == 1 and lo in _CN_DIGITS:
            lo_v *= 1000
        return hi_v * 10000 + lo_v
    return _parse_section(s)


def parse_cn_number(s: str) -> str | None:
    """Parse Chinese integer or decimal like '三点一四' -> '3.14', '三十二' -> '32'."""
    s = s.strip()
    if not s:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return s
    neg = False
    if s.startswith("负"):
        neg = True
        s = s[1:]
    if "点" in s:
        ip, _, fp = s.partition("点")
        if not ip or not fp or not all(ch in _CN_DIGITS or ch.isdigit() for ch in fp):
            return None
        iv = parse_cn_int(ip)
        if iv is None:
            return None
        f_digits = "".join(str(_CN_DIGITS[ch]) if ch in _CN_DIGITS else ch for ch in fp)
        return f"{'-' if neg else ''}{iv}.{f_digits}"
    iv = parse_cn_int(s)
    if iv is None:
        return None
    return f"{'-' if neg else ''}{iv}"


def normalize_cjk_punctuation(text: str) -> str:
    """Convert half-width punctuation adjacent to CJK characters into full-width Chinese punctuation."""
    if not text or not re.search(_CJK, text):
        return text
    for half_p, full_p in ((",", "，"), ("?", "？"), ("!", "！"), (";", "；")):
        esc = re.escape(half_p)
        text = re.sub(rf"(?<={_CJK})\s*{esc}\s*", full_p, text)
        text = re.sub(rf"\s*{esc}\s*(?={_CJK})", full_p, text)
    # Clause comma between ASCII/digits and English word inside a CJK sentence (e.g. "调到32,learning")
    text = re.sub(r"(?<=[A-Za-z0-9])\s*,\s*(?=[A-Za-z])", "，", text)
    # Colon after CJK (avoid URLs like http:// or digital times like 12:30)
    text = re.sub(rf"(?<={_CJK})\s*:\s*(?!//)", "：", text)
    return text


_CN_NUM_CHAR = r"[零〇一二两三四五六七八九十百千万]"
_CN_NUM_OR_DIGIT = r"[零〇一二两三四五六七八九十百千万0-9]"


def normalize_cn_itn(text: str) -> str:
    """Apply conservative, zero-hallucination Chinese ITN."""
    if not text or not re.search(_CJK, text):
        return text

    # 1. Scientific notation: "三乘十的负四次方" / "3乘10的负四次方" -> "3×10^-4"
    def _sci(m: re.Match) -> str:
        base = parse_cn_number(m.group(1))
        exp = parse_cn_int(m.group(3))
        if base is None or exp is None:
            return m.group(0)
        sign = "-" if m.group(2) else ""
        return f"{base}×10^{sign}{exp}"

    text = re.sub(
        rf"(负?{_CN_NUM_OR_DIGIT}+(?:\.{_CN_NUM_OR_DIGIT}+|点[零〇一二三四五六七八九0-9]+)?)\s*乘以?\s*(?:十|10)的(负)?({_CN_NUM_OR_DIGIT}+)次方",
        _sci,
        text,
    )

    # 2. Percentages: "百分之三十五" / "百分之三点五" -> "35%" / "3.5%"
    def _pct(m: re.Match) -> str:
        raw = m.group(1)
        if raw == "百":
            return "100%"
        val = parse_cn_number(raw)
        return f"{val}%" if val is not None else m.group(0)

    text = re.sub(rf"百分之({_CN_NUM_OR_DIGIT}+(?:点[零〇一二三四五六七八九0-9]+|\.[0-9]+)?)", _pct, text)

    # 3. Four-digit years: "二零二六年" -> "2026年"
    def _year(m: re.Match) -> str:
        digits = "".join(str(_CN_DIGITS[ch]) for ch in m.group(1))
        return f"{digits}年"

    text = re.sub(r"([一二][零〇一二三四五六七八九]{3})年", _year, text)

    # 4. Dates: "十二月二十五号" -> "12月25号" (requires both month & day to avoid idioms like "一月" / "十月怀胎")
    def _date(m: re.Match) -> str:
        mo = parse_cn_int(m.group(1))
        dy = parse_cn_int(m.group(2))
        if mo is None or dy is None or not (1 <= mo <= 12 and 1 <= dy <= 31):
            return m.group(0)
        return f"{mo}月{dy}{m.group(3)}"

    text = re.sub(r"(十[一二]?|[一二三四五六七八九])月([一二三]?十[一二三四五六七八九]?|[一二三四五六七八九])(日|号)", _date, text)

    # 5. Clock time with 半 or 分钟: "三点半" -> "3点半", "八点三十分" -> "8点30分"
    def _clock_half(m: re.Match) -> str:
        hr = parse_cn_int(m.group(1))
        return f"{hr}点半" if hr is not None and 0 <= hr <= 24 else m.group(0)

    text = re.sub(r"(?<![零〇一二两三四五六七八九十百千万])(二十[零一二三四]?|十[一二三四五六七八九]?|[零一二两三四五六七八九])点半", _clock_half, text)

    def _clock_min(m: re.Match) -> str:
        hr = parse_cn_int(m.group(1))
        mn = parse_cn_int(m.group(2))
        if hr is None or mn is None or not (0 <= hr <= 24 and 0 <= mn <= 59):
            return m.group(0)
        return f"{hr}:{mn:02d}"

    text = re.sub(
        r"(?<![零〇一二两三四五六七八九十百千万])(二十[零一二三四]?|十[一二三四五六七八九]?|[零一二两三四五六七八九])点([一二三四五]?十[一二三四五六七八九]?|零[一二三四五六七八九])分",
        _clock_min,
        text,
    )

    # 6. Decimals: "三点一四" -> "3.14", "零点六B" -> "0.6B" (never touch clock times like "三点十分" or "一点儿")
    def _dec(m: re.Match) -> str:
        val = parse_cn_number(m.group(1))
        return val if val is not None else m.group(0)

    text = re.sub(
        rf"(负?{_CN_NUM_CHAR}+点[零〇一二三四五六七八九]+)(?![钟半分儿])",
        _dec,
        text,
    )

    # 7. ASCII tech/metric units: "八个G" -> "8G", "三十二GB" -> "32GB", "十六ms" -> "16ms", "四k" -> "4k"
    def _ascii_unit(m: re.Match) -> str:
        raw_num, optional_ge, unit = m.group(1), m.group(2), m.group(3)
        # Skip single "一" with "个" only if it looks like "一个B" unless GB/MB/TB/KB/G
        if raw_num in ("一", "两") and optional_ge and unit.upper() not in ("G", "GB", "MB", "KB", "TB"):
            return m.group(0)
        val = parse_cn_int(raw_num)
        return f"{val}{unit}" if val is not None else m.group(0)

    text = re.sub(
        rf"(?<![零〇一二两三四五六七八九十百千万0-9])({_CN_NUM_CHAR}+)(个)?\s*(GB|MB|KB|TB|GHz|MHz|kHz|Hz|fps|ms|nm|mm|cm|km|kg|℃|G|B|W|V)(?![A-Za-z0-9])",
        _ascii_unit,
        text,
    )

    # 8. Multi-character Chinese numbers (or quant context) before Chinese technical units:
    #    "十六毫秒" -> "16毫秒", "二十八层" -> "28层", "三十秒" -> "30秒", "三十二位" -> "32位"
    #    Single-char "一/两/三..." before "位/层/度/倍" is intentionally NOT touched to avoid idioms ("一位朋友", "一度", "一层意思").
    def _cn_unit(m: re.Match) -> str:
        raw_num, unit = m.group(1), m.group(2)
        val = parse_cn_int(raw_num)
        return f"{val}{unit}" if val is not None else m.group(0)

    text = re.sub(
        rf"(?<![零〇一二两三四五六七八九十百千万0-9])({_CN_NUM_CHAR}{{2,}})(毫秒|微秒|秒|分钟|小时|字节|比特|位|倍|层|核|帧|度)",
        _cn_unit,
        text,
    )
    # Single digit before unambiguous time/compute units (毫秒/微秒/字节/比特/帧)
    text = re.sub(
        r"(?<![零〇一二两三四五六七八九十百千万0-9])([一二两三四五六七八九十])(毫秒|微秒|字节|比特)",
        _cn_unit,
        text,
    )
    # Quantization bit-width context: "压到四位" / "量化成八位" -> "压到4位" / "量化成8位"
    text = re.sub(
        r"(压到|降到|量化成|量化为|转成|用)([二三四六八])位",
        lambda m: f"{m.group(1)}{_CN_DIGITS[m.group(2)]}位",
        text,
    )

    return text


def polish_text(text: str) -> str:
    """Run CJK punctuation normalization + conservative Chinese ITN."""
    if not text:
        return text
    text = normalize_cjk_punctuation(text)
    text = normalize_cn_itn(text)
    return text
