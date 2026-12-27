"""Mask payment-card data and secret codes in a subscriber message before anything else reads it.

answer() calls redact() once per turn, right after cap(), so the model context, the stored history, the turn log,
the reply cache and the UI trace only ever see the placeholders. The chat UI also masks before the message goes
to the practice service. redact() is idempotent: a placeholder holds no digit run any pattern would match.

Masked: card numbers (13-19 digits: Luhn-valid, written in groups of four, or next to the word "kart"), CVV/CVC,
PIN and PUK, one-time and SMS codes, passwords after "parol"/"şifrə"/"пароль", and the code of a scratch top-up
card after *101* or *131* (a bearer value: whoever reads it can spend it; the *101*...# structure stays visible).
Kept: amounts, GB, days, pack codes (NET-01), USSD codes (*100*3#), short numbers (2525, 7575, *1111), phone
numbers (the model must see a request about another number to refuse it), and a bare "kod" + digits.

Every pattern runs in linear time: gaps are bounded, no two quantifiers can match the same characters, and a
lookbehind makes a digit run start only once (tests/test_redact.py runs a 100 KB digit-heavy message).
"""
import re

CARD = "[kart nömrəsi gizlədildi]"
CVV = "[CVV gizlədildi]"
PIN = "[PIN gizlədildi]"
PASSWORD = "[şifrə gizlədildi]"


def code_placeholder(n: int) -> str:
    return f"[{n} rəqəmli kod gizlədildi]"


# Service short numbers from the knowledge base: an address, never a secret, even right after "şifrə" or "SMS kod".
SHORT_NUMBERS = {"1001", "1003", "1005", "1111", "2112", "2525", "5055", "6606", "6660", "7575", "9595"}

_TOPUP = re.compile(r"(\*1[03]1\*)(\s*)(\d(?:[ -]?\d){9,15})(?!\d)")
# 13-19 digits, optionally grouped by spaces or dashes; never inside a longer run, a USSD code or a +phone
_CARD = re.compile(r"(?<![\d+*#])\d(?:[ -]?\d){12,18}(?!\d)")
_GROUPED = re.compile(r"\d{4}(?:[ -]\d{4}){2,3}(?:[ -]\d{1,3})?")
_CARD_WORD = re.compile(r"kart|card|карт|visa|master|maestro", re.I)

# A keyword, at most 25 characters without digits, then the secret. (?![\d*#]) keeps longer runs and USSD codes
# out, _address() keeps short numbers and numbers with a case ending ("2525-ə", "1001 nömrəsinə") out.
_GAP = r"([^\d\n]{0,25}?)"
_SECRET = r"(?<![^\W\d])(\d{4,8})(?![\d*#])"  # a whole number, not the tail of "Abc1234"
_CVV = re.compile(r"(\b(?:cvv|cvc)2?\b)" + _GAP + r"(\d{3,4})(?![\d*#])", re.I)
_PIN = re.compile(r"(\bp[iİıI]n\b|\bпин\b|\bpuk\b|\bпук\b)" + _GAP + _SECRET, re.I)
_OTP = re.compile(
    r"(\bsms(?:[\s-]+\w+){0,2}?[\s-]*kod\w*|\bsms[\s-]*şifr\w*|\bt[əe]sdiq(?:l[əe]m[əe])?\s+kod\w*|"
    r"\bbird[əe]f[əe]lik\s+(?:kod|şifr|sifr)\w*|\bdo[ğg]rulama\s+kod\w*|\byoxlama\s+kod\w*|\botp\b|"
    r"\b(?:sms|смс)[\s-]*код\w*|\bкод\w*\s+(?:из|с|в)\s+(?:sms|смс)\b|\bкод\w*\s+подтвержд\w*|"
    r"\bодноразов\w*\s+(?:код|пароль)\w*|\b(?:verification|confirmation|one[\s-]*time|security)\s+code\b)"
    + _GAP + _SECRET, re.I)
# Passwords: the word, then ":"/"=" and any token, or a token that mixes letters and digits ("parolum Abc12345").
# Digits alone after the word are a PIN. "Şifrəmi unutmuşam" or "3 dəfə səhv" has no such token and stays.
_PW_WORD = r"(\bşifr\w*|\bsifr\w*|\bparol\w*|\bпарол\w*|\bpassword\b|\bpasscode\b)"
_PW_DIGITS = re.compile(_PW_WORD + _GAP + _SECRET, re.I)
_PW_TOKEN = re.compile(_PW_WORD + r"(\s*[:=]\s*|\s+(?=[^\s\d]{0,63}\d)(?=\d{0,63}[^\W\d]))([^\s\[]{3,64})", re.I)
_MAYBE = re.compile(r"\d|parol|şifr|sifr|парол|password|passcode", re.I)


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _is_card(m: re.Match) -> bool:
    raw = m.group()
    digits = re.sub(r"\D", "", raw)
    if digits[0] == "0" or digits.startswith("994"):  # a phone number (local 0..., or with the country code)
        return False
    if len(digits) == 15 and not digits.startswith(("34", "37")):  # 15 digits: only Amex; an IMEI stays visible
        return False
    near_word = _CARD_WORD.search(m.string, max(0, m.start() - 40), m.start()) is not None
    return _GROUPED.fullmatch(raw) is not None or near_word or (digits[0] in "23456" and _luhn(digits))


def _address(m: re.Match, group: int) -> bool:
    """A short number, or a number with a case ending or "nömrə" after it, is where to send something."""
    after = m.string[m.end(group):m.end(group) + 12]
    return m.group(group) in SHORT_NUMBERS or re.match(r"\s*-\s*\w|\s+n[öo]mr|\s+номер", after, re.I) is not None


_PLACEHOLDER = re.compile(r"(\*1[03]1\*\s*)?\[(kart nömrəsi|CVV|PIN|şifrə|\d{1,2} rəqəmli kod) gizlədildi\]")
_KINDS = {"kart nömrəsi": "card", "CVV": "cvv", "PIN": "pin", "şifrə": "password"}


def kinds(text: str) -> list:
    """What the placeholders in a text hide: card, cvv, otp, password, pin, topup. Read from the text itself, so a
    message the chat UI already masked reports the same kinds in answer() (the turn log and the trace)."""
    return sorted({"topup" if m.group(1) else _KINDS.get(m.group(2), "otp") for m in _PLACEHOLDER.finditer(text)})


def redact(text: str):
    """(masked text, kinds(masked text))."""
    if not text or not _MAYBE.search(text):
        return text, kinds(text)
    def topup(m):
        return m.group(1) + m.group(2) + code_placeholder(len(re.sub(r"\D", "", m.group(3))))

    def card(m):
        if not _is_card(m):
            return m.group()
        return CARD

    def after_keyword(placeholder):
        def sub(m):
            if _address(m, 3):
                return m.group()
            return m.group(1) + m.group(2) + (placeholder(len(m.group(3))) if callable(placeholder) else placeholder)
        return sub

    def password(m):
        if m.group(3) in SHORT_NUMBERS:
            return m.group()
        return m.group(1) + m.group(2) + PASSWORD

    text = _TOPUP.sub(topup, text)
    text = _CARD.sub(card, text)
    text = _CVV.sub(after_keyword(CVV), text)
    text = _PIN.sub(after_keyword(PIN), text)
    text = _OTP.sub(after_keyword(code_placeholder), text)
    text = _PW_TOKEN.sub(password, text)  # before the digits rule: "parolum Abc12345" is one secret
    text = _PW_DIGITS.sub(after_keyword(PIN), text)
    return text, kinds(text)
