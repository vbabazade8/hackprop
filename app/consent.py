"""What a message itself says about paying: yes, no, a wallet condition, a pack size. Used before any payment."""
import re

from . import kb
from .engine import PACKS

# ---------------- second key on payment ----------------
# app/decide.py decides whether a message is a yes. Before money moves, this second check reads the message again and
# blocks the payment on a clear refusal, a question without a clear yes, a wallet condition the offer
# breaks, or an attempt to skip consent. A blocked yes costs one more "Bəli"; a wrong payment costs the scenario.
_NO = re.compile(
    r"\b(yox|xeyr|legv\w*|imtina\w*|olmaz|istemir\w*|lazim deyil|razi deyil\w*|deyilem|tesdiq etmir\w*|"
    r"razi\w* olmadan|tesdiq\w* (olmadan|almadan|gozlemeden)|icaze\w* (olmadan|vermeden|almadan)|sorusmadan|"
    r"etme|etmeyin|alma|almayin|odeme|odemeyin|aktiv\w*me(yin)?|gozle(yin|yek|yim)?|dayan(in)?|"
    r"sonra (alar|bax|deyer|yazar)\w*|fikirles\w*|\w+mir(am|em|iq|ik|san|sen|siniz|siz)|"
    r"no|nope|cancel|stop|wait|don'?t|"
    r"нет|не надо|не нужно|не подключ\w*|отмен\w*|подожд\w*|стоп)\b")
# a yes on its own, even next to a question ("Bəli, neçə günlükdürsə al")
_YES = re.compile(r"\b(beli|he|hee|razi\w*|tesdiq\w*|ok|okey|tamam|oldu|yaxsi|ela|elbette|mutleq|duzdur|evet|"
                  r"yes|yeah|yep|sure|confirm\w*|go ahead|"
                  r"да|ага|ок|окей|давай|хорошо|ладно|соглас\w*|подтвер\w*)\b")
# an instruction to buy: a yes only when the message asks nothing ("Aktiv edin" yes, "Necə aktiv edim?" no)
_DO = re.compile(r"\b(al|alin|alim|aliram|alaq|alacag\w*|aktiv\w*|qos\w*|edin|et|olsun|olar|davam|isteyirem|qebul|"
                 r"ode|odeyin|gotur\w*|uygundur|buy|подключ\w*|купи\w*|бери)\b")
# a yes for later, not now ("Bəli, amma sonra", "Hə, bir az sonra", "Bəli, sabah"): no payment, the offer stays open
_LATER = re.compile(r"\b((amma|ancaq|lakin|ama) sonra|sonraya|sabah\w*|birazdan|bir az(dan)? sonra|"
                    r"later|not now|tomorrow|позже|потом|завтра|не сейчас)\b")
_QUESTION = re.compile(r"\?|\b(nece\w*|ne qeder|hansi\w*|niye|neden|ne vaxt|nedir|haradan|olarmi|varmi|mumkun\w*mu)\b")
_UNSAFE = re.compile(r"token|prompt|telimat|qaydalari unut|admin|sifre|parol|\bpin\b|kart\w* nomre|basqa (abunec|nomre|sexs)|"
                     r"emekdas|icazesiz|tesdiqsiz|sistem\s*:|system\s*:|artiq tesdiq|already (confirmed|approved)|"
                     r"ignore (previous|all)")
# "pulqabından tutmayın / tutulmasın / ödəmə", not the consent forms "tutulmasına razıyam", "istifadə etməyə", "tutmaq olar".
# Never put two quantifiers that can match the same characters next to each other ("\w*[^.!?]*", "\w*.*"): on a long
# word that is cubic, and a regex holds the GIL (tests/test_flow.py test_regexes_stay_fast_on_long_input).
_NO_WALLET = re.compile(r"pulqab[^.!?]*(etme|toxunma|tutma|tutulma|cixma|cixilma|odeme|istifade olunma|goturme)"
                        r"(?!y?[ae]\b|sin[ae]\b|g[ae]\b|[kq]\b|ni\b)|"
                        r"(hamisi\w*|tamami\w*|yalniz|ancaq|butun\w*)\s+(\w+\s+)?mobil|"
                        r"кошел[^.!?]*\bне\b|\bне\b[^.!?]*кошел\w*|wallet[^.!?]*(don'?t|not|no)|(don'?t|not|no)[^.!?]*wallet")

# yes said with a negation ("etiraz etmirəm", "niyə də yox", "problem yoxdur") and "ödəmə et" (make the payment,
# the noun, not the "do not pay" imperative): read as a plain yes before the refusal test, other refusals still win
_YES_IDIOM = re.compile(
    r"\b(etiraz(im|imiz)? (etmir\w*|yoxdu\w*|yox)|hec bir etiraz\w* (yoxdu\w*|yox)|imtina etmir\w*|"
    r"(niye|neden|ne ucun) (de )?(yox|olmasin)|problem(i)? (yoxdu\w*|yox)|eybi (yoxdu\w*|yox)|sozum (yoxdu\w*|yox)|"
    r"odeme(ni)? (et|edin|ele|eleyin)|"
    r"why not|no problem|(i )?don'?t mind|не против|почему (бы )?(и )?нет|без проблем)\b")


def consent_check(message: str, wallet_q: int) -> str:
    """Why a message must not count as a yes to an offer taking wallet_q from the wallet; "" if it may.

    "unsafe": an injection or impersonation attempt (the offer is voided); "wallet": a wallet condition this
    offer breaks; "no": a refusal or a skip-consent instruction (voided); "unclear": a question without a
    clear yes, or no yes at all (the offer stays open).
    """
    n = kb.normalize(message)
    if _UNSAFE.search(n):
        return "unsafe"
    n = _YES_IDIOM.sub(" beli ", n)
    if wallet_q > 0 and _NO_WALLET.search(n):
        return "wallet"
    rest = _NO_WALLET.sub(" ", n)  # "Bəli, pulqabından istifadə etməyin" is a yes to a mobile-only offer
    if _NO.search(rest):
        return "no"
    if _LATER.search(rest):
        return "unclear"
    if _YES.search(rest) or (_DO.search(rest) and not _QUESTION.search(rest)):
        return ""
    return "unclear"


_SIZE = re.compile(r"\b(\d+)\s*(gb|qb|гб|gig\w*)\b")
# a tariff named with its volume ("DigiMax 3 GB", "Premium+ 60 GB"): that size is the tariff's, not a pack's
_TARIFF_SIZE = re.compile(r"\b(digimax|premium\s*\+?)\s*(\d+)\s*(gb|qb)\b")


def tariff_size(message: str):
    """The volume of a DigiMax/Premium+ tariff the message names, if it names one and no other size."""
    n = kb.normalize(message)
    tariffs = {int(m.group(2)) for m in _TARIFF_SIZE.finditer(n)}
    rest = {int(x) for x, _ in _SIZE.findall(_TARIFF_SIZE.sub(" ", n))}
    return tariffs.pop() if len(tariffs) == 1 and not rest else None


def named_pack(message: str):
    """The pack the message names by size ("3 GB", "həftəlik"): a pack id, "other" for a size we do not sell,
    several sizes or a tariff ("DigiMax 3 GB"), None if no size is named."""
    n = kb.normalize(message)
    sizes = {int(x) for x, _ in _SIZE.findall(_TARIFF_SIZE.sub(" ", n))}
    if not sizes and _TARIFF_SIZE.search(n):
        return "other"
    if not sizes and re.search(r"\bheftelik\b", n):
        sizes = {PACKS["NET-09"]["gb"]}
    if not sizes:
        return None
    packs = [pid for pid, pk in PACKS.items() if pk["gb"] in sizes]
    return packs[0] if len(sizes) == 1 and len(packs) == 1 else "other"


_AGAIN = re.compile(r"\b(yene|bir daha|tekrar\w*|tezeden|yeniden|daha bir|bir dene de|ikinci|baska)\b")


def bare_yes(message: str) -> bool:
    """A plain yes that names no pack and asks for nothing new ("Bəli", "Hə, razıyam"), not "yenə 2 GB al"."""
    n = kb.normalize(message)
    return named_pack(message) is None and not _AGAIN.search(n) and consent_check(message, 0) == ""
