"""Text normalisation and light-weight surface-feature helpers."""
import re
import unicodedata

_WS = re.compile(r"\s+")
_NONWORD = re.compile(r"[\W_]+", re.UNICODE)


def normalise(text: str) -> str:
    """NFC + whitespace collapse (original casing and punctuation kept)."""
    return _WS.sub(" ", unicodedata.normalize("NFC", text)).strip()


def norm_key(text: str) -> str:
    """Aggressive key for duplicate / leak matching: NFKC, casefold, alnum only."""
    t = unicodedata.normalize("NFKC", text).casefold()
    return _NONWORD.sub(" ", t).strip()


def prefix_key(text: str, n: int = 150) -> str:
    return norm_key(text)[:n]


def n_words(text: str) -> int:
    return len(text.split())


_MD = re.compile(r"(\*\*|__|^\s{0,3}#{1,6}\s|^\s*[-*+•]\s+\S|^\s*\d+[.)]\s+\S|```|\[[^\]]+\]\([^)]+\))", re.M)
_REFUSAL = re.compile(
    r"^(i['’]m sorry|i am sorry|sorry,|i can['’]?t (help|assist|comply|fulfil)|i cannot (help|assist|comply|fulfil|write|provide)"
    r"|i['’]m unable to|i am unable to|i won['’]t be able|as an ai\b|i apologi[sz]e)", re.I)
_REFUSAL_ANY = re.compile(r"\b(as an ai language model|i (can|could)(n['’]t| not) (help|assist) with that)\b", re.I)


def has_markdown(raw: str) -> bool:
    return bool(_MD.search(raw))


def is_refusal(raw: str) -> bool:
    s = raw.strip()
    return bool(_REFUSAL.match(s) or _REFUSAL_ANY.search(s[:300]))


def has_line_break(raw: str) -> bool:
    return "\n" in raw or "\r" in raw


EM_DASH = "—"
