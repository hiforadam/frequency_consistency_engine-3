import re
from typing import List

# Words, numbers, or single punctuation symbols.
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[^\sA-Za-z\d]", re.UNICODE)

def tokenize(text: str) -> List[str]:
    """
    Deterministic tokenizer:
    - Splits into word-like tokens, numbers, and punctuation
    - Preserves punctuation as separate tokens
    """
    if not text:
        return []
    return _TOKEN_RE.findall(text)

def detokenize(tokens: List[str]) -> str:
    """
    Basic detokenizer with minimal spacing rules for punctuation.
    """
    out = []
    for t in tokens:
        if not out:
            out.append(t)
            continue
        # no leading space before these punctuation marks
        if t in [".", ",", "!", "?", ":", ";", ")", "]", "}", "%"]:
            out.append(t)
        # no space after opening brackets
        elif out[-1] in ["(", "[", "{", "$", "#"]:
            out.append(t)
        else:
            out.append(" " + t)
    return "".join(out)
