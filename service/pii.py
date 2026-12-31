"""Local redaction. Runs first, so identifiers are removed before any text leaves this process."""
import re

PATTERNS = [
    ("EMAIL", r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    ("CARD", r"\b(?:\d[ -]?){12,18}\d\b"),
    ("NIC", r"\b(?:\d{9}[VvXx]|(?:19|20)\d{10})\b"),
    ("SSN", r"\b\d{3}-\d{2}-\d{4}\b"),
    ("PHONE", r"(?<![\w$])(?:\+\d{1,3}[ -]?)?(?:\(\d{2,4}\)[ -]?|\d{2,4}[ -])\d{3}[ -]?\d{4}\b|\+\d{9,14}\b|\b0\d{9}\b"),
    ("ACCOUNT", r"\b\d{8,17}\b"),
]
# Names of other people, found by the words that introduce them ("an agent named ...", "my sister ...").
# Over-masking is the safe direction, so a few company names may be masked too.
COMMON = "The|This|That|These|There|Then|They|Them|She|He|Her|His|It|Its|In|On|At|And|But|We|My|Our|You|Your|Not|No|If|When|After|To|Please|Title"
WORD = rf"(?!(?:{COMMON})\b)[A-Z](?:[a-z]|['’][A-Z])[\w'’-]*"
INTRODUCED = re.compile(
    r"\b(?:(?i:named|name is|name was|i am|i'm|this is|spoke (?:to|with)|talked (?:to|with)|(?:mr|mrs|ms|miss|dr)\.?|agent|"
    r"representative|rep|manager|supervisor|officer|sister|brother|husband|wife|mother|father|son|daughter|"
    r"friend|colleague|neighbour|neighbor))\s+(" + WORD + r"(?:\s+" + WORD + r"){0,2})")
PLACEHOLDER = re.compile(r"\[[A-Z_]+\]")


def mask_introduced_names(text: str) -> str:
    """Mask each introduced name, then every later use of its parts ("Kavindi said ...")."""
    parts = {w for m in INTRODUCED.finditer(text) for w in m.group(1).split() if len(w) > 2}
    for w in sorted(parts, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(w)}(?!\w)", "[NAME]", text)
    return re.sub(r"\[NAME\](?:\s+\[NAME\])+", "[NAME]", text)


def redact(text: str, known: dict | None = None) -> str:
    """Mask pattern-based identifiers and the customer details already held on the case."""
    for label, value in (known or {}).items():
        if value and value.strip():
            words = r"\s+".join(re.escape(w) for w in value.split())
            text = re.sub(rf"(?<!\w){words}(?!\w)", f"[{label.upper()}]", text, flags=re.I)
            if label == "name":  # people also refer to themselves by first or last name only
                for part in (w for w in value.split() if len(w) > 2):
                    text = re.sub(rf"\b{re.escape(part)}\b", "[NAME]", text)
    for label, pattern in PATTERNS:
        text = re.sub(pattern, f"[{label}]", text)
    return mask_introduced_names(text)


def contains_pii(text: str) -> bool:
    return any(re.search(p, text) for _, p in PATTERNS)


def for_classifier(text: str) -> str:
    """The model was trained on CFPB text, where personal details appear as XXXX."""
    return PLACEHOLDER.sub("XXXX", text)
