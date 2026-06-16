import re
from typing import Dict, List

# Phrase-level variants must be handled before punctuation/token splitting.
PHRASE_NORMALIZATION: Dict[str, str] = {
    r"\bm\s*sha\s*allah\b": "mashallah",
    r"\bmshaallah\b": "mashallah",
    r"\bmshallah\b": "mashallah",
    r"\bmasha\s*allah\b": "mashallah",
    r"\bmashaallah\b": "mashallah",
    r"\bmashallah\b": "mashallah",
    r"\bin\s*sha\s*allah\b": "inshallah",
    r"\binsha\s*allah\b": "inshallah",
    r"\binshaallah\b": "inshallah",
    r"\binshallah\b": "inshallah",
    r"\bal\s*hamdu\s*lillah\b": "alhamdulillah",
    r"\balhumdulillah\b": "alhamdulillah",
    r"\balhamdulillah\b": "alhamdulillah",
}

WORD_NORMALIZATION: Dict[str, str] = {
    # religious/common expressions
    "mshaallah": "mashallah", "mshallah": "mashallah", "mashaallah": "mashallah", "mashallah": "mashallah",
    "inshaallah": "inshallah", "inshallah": "inshallah", "alhumdulillah": "alhamdulillah",
    # common Roman Urdu spellings
    "boht": "bohat", "bht": "bohat", "bohot": "bohat", "bahat": "bohat", "buhat": "bohat",
    "achha": "acha", "achaa": "acha", "accha": "acha", "acha": "acha", "achi": "achi", "achy": "achy",
    "nhi": "nahi", "nai": "nahi", "nahin": "nahi", "ni": "nahi", "nae": "nahi",
    "hy": "hai", "ha": "hai", "hey": "hai", "h": "hai",
    "khrab": "kharab", "kharaab": "kharab", "khrb": "kharab",
    "pasnd": "pasand", "psand": "pasand", "pasand": "pasand",
    "behtreen": "behtareen", "behtareen": "behtareen", "bestt": "best",
    "recommendedd": "recommended", "recomend": "recommend", "recomended": "recommended",
    "sloww": "slow", "fastt": "fast", "servicee": "service", "productt": "product",
    "pyari": "pyari", "piyari": "pyari", "piari": "pyari",
    "zabardst": "zabardast", "zbrdst": "zabardast", "zabrdast": "zabardast",
    "bakwas": "bekar", "bekaar": "bekar", "bkwaas": "bekar",
}

STOPWORDS = {
    "ye", "yh", "y", "hai", "hein", "hun", "ho", "tha", "thi", "the", "ko", "ka", "ki", "ke",
    "se", "sy", "par", "per", "aur", "or", "to", "tu", "main", "mein", "me", "mai", "mujhe",
    "mje", "ap", "aap", "is", "iss", "us", "wo", "woh", "bhi", "bi", "hi", "hi", "tha", "hain"
}


def lowercase_text(text: str) -> str:
    return text.lower().strip()


def apply_phrase_normalization(text: str) -> str:
    output = text
    for pattern, replacement in PHRASE_NORMALIZATION.items():
        output = re.sub(pattern, replacement, output, flags=re.IGNORECASE)
    return output


def remove_punctuation(text: str) -> str:
    # Keep numbers and letters. Replace punctuation/symbols with spaces.
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_words(text: str) -> str:
    words = text.split()
    normalized = [WORD_NORMALIZATION.get(word, word) for word in words]
    return " ".join(normalized)


def remove_stopwords(text: str) -> str:
    return " ".join([w for w in text.split() if w not in STOPWORDS])


def preprocess_steps(text: str) -> List[dict]:
    raw = text.strip()
    step1 = lowercase_text(raw)
    step1b = apply_phrase_normalization(step1)
    step2 = remove_punctuation(step1b)
    step3 = normalize_words(step2)
    step4 = remove_stopwords(step3)
    return [
        {"step": 0, "title": "Raw Unfiltered Input", "text": raw},
        {"step": 1, "title": "Lowercase + Phrase Normalization", "text": step1b},
        {"step": 2, "title": "Punctuation & Special Character Removal", "text": step2},
        {"step": 3, "title": "Spelling Standardization", "text": step3},
        {"step": 4, "title": "Stopword Filtering & Final Output", "text": step4},
    ]


def preprocess_text(text: str) -> str:
    return preprocess_steps(text)[-1]["text"]
