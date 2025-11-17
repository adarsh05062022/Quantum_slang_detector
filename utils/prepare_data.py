import re
import unicodedata
import emoji
import contractions

def _demojize_with_spaces(text: str) -> str:
    # Turn emojis into textual tokens with spaces around so tokenizers treat them as separate tokens.
    # e.g. "😂" -> " face_with_tears_of_joy "
    return emoji.demojize(text, delimiters=(" ", " "))

def _normalize_unicode(text: str) -> str:
    # Normalize unicode forms (important for emojis, accents, fancy quotes)
    return unicodedata.normalize("NFKC", text)

def _fix_smart_quotes(text: str) -> str:
    # Replace common smart quotes / dashes with ASCII equivalents to avoid hidden chars
    return text.replace("\u2018", "'").replace("\u2019", "'") \
               .replace("\u201c", '"').replace("\u201d", '"') \
               .replace("\u2013", "-").replace("\u2014", "-")

def _strip_urls_mentions(text: str) -> str:
    # Remove URLs and mentions (@user). Keep hashtag text but drop '#'.
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("#", " ")  # keep the hashtag words
    return text

def _compress_repeated_punct(text: str, max_rep: int = 3) -> str:
    # If punctuation repeats more than max_rep, compress to max_rep (keeps emphasis)
    return re.sub(r'([!?.,;:])\1{'+str(max_rep)+',}', lambda m: m.group(1) * max_rep, text)

def _normalize_elongation(text: str, max_repeat: int = 3) -> str:
    # Compress long runs of the same letter but keep up to max_repeat to preserve style signal.
    # This handles ASCII letters (common in chats). Example: "sooooo" -> "sooo" if max_repeat=3
    return re.sub(r'([A-Za-z])\1{'+str(max_repeat)+',}', lambda m: m.group(1) * max_repeat, text)

def _fix_contractions_safe(text: str) -> str:
    try:
        return contractions.fix(text)
    except Exception:
        return text


def prepare_data(
    raw:str,
    lower: bool = False,
    do_demojize: bool = True,
    do_contractions: bool = True,
    do_slang_expand: bool = False,   # usually False for slang detection (we often want to detect the slang itself)
    max_punct_rep: int = 3,          # keep up to 3 repeated punctuation marks
    max_char_repeat: int = 2         # keep up to 2 repeated letters (so "soooo" -> "soo")
) -> str:
    
    text = raw if isinstance(raw, str) else str(raw)
    text = _normalize_unicode(text)
    text = _fix_smart_quotes(text)

        # demojize early so emojis become explicit tokens that we can preserve through later steps
    if do_demojize:
        text = _demojize_with_spaces(text)

        # Expand contractions (optional safe)
    if do_contractions:
        text = _fix_contractions_safe(text)


        # remove urls/mentions but keep hashtag words
    text = _strip_urls_mentions(text)

        # compress over-long repeated punctuation and normalize elongated chars
    text = _compress_repeated_punct(text, max_rep=max_punct_rep)
    text = _normalize_elongation(text, max_repeat=max_char_repeat)

        # collapse whitespace and trim
    text = re.sub(r'\s+', ' ', text).strip()

        # optionally lowercase at the end (your original option)
    if lower:
        text = text.lower()

    return text
    

   
    
        

    

    
    

    



