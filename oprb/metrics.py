from collections import Counter
import unicodedata

from rapidfuzz.distance import Levenshtein


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def score(reference, prediction):
    ref, hyp = normalize(reference), normalize(prediction)
    if not ref:
        raise ValueError("Empty normalized ground truth")
    ref_words, hyp_words = ref.split(), hyp.split()
    char_edits = Levenshtein.distance(ref, hyp)
    word_edits = Levenshtein.distance(ref_words, hyp_words)
    match = sum((Counter(ref_words) & Counter(hyp_words)).values())
    return {
        "cer": char_edits / len(ref), "wer": word_edits / len(ref_words),
        "precision": match / len(hyp_words) if hyp_words else 0.0,
        "recall": match / len(ref_words), "f1": 2 * match / (len(ref_words) + len(hyp_words)),
        "char_edits": char_edits, "word_edits": word_edits, "ref_chars": len(ref),
        "ref_words": len(ref_words), "pred_words": len(hyp_words), "matched_words": match,
    }
