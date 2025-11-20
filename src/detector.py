import re
from typing import List, Dict, Any, Optional
from config import HOMOGRAPH_DICT

# Common Hindi suffixes for lightweight stemming (not a full lemmatizer).
_COMMON_SUFFIXES = [
    "ों", "ें", "ो", "ा", "ि", "ी", "ु", "ू", "े", "ँ", "ं", "ः", "ीं", "ां"
]# src/detector.py
import re
from typing import List, Dict, Any, Optional
from config import HOMOGRAPH_DICT

# Common Hindi suffixes for lightweight stemming (not a full lemmatizer).
_COMMON_SUFFIXES = [
    "ों", "ें", "ो", "ा", "ि", "ी", "ु", "ू", "े", "ँ", "ं", "ः", "ीं", "ां"
]

def _light_stem(word: str) -> str:
    for suf in _COMMON_SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 2:
            return word[:-len(suf)]
    return word

def _normalize_text(text: str) -> str:
    # Keep Devanagari (U+0900–U+097F), Latin letters/numbers, spaces and danda (।)
    cleaned = re.sub(r"[^\u0900-\u097F\u0964\u0965A-Za-z0-9\s]", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned

class HomographDetector:
    def __init__(self, knowledge_base: Optional[Dict[str, Any]] = None):
        self.knowledge_base = knowledge_base or HOMOGRAPH_DICT or {}
        # Sort keys by number of tokens (longer first) to match multi-word keys first
        self._keys_sorted = sorted(self.knowledge_base.keys(), key=lambda k: len(k.split()), reverse=True)

    def _match_keys_in_text(self, text: str) -> List[Dict[str, Any]]:
        matches = []
        norm_text = _normalize_text(text)
        for key in self._keys_sorted:
            if not key:
                continue
            norm_key = _normalize_text(key)
            # match as standalone phrase using lookarounds to approximate word boundaries
            pattern = r"(?<!\S)" + re.escape(norm_key) + r"(?!\S)"
            for m in re.finditer(pattern, norm_text):
                matches.append({
                    "key": key,
                    "start": m.start(),
                    "end": m.end(),
                    "matched_text": norm_text[m.start():m.end()]
                })
        return matches

    def _score_senses(self, senses: List[Dict[str, Any]], context_tokens: List[str]) -> List[Dict[str, Any]]:
        scored = []
        ctx_set = set(context_tokens)
        stemmed_ctx = {_light_stem(t) for t in ctx_set}
        for s in senses:
            keywords = s.get("keywords", [])
            score = 0
            for kw in keywords:
                kw_norm_tokens = _normalize_text(kw).split()
                for kt in kw_norm_tokens:
                    if _light_stem(kt) in stemmed_ctx:
                        score += 1
            entry = dict(s)
            entry["score"] = score
            scored.append(entry)
        scored.sort(key=lambda x: x.get("score", 0), reverse=True)
        return scored

    def scan(self, sentence: str) -> List[Dict[str, Any]]:
        if not sentence or not sentence.strip():
            return []

        norm_sentence = _normalize_text(sentence)
        tokens = norm_sentence.split()

        raw_matches = self._match_keys_in_text(sentence)
        results = []
        for m in raw_matches:
            key = m["key"]
            kb_entry = self.knowledge_base.get(key, [])
            senses = []
            for s in kb_entry:
                if isinstance(s, str):
                    senses.append({"sense": s, "gloss": s, "keywords": []})
                elif isinstance(s, dict):
                    senses.append(dict(s))
                else:
                    senses.append({"sense": str(s), "gloss": str(s), "keywords": []})

            if any(s.get("keywords") for s in senses):
                candidates = self._score_senses(senses, tokens)
            else:
                candidates = [dict(s, score=0) for s in senses]

            best = candidates[0] if candidates else None

            results.append({
                "key": key,
                "matched_text": m["matched_text"],
                "start": m["start"],
                "end": m["end"],
                "candidates": candidates,
                "best_sense": best
            })

        return results

# quick manual test when run directly
if __name__ == "__main__":
    example_kb = {
        "कल": [
            {"sense": "yesterday", "gloss": "the day before today", "keywords": ["बीता", "गया"]},
            {"sense": "tomorrow", "gloss": "the day after today", "keywords": ["आएगा", "सुबह"]},
        ],
        "बैंक": [
            {"sense": "financial", "keywords": ["पैसा", "खाता"]},
            {"sense": "riverbank", "keywords": ["नदी", "किनारा"]}
        ]
    }
    det = HomographDetector(knowledge_base=example_kb)
    tests = [
        "कल मैं स्कूल गया।",
        "कल का मौसम अच्छा था।",
        "अधिकांश लोग बैंक में पैसा रखते हैं।"
    ]
    for t in tests:
        out = det.scan(t)
        print(f"\nSentence: {t}")
        if not out:
            print("  No homographs found.")
        else:
            for item in out:
                print(f"  Found: {item['matched_text']} (key={item['key']})")
                if item['best_sense']:
                    print(f"    Best sense: {item['best_sense']['sense']} (score={item['best_sense'].get('score',0)})")
                print(f"    Candidates: {[ (c['sense'], c.get('score',0)) for c in item['candidates'] ]}")


def _light_stem(word: str) -> str:
    """
    Remove a single common suffix if present.
    This is a conservative, heuristic stemmer to match simple inflections.
    """
    for suf in _COMMON_SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 2:
            return word[: -len(suf)]
    return word

def _normalize_text(text: str) -> str:
    """
    Keep only Devanagari block characters, Latin letters/digits and spaces.
    Remove punctuation (including ASCII punctuation) while keeping danda (।).
    Also collapse multiple spaces.
    """
    # Keep Devanagari (U+0900–U+097F), Latin letters/numbers, spaces and danda (U+0964 / U+0965)
    cleaned = re.sub(r"[^\u0900-\u097F\u0964\u0965A-Za-z0-9\s]", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned

class HomographDetector:
    def __init__(self, knowledge_base: Optional[Dict[str, Any]] = None):
        """
        knowledge_base expected format (example):
        {
          "कल": [
             {"sense": "yesterday", "gloss": "past day", "keywords": ["बीता","गया","कल ही"]},
             {"sense": "tomorrow",  "gloss": "next day", "keywords": ["आएगा","आना","कल सबेर"]}
          ],
          "बैंक": [
             {"sense": "financial institution", "gloss": "...", "keywords": ["पैसा","ऋण","खाता"]},
             {"sense": "river bank", "gloss": "...", "keywords": ["नदी","किनारा","रबर"]}
          ],
          "राम ने": [ ... ]  # multi-word key example
        }
        If not provided, uses HOMOGRAPH_DICT from config.
        """
        self.knowledge_base = knowledge_base or HOMOGRAPH_DICT or {}
        # Pre-sort keys by length (longer first) so multi-word keys match before substrings
        self._keys_sorted = sorted(self.knowledge_base.keys(), key=lambda k: len(k.split()), reverse=True)

    def _match_keys_in_text(self, text: str) -> List[Dict[str, Any]]:
        """
        Find all occurrences of KB keys in text. Returns list of dicts:
        { "key": key, "start": start_idx, "end": end_idx, "matched_text": matched_text }
        """
        matches = []
        # use normalized text for matching (but keep original indices via searching on normalized string)
        norm_text = _normalize_text(text)
        for key in self._keys_sorted:
            if not key:
                continue
            # Normalize key similar to text (do not strip diacritics here)
            norm_key = _normalize_text(key)
            # Use word boundary like matching: ensure standalone or phrase match
            # Using lookarounds to simulate \b for unicode-aware behaviour
            pattern = r"(?<!\S)" + re.escape(norm_key) + r"(?!\S)"
            for m in re.finditer(pattern, norm_text):
                matches.append({
                    "key": key,
                    "start": m.start(),
                    "end": m.end(),
                    "matched_text": norm_text[m.start():m.end()]
                })
        return matches

    def _score_senses(self, senses: List[Dict[str, Any]], context_tokens: List[str]) -> List[Dict[str, Any]]:
        """
        If senses carry 'keywords' (list of strings), compute a simple match score
        = count of matched keywords in context_tokens. Returns senses with added 'score'.
        """
        scored = []
        ctx_set = set(context_tokens)
        for s in senses:
            keywords = s.get("keywords", [])
            # use light-stem matching on both sides for robustness
            score = 0
            for kw in keywords:
                kw_tokens = _normalize_text(kw).split()
                for kt in kw_tokens:
                    if _light_stem(kt) in { _light_stem(t) for t in ctx_set }:
                        score += 1
            entry = dict(s)  # copy
            entry["score"] = score
            scored.append(entry)
        # sort descending by score
        scored.sort(key=lambda x: x.get("score", 0), reverse=True)
        return scored

    def scan(self, sentence: str) -> List[Dict[str, Any]]:
        """
        Scan the sentence and return a list of found homographs with sense candidates and optional best guess.
        Each found entry:
        {
          "key": "कल",
          "matched_text": "कल",
          "start": 5,
          "end": 8,
          "candidates": [ {"sense": "...", "gloss": "...", "keywords": [...], "score": N}, ... ],
          "best_sense": { ... } or None
        }
        """
        if not sentence or not sentence.strip():
            return []

        norm_sentence = _normalize_text(sentence)
        tokens = norm_sentence.split()
        # Also create stemmed token list for lightweight matching
        stemmed_tokens = [_light_stem(t) for t in tokens]

        raw_matches = self._match_keys_in_text(sentence)
        results = []
        for m in raw_matches:
            key = m["key"]
            kb_entry = self.knowledge_base.get(key, [])
            # If KB entry is simple list of strings, convert to dict structure
            senses = []
            for s in kb_entry:
                if isinstance(s, str):
                    senses.append({"sense": s, "gloss": s, "keywords": []})
                elif isinstance(s, dict):
                    senses.append(dict(s))
                else:
                    # unknown entry type, stringify
                    senses.append({"sense": str(s), "gloss": str(s), "keywords": []})

            # Score senses if keywords are present
            candidates = self._score_senses(senses, tokens) if any(s.get("keywords") for s in senses) else [
                dict(s, score=0) for s in senses
            ]

            best = candidates[0] if candidates else None

            results.append({
                "key": key,
                "matched_text": m["matched_text"],
                "start": m["start"],
                "end": m["end"],
                "candidates": candidates,
                "best_sense": best
            })

        return results


# -------------------------
# Quick usage example
# -------------------------
if __name__ == "__main__":
    # Example tiny KB if not using config
    example_kb = {
        "कल": [
            {"sense": "yesterday", "gloss": "the day before today", "keywords": ["बीता", "गया", "कल ही"]},
            {"sense": "tomorrow", "gloss": "the day after today", "keywords": ["आएगा", "आना", "कल सुबह"]}
        ],
        "बैंक": [
            {"sense": "financial", "gloss": "financial institution", "keywords": ["पैसा", "खाता", "ऋण"]},
            {"sense": "riverbank", "gloss": "edge of a river", "keywords": ["नदी", "किनारा", "जल"]}
        ],
        "राम ने": [
            {"sense": "proper noun + ergative", "gloss": "subject phrase", "keywords": []}
        ]
    }

    det = HomographDetector(knowledge_base=example_kb)
    tests = [
        "कल मैं स्कूल गया।",
        "कल का मौसम अच्छा था।",
        "अधिकांश लोग बैंक में पैसा रखते हैं।",
        "मैंने एक नया खेल खेला।",
        "राम ने सेब खाया।"
    ]

    for t in tests:
        out = det.scan(t)
        print(f"\nSentence: {t}")
        if not out:
            print("  No homographs found.")
        else:
            for item in out:
                print(f"  Found: {item['matched_text']} (key={item['key']})")
                if item['best_sense']:
                    print(f"    Best sense: {item['best_sense']['sense']} (score={item['best_sense'].get('score',0)})")
                print(f"    Candidates: {[ (c['sense'], c.get('score',0)) for c in item['candidates'] ]}")
