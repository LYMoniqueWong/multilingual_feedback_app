import regex as re
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple, Any, Dict
from functools import lru_cache

# Text language detection (EN vs ZH) using lingua
from lingua import Language, LanguageDetectorBuilder

# Audio transcription
from faster_whisper import WhisperModel


# ----------------------------
# Config / heuristics
# ----------------------------
CANTONESE_MARKERS = set(list("佢唔咩喺冇嘅嗰啲嘢俾畀啱喇噉咗啦喎嚟"))
EN_FILLERS = {"um", "uh", "erm", "like", "you know"}
ZH_FILLERS = {"那个", "那個", "呃", "嗯", "啊", "呢", "呀", "喔", "哦"}  

SUPPORTED_LANGS = [Language.ENGLISH, Language.CHINESE]
detector = LanguageDetectorBuilder.from_languages(*SUPPORTED_LANGS).build()


@dataclass
class Segment:
    start: Optional[float]  # seconds (None for text mode)
    end: Optional[float]
    text: str
    lang: str               # "EN" or "ZH"
    zh_variant: Optional[str] = None  # "Cantonese-ish" / "Mandarin-ish" / None

PUNCT_ONLY_RE = re.compile(r"^[\p{P}\p{S}\s]+$")

def is_punct_only(s: str) -> bool:
    return bool(PUNCT_ONLY_RE.match(s.strip()))

def trim_edge_punct(s: str) -> str:
    # Remove punctuation/symbols/spaces at the edges only
    return re.sub(r"^[\p{P}\p{S}\s]+|[\p{P}\p{S}\s]+$", "", s).strip()


def split_into_sentences(text: str) -> List[str]:
    # Split on English + Chinese punctuation
    parts = re.split(r"(?<=[\.\!\?\。\！\？\n])\s+", text.strip())
    # Filter empties
    return [p.strip() for p in parts if p and p.strip()]


def detect_en_or_zh(text: str) -> str:
    # lingua returns None if too short/uncertain
    lang = detector.detect_language_of(text)
    if lang == Language.CHINESE:
        return "ZH"
    # default to EN for uncertain in MVP
    return "EN"

def split_mixed_zh_en(text: str) -> List[str]:
    """
    Split Chinese segment further if it contains English words.
    """
    # Split around English word sequences
    parts = re.split(r"(\b[A-Za-z']+\b(?:\s+\b[A-Za-z']+\b)*)", text)
    return [p.strip() for p in parts if p and p.strip()]


def guess_cantoneseish(zh_text: str) -> str:
    # Simple, explainable heuristic:
    # if contains Cantonese-specific markers -> Cantonese-ish, else Mandarin-ish
    hits = sum(1 for ch in zh_text if ch in CANTONESE_MARKERS)
    return "Cantonese-ish" if hits >= 1 else "Mandarin-ish"


def code_switches(langs: List[str]) -> List[Tuple[int, str, str]]:
    """
    Returns list of (index, from_lang, to_lang) where a switch occurs between item i-1 and i
    """
    switches = []
    for i in range(1, len(langs)):
        if langs[i] != langs[i-1]:
            switches.append((i, langs[i-1], langs[i]))
    return switches


def count_fillers(text: str, lang: str) -> int:
    if lang == "EN":
        tokens = re.findall(r"[A-Za-z']+", text.lower())
        return sum(1 for t in tokens if t in EN_FILLERS)
    else:
        # Count occurrences of common zh fillers as substrings
        return sum(text.count(f) for f in ZH_FILLERS)


def compute_fluency_metrics(segments: List[Segment]) -> dict:
    """
    For audio segments only (need timestamps).
    """
    times = [(s.start, s.end) for s in segments if s.start is not None and s.end is not None]
    if not times:
        return {}

    # Long pauses based on gap between end_i and start_{i+1}
    gaps = []
    for i in range(len(times) - 1):
        gap = max(0.0, times[i+1][0] - times[i][1])
        gaps.append(gap)

    long_pause_threshold = 0.6  # seconds (tweakable)
    long_pauses = [g for g in gaps if g >= long_pause_threshold]

    total_duration = times[-1][1] - times[0][0]
    total_duration = max(total_duration, 1e-6)

    # Speech rate: English words + Chinese characters
    all_text = " ".join([s.text for s in segments])
    en_words = re.findall(r"[A-Za-z']+", all_text)
    zh_chars = re.findall(r"\p{Han}", all_text)

    wpm = (len(en_words) / total_duration) * 60.0
    cpm = (len(zh_chars) / total_duration) * 60.0

    filler_total = sum(count_fillers(s.text, s.lang) for s in segments)

    return {
        "duration_sec": float(total_duration),
        "long_pause_count": int(len(long_pauses)),
        "avg_gap_sec": float(np.mean(gaps)) if gaps else 0.0,
        "english_wpm": float(wpm),
        "chinese_cpm": float(cpm),
        "filler_count": int(filler_total),
        "long_pause_threshold_sec": float(long_pause_threshold),
    }

def per_language_rates(segments: List[Segment]) -> dict:
    # Sum durations by language + count units
    dur = {"EN": 0.0, "ZH": 0.0}
    en_words = 0
    zh_chars = 0

    for s in segments:
        if s.start is None or s.end is None:
            continue

        d = max(0.0, s.end - s.start)
        dur[s.lang] = dur.get(s.lang, 0.0) + d

        if s.lang == "EN":
            en_words += len(re.findall(r"[A-Za-z']+", s.text))
        else:
            zh_chars += len(re.findall(r"\p{Han}", s.text))

    en_time = dur.get("EN", 0.0)
    zh_time = dur.get("ZH", 0.0)

    en_wpm_active = (en_words / max(en_time, 1e-6)) * 60.0 if en_time > 0 else 0.0
    zh_cpm_active = (zh_chars / max(zh_time, 1e-6)) * 60.0 if zh_time > 0 else 0.0

    return {
        "en_duration_sec": en_time,
        "zh_duration_sec": zh_time,
        "en_wpm_active": en_wpm_active,
        "zh_cpm_active": zh_cpm_active,
        "en_word_count": en_words,
        "zh_char_count": zh_chars,
    }

@lru_cache(maxsize=3)
def load_whisper(model_size: str):
    # CPU works; if you have GPU, we can switch device="cuda"
    return WhisperModel(model_size, device="cpu", compute_type="int8")

def transcribe_audio(file_bytes: bytes, model_size: str = "base"):
    model = load_whisper(model_size)
    # faster-whisper accepts a file path or file-like; easiest is temp file
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        tmp.write(file_bytes)
        tmp.flush()

        segments, info = model.transcribe(
            tmp.name,
            vad_filter=True,
            word_timestamps=False,  # keep simple for MVP
            initial_prompt="This audio contains English and Mandarin/Cantonese Chinese. Transcribe faithfully, including code-switching.",
        )

        out = []
        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            # Detect EN vs ZH from transcript segment
            lang = detect_en_or_zh(text)
            zh_variant = guess_cantoneseish(text) if lang == "ZH" else None
            out.append(Segment(start=float(seg.start), end=float(seg.end), text=text, lang=lang, zh_variant=zh_variant))
        return out, info

def analyze_text_payload(text: str) -> Dict[str, Any]:
    sentences = split_into_sentences(text)
    segments: List[Segment] = []

    for sent in sentences:
        lang = detect_en_or_zh(sent)
        subparts = split_mixed_zh_en(sent) if lang == "ZH" else [sent]

        for part in subparts:
            part = trim_edge_punct(part)
            if not part or is_punct_only(part):
                continue

            part_lang = detect_en_or_zh(part)
            zh_variant = guess_cantoneseish(part) if part_lang == "ZH" else None
            segments.append(Segment(start=None, end=None, text=part, lang=part_lang, zh_variant=zh_variant))

    langs = [s.lang for s in segments]
    switches = code_switches(langs)

    return {
        "mode": "text",
        "segments": [
            {"idx": i, "text": s.text, "lang": s.lang, "zh_variant": s.zh_variant}
            for i, s in enumerate(segments)
        ],
        "switches": [{"at_segment": idx, "from": a, "to": b} for idx, a, b in switches],
    }


def analyze_audio_bytes_payload(audio_bytes: bytes, model_size: str = "base") -> Dict[str, Any]:
    segs, info = transcribe_audio(audio_bytes, model_size=model_size)

    if not segs:
        return {"mode": "audio", "error": "No transcript segments detected."}

    langs = [s.lang for s in segs]
    switches = code_switches(langs)
    fluency = compute_fluency_metrics(segs)
    rates = per_language_rates(segs)

    return {
        "mode": "audio",
        "whisper_language": getattr(info, "language", "unknown"),
        "segments": [
            {
                "idx": i,
                "start": s.start,
                "end": s.end,
                "text": s.text,
                "lang": s.lang,
                "zh_variant": s.zh_variant,
            }
            for i, s in enumerate(segs)
        ],
        "switches": [
            {"at_segment": idx, "from": a, "to": b, "time_sec": segs[idx].start}
            for idx, a, b in switches
        ],
        "fluency": fluency,
        "active_rates": rates,
    }
