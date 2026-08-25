import json
import os
import re
import subprocess
import time
import unicodedata
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import cv2
from ollama import Client


# ============================================================
# PATHS
# ============================================================

ROOT       = Path(__file__).resolve().parent
PROCESSING = ROOT / "processing"

OCR_PYTHON = ROOT / ".venv_ocr"  / "Scripts" / "python.exe"
ASR_PYTHON = ROOT / ".venv_asr"  / "Scripts" / "python.exe"

OCR_WORKER = ROOT / "workers" / "ocr_worker.py"
ASR_WORKER = ROOT / "workers" / "asr_worker.py"

AUDIO_PATH     = PROCESSING / "audio.wav"
OCR_JSON       = PROCESSING / "ocr_results.json"
ASR_JSON       = PROCESSING / "asr_results.json"
HIGHLIGHT_JSON = PROCESSING / "highlight_plan.json"
OCR_LOG        = PROCESSING / "ocr_worker.log"
ASR_LOG        = PROCESSING / "asr_worker.log"
CLIPS_DIR      = PROCESSING / "clips"
REEL_OUTPUT    = PROCESSING / "highlight_reel.mp4"
ADAPTIVE_SCHEDULE_JSON = PROCESSING / "adaptive_schedule.json"



# OLLAMA

OLLAMA_URL = "http://127.0.0.1:11434"
LLM_MODEL  = "qwen3.5:27b-q4_K_M"

OLLAMA_TIMEOUT = 7200

llm_client = Client(
    host=OLLAMA_URL,
    timeout=OLLAMA_TIMEOUT,
)


# LLM CONFIGURATION

MAX_HIGHLIGHT_DURATION      = 180.0
TARGET_HIGHLIGHT_DURATION   = 150.0
MIN_HIGHLIGHT_DURATION      = 4.0
MAX_SINGLE_HIGHLIGHT_DURATION = 15.0


OCR_SAMPLE_EVERY_SECONDS = 4.0 

USE_ADAPTIVE_OCR_SAMPLING = True

ADAPTIVE_DENSE_FPS = 0.15      
ADAPTIVE_SPARSE_FPS = 0.08     
ADAPTIVE_SCENE_WINDOW = 2.0   

LLM_CONTEXT    = 131072  # 128K tokens
LLM_MAX_OUTPUT = 8192    # Allow longer, more detailed responses

LLM_TEMPERATURE = 0.0
LLM_TOP_P       = 0.8

OLLAMA_KEEP_ALIVE = "10m"


CONTEXT_WARN_FRACTION = 0.70

CHARS_PER_TOKEN = 3.5


def log(message):
    print(f"[INFO] {message}", flush=True)

def ok(message):
    print(f"[OK]   {message}", flush=True)

def warning(message):
    print(f"[WARN] {message}", flush=True)

def section(number, title):
    print("\n" + "=" * 70, flush=True)
    print(f"[{number}] {title}", flush=True)
    print("=" * 70, flush=True)


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / CHARS_PER_TOKEN))



def select_video():
    section(1, "SELECT VIDEO")

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    try:
        video_path = filedialog.askopenfilename(
            title="Select Advertisement Video",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.webm"),
                ("All files",   "*.*"),
            ],
        )
    finally:
        root.destroy()

    if not video_path:
        warning("No video selected.")
        return None

    video_path = Path(video_path).resolve()
    ok(f"Video selected: {video_path}")
    return video_path



def read_video_info(video_path):
    section(2, "READING VIDEO INFORMATION")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video:\n{video_path}")

    try:
        fps         = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()

    if fps <= 0:
        raise RuntimeError("Could not determine video FPS.")

    duration = frame_count / fps

    ok(f"Resolution : {width} x {height}")
    ok(f"FPS        : {fps:.2f}")
    ok(f"Frames     : {frame_count}")
    ok(f"Duration   : {duration:.2f}s")

    return {
        "fps":      fps,
        "frames":   frame_count,
        "width":    width,
        "height":   height,
        "duration": duration,
    }


# PROCESSING DIRECTORY (deleting old result)

def prepare_processing_directory():
    section(3, "PREPARING PROCESSING DIRECTORY")   

    PROCESSING.mkdir(parents=True, exist_ok=True)

    stale_files = [
        AUDIO_PATH,
        OCR_JSON,
        ASR_JSON,
        HIGHLIGHT_JSON,
        OCR_LOG,
        ASR_LOG,
        REEL_OUTPUT,
    ]

    for path in stale_files:
        try:
            if path.exists():
                path.unlink()
                log(f"Removed old file: {path.name}")
        except OSError as exc:
            warning(f"Could not remove old file {path.name}: {exc}")


# AUDIO EXTRACTION

def extract_audio(video_path):
    section(4, "EXTRACTING AUDIO")

    PROCESSING.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(AUDIO_PATH),
    ]

    log("Extracting 16 kHz mono PCM WAV...")
    start = time.perf_counter()

    try:
        result = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        raise RuntimeError("FFmpeg was not found in PATH.")

    if result.returncode != 0:
        raise RuntimeError("FFmpeg failed:\n" + result.stderr[-2000:])

    elapsed = time.perf_counter() - start

    if not AUDIO_PATH.is_file():
        raise RuntimeError(
            "FFmpeg completed but the audio file was not created."
        )

    ok(f"Audio extracted: {AUDIO_PATH} ({elapsed:.2f}s)")


# ADAPTIVE OCR SAMPLING

def detect_scene_changes_simple(video_path: Path, video_info: dict) -> list:
  
    try:        
        cmd = [
            'ffprobe',
            '-show_entries', 'frame=pkt_pts_time',
            '-of', 'csv=p=0',
            '-f', 'lavfi',
            f'movie={video_path},select=gt(scene\\,0.4)'
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=60
        )
        
        if result.returncode != 0:
            warning("Scene detection failed, using uniform OCR sampling")
            return []
        
        timestamps = []
        for line in result.stdout.strip().split('\n'):
            if line:
                try:
                    timestamps.append(float(line))
                except ValueError:
                    continue
        
        ok(f"Detected {len(timestamps)} scene changes")
        return timestamps
        
    except Exception as e:
        warning(f"Scene detection error: {e}. Using uniform OCR sampling")
        return []


def generate_adaptive_ocr_schedule(
    video_info: dict,
    asr_segments: list,
    scene_changes: list
) -> list:

    duration = float(video_info["duration"])
    sample_times = set()
    
    speech_periods = []
    for seg in asr_segments:
        start = float(seg.get("start", 0))
        end = float(seg.get("end", 0))
        if end > start:
            speech_periods.append((start, end))
    
    for scene_time in scene_changes:
        for offset in [-2.0, -1.0, 0.0, 1.0, 2.0]:
            t = scene_time + offset
            if 0 <= t <= duration:
                sample_times.add(t)
    
    for start, end in speech_periods:
        t = start
        while t <= end:
            sample_times.add(t)
            t += 1.0 / ADAPTIVE_DENSE_FPS
    
    silence_periods = []
    if speech_periods:
        speech_periods.sort(key=lambda x: x[0])
        
        if speech_periods[0][0] > 0:
            silence_periods.append((0, speech_periods[0][0]))
        
        for i in range(len(speech_periods) - 1):
            gap_start = speech_periods[i][1]
            gap_end = speech_periods[i+1][0]
            if gap_end - gap_start > 2.0:
                silence_periods.append((gap_start, gap_end))
        
        if speech_periods[-1][1] < duration:
            silence_periods.append((speech_periods[-1][1], duration))
    else:
        silence_periods = [(0, duration)]
    
    for start, end in silence_periods:
        t = start
        while t <= end:
            sample_times.add(t)
            t += 1.0 / ADAPTIVE_SPARSE_FPS
    
    result = sorted([round(t, 2) for t in sample_times if 0 <= t <= duration])
    
    uniform_count = int(duration / OCR_SAMPLE_EVERY_SECONDS)
    if len(result) < uniform_count * 0.5:
        warning(f"Adaptive schedule has too few samples ({len(result)} < {uniform_count/2})")
        warning("Falling back to uniform sampling for safety")
        return []
    
    log(f"Adaptive OCR schedule: {len(result)} samples (uniform would be {uniform_count})")
    
    return result


def create_adaptive_ocr_schedule(video_path: Path, video_info: dict) -> bool:

    if not USE_ADAPTIVE_OCR_SAMPLING:
        log("Adaptive OCR sampling disabled, using uniform sampling")
        return False
    
    if not ASR_JSON.exists():
        log("ASR results not found, cannot use adaptive sampling yet")
        return False
    
    try:
        asr_data = load_json(ASR_JSON)
        asr_segments = asr_data if isinstance(asr_data, list) else asr_data.get("segments", [])
        
        if not asr_segments:
            log("No ASR segments found, using uniform sampling")
            return False
        
        scene_changes = detect_scene_changes_simple(video_path, video_info)
        
        sample_times = generate_adaptive_ocr_schedule(
            video_info=video_info,
            asr_segments=asr_segments,
            scene_changes=scene_changes
        )
        
        if not sample_times:
            log("Adaptive schedule generation failed, using uniform sampling")
            return False
        
        uniform_count = int(video_info["duration"] / OCR_SAMPLE_EVERY_SECONDS)
        reduction = 100 * (1 - len(sample_times) / uniform_count) if uniform_count > 0 else 0
        
        ok(f"Adaptive sampling: {len(sample_times)} frames (vs {uniform_count} uniform)")
        ok(f"Reduction: {reduction:.1f}% (negative = more samples at key moments)")
        
        PROCESSING.mkdir(parents=True, exist_ok=True)
        schedule_data = {
            "sample_times": sample_times,
            "count": len(sample_times),
            "uniform_count": uniform_count,
            "reduction_percent": round(reduction, 1),
            "parameters": {
                "dense_fps": ADAPTIVE_DENSE_FPS,
                "sparse_fps": ADAPTIVE_SPARSE_FPS,
                "scene_window": ADAPTIVE_SCENE_WINDOW
            }
        }
        
        with ADAPTIVE_SCHEDULE_JSON.open("w", encoding="utf-8") as f:
            json.dump(schedule_data, f, indent=2)
        
        ok(f"Adaptive schedule saved: {ADAPTIVE_SCHEDULE_JSON}")
        return True
        
    except Exception as e:
        warning(f"Adaptive sampling error: {e}")
        warning("Falling back to uniform sampling")
        return False

def check_ollama():
    import urllib.request
    import urllib.error

    section("0", "CHECKING OLLAMA")

    try:
        with urllib.request.urlopen(
            f"{OLLAMA_URL}/api/tags", timeout=5
        ) as resp:
            data = json.loads(resp.read().decode())
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(
            f"Ollama is not running at {OLLAMA_URL}.\n"
            f"Start it with:  ollama serve\n"
            f"Details: {exc}"
        )

    models = [m.get("name", "") for m in data.get("models", [])]
    if not any(LLM_MODEL in m for m in models):
        raise RuntimeError(
            f"Model '{LLM_MODEL}' not found in Ollama.\n"
            f"Pull it with:  ollama pull {LLM_MODEL}\n"
            f"Available models: {', '.join(models) or 'none'}"
        )

    ok(f"Ollama running at {OLLAMA_URL}")
    ok(f"Model ready: {LLM_MODEL}")


def check_architecture():
    section(5, "CHECKING ISOLATED RUNTIMES")

    required = (
        ("OCR Python", OCR_PYTHON),
        ("ASR Python", ASR_PYTHON),
        ("OCR worker", OCR_WORKER),
        ("ASR worker", ASR_WORKER),
    )

    missing = [
        f"{name}: {path}"
        for name, path in required
        if not path.is_file()
    ]

    if missing:
        raise RuntimeError(
            "Required architecture files are missing:\n"
            + "\n".join(missing)
            + "\n\nRun setup_windows.ps1 first."
        )

    ok(f"OCR runtime: {OCR_PYTHON}")
    ok(f"ASR runtime: {ASR_PYTHON}")
    ok("PaddleOCR and PyTorch remain isolated in separate processes.")



    section(5, "CHECKING ISOLATED RUNTIMES")

    required = (
        ("OCR Python", OCR_PYTHON),
        ("ASR Python", ASR_PYTHON),
        ("OCR worker", OCR_WORKER),
        ("ASR worker", ASR_WORKER),
    )

    missing = [
        f"{name}: {path}"
        for name, path in required
        if not path.is_file()
    ]

    if missing:
        raise RuntimeError(
            "Required architecture files are missing:\n"
            + "\n".join(missing)
            + "\n\nRun setup_windows.ps1 first."
        )

    ok(f"OCR runtime: {OCR_PYTHON}")
    ok(f"ASR runtime: {ASR_PYTHON}")
    ok("PaddleOCR and PyTorch remain isolated in separate processes.")



def _read_log_tail(path: Path, lines: int) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        return "\n".join(text.splitlines()[-lines:])
    except Exception:
        return "(log unavailable)"


def load_json(path):
    if not path.is_file():
        warning(f"JSON file not found: {path}")
        return []

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON file:\n{path}\n\n{exc}")
    except OSError as exc:
        raise RuntimeError(f"Could not read JSON file:\n{path}\n\n{exc}")




_MIN_ALNUM   = 8


def _is_noise_text(text: str) -> bool:
  
    if not text:
        return True
    alnum = sum(1 for c in text if c.isalnum())
    if alnum < _MIN_ALNUM:
        return True
    if all(
        unicodedata.category(c).startswith("P")
        or unicodedata.category(c).startswith("S")
        or c.isspace()
        for c in text
    ):
        return True
    return False


# OCR COMPRESSION

_FUZZY_OVERLAP_THRESHOLD = 0.70

_PAGE_DUMP_MIN_LEN = 200


_RE_NON_ALNUM = re.compile(r"[^a-z0-9]")

_RE_TOKENS = re.compile(r"[a-z0-9]+")

_RE_PRICE        = re.compile(r"(?:€\s*\d+[.,]\d{2}|\d+[.,]\d{2}\s*€)")
_RE_INSTALMENT   = re.compile(r"(\d+)\s*[x×]\s*(?:€\s*)?\d+[.,]\d{2}", re.IGNORECASE)
_RE_PRICE_FROM   = re.compile(r"ab\s+(?:€\s*)?\d+[.,]\d{2}", re.IGNORECASE)
_RE_DISCOUNT     = re.compile(r"(\d+\s*€\s*Rabatt[^.;]*)", re.IGNORECASE)
_RE_CODE         = re.compile(r"Code:\s*(\S+)", re.IGNORECASE)
_RE_ITEM_NUM     = re.compile(r"\b(\d{6})\b")
_RE_RATING       = re.compile(r"(\d[,.]?\d?)\s*/?\s*5|([★\*]{1,5})\s*(\d[,.]?\d?)", re.IGNORECASE)
_RE_REVIEWS      = re.compile(r"\(?\s*(\d[\d.,]*)\s*(?:Bewertungen?|Kunden?|Reviews?)\s*\)?", re.IGNORECASE)
_RE_URGENCY      = re.compile(
    r"(Nur\s+(?:noch\s+)?\d+\s*(?:Stück|verfügbar|left)|"
    r"Nur\s+heute|Heute\s+nur|Limited\s+(?:Edition|Offer|Angebot)|"
    r"Angebot\s+endet|Ausverkauft|Vergriffen|Letzte\s+Chance|"
    r"Jetzt\s+(?:bestellen|kaufen)|TV[- ]?Exklusiv|"
    r"Kostenlos(?:er)?\s+Versand)",
    re.IGNORECASE,
)
_RE_PRODUCT_NAME = re.compile(
    r"([A-ZÄÖÜ][A-ZÄÖÜa-zäöüß]+(?:\s+[A-ZÄÖÜ][A-ZÄÖÜa-zäöüß]+){1,5})"
)

# Used by parse_llm_json() to strip Qwen3 <think> blocks
_RE_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


# German filler words that carry zero advertising information.
_GERMAN_FILLERS = frozenset({
    "und", "ja", "also", "genau", "okay", "ok", "so", "äh", "mhm",
    "hmm", "ne", "nee", "doch", "mal", "halt", "eben", "eigentlich",
    "wirklich", "einfach", "richtig", "super", "gut", "schön",
    "gerne", "bitte", "danke",
})


def _is_filler_segment(text: str) -> bool:
    words = text.lower().split()
    if not words or len(words) > 4:
        return False
    return all(w.strip(".,!?;:") in _GERMAN_FILLERS for w in words)


def _alnum_lower(text: str) -> str:
    return _RE_NON_ALNUM.sub("", text.lower())


def _token_overlap(a: str, b: str) -> float:

    tokens_a = set(_RE_TOKENS.findall(a.lower()))
    tokens_b = set(_RE_TOKENS.findall(b.lower()))
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union        = tokens_a | tokens_b
    return len(intersection) / len(union)


def _extract_page_dump_fields(text: str) -> str:

    fields = {}

    price_match = _RE_PRICE.search(text)
    if price_match:
        fields["price"] = price_match.group(0).strip()

    instalment_match = _RE_INSTALMENT.search(text)
    if instalment_match:
        fields["instalment"] = instalment_match.group(0).strip()

    from_match = _RE_PRICE_FROM.search(text)
    if from_match:
        fields["price_from"] = from_match.group(0).strip()

    discount_match = _RE_DISCOUNT.search(text)
    if discount_match:
        fields["discount"] = discount_match.group(1).strip()

    code_match = _RE_CODE.search(text)
    if code_match:
        fields["promo_code"] = code_match.group(1).strip()

    urgency_match = _RE_URGENCY.search(text)
    if urgency_match:
        fields["urgency"] = urgency_match.group(0).strip()

    rating_match = _RE_RATING.search(text)
    if rating_match:
        score = rating_match.group(1) or rating_match.group(3)
        if score:
            fields["rating"] = score.strip()

    reviews_match = _RE_REVIEWS.search(text)
    if reviews_match:
        fields["reviews"] = reviews_match.group(1).strip()

    item_match = _RE_ITEM_NUM.search(text)
    if item_match:
        fields["item_number"] = item_match.group(1)

    search_text     = text
    last_breadcrumb = max(text.rfind("»"), text.rfind(">"))
    if last_breadcrumb != -1:
        search_text = text[last_breadcrumb + 1:]

    name_match = _RE_PRODUCT_NAME.search(search_text)
    if name_match:
        fields["product_name"] = name_match.group(1).strip()

    if fields:
        return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))

    return text[:300]


def compress_ocr_data(ocr_results):
   
    if isinstance(ocr_results, dict):
        results = ocr_results.get("results", [])
    elif isinstance(ocr_results, list):
        results = ocr_results
    else:
        return []

    if not isinstance(results, list):
        return []

    normalised = []
    for item in results:
        if not isinstance(item, dict):
            continue

        text = (
            item.get("text")
            or item.get("ocr")
            or item.get("content")
            or ""
        )
        text = " ".join(str(text).split()).strip()

        if not text or _is_noise_text(text):
            continue

        timestamp = item.get(
            "timestamp",
            item.get("time", item.get("start", 0)),
        )
        try:
            timestamp = float(timestamp)
        except (TypeError, ValueError):
            timestamp = 0.0

        end_time = item.get("end")
        try:
            end_time = float(end_time) if end_time is not None else None
        except (TypeError, ValueError):
            end_time = None

        # Use 1 decimal place for timestamps (saves ~15% vs 2 decimals)
        entry = {"time": round(timestamp, 1), "text": text}
        if end_time is not None and end_time > timestamp:
            entry["end"] = round(end_time, 1)

        normalised.append(entry)

    normalised.sort(key=lambda x: x["time"])

    compressed = []

    last_short_norm = None
    last_short_time = -999.0
    last_short_text = None
    short_entry_first_time = -999.0  

    last_page_fields_norm = None  
    last_page_seen_time   = -999.0 

    for item in normalised:
        text      = item["text"]
        timestamp = item["time"]

        if len(text) >= _PAGE_DUMP_MIN_LEN:
            fields      = _extract_page_dump_fields(text)
            fields_norm = _alnum_lower(fields)

            recently_seen = abs(timestamp - last_page_seen_time) < 60.0
            similar_fields = (
                last_page_fields_norm is not None
                and _token_overlap(fields_norm, last_page_fields_norm) >= _FUZZY_OVERLAP_THRESHOLD
            )

            last_page_seen_time = timestamp

            if recently_seen and similar_fields:
                continue

            compressed.append({"time": timestamp, "text": fields})
            last_page_fields_norm = fields_norm
            continue

        text_norm = _alnum_lower(text)

        if (
            text_norm == last_short_norm
            and abs(timestamp - last_short_time) < 4.0
        ):
            continue

        if (
            last_short_norm is not None
            and abs(timestamp - last_short_time) < 10.0
            and _token_overlap(text_norm, last_short_norm) >= _FUZZY_OVERLAP_THRESHOLD
        ):
            continue

        if (
            text_norm == last_short_norm
            and abs(timestamp - short_entry_first_time) < 30.0
        ):
            last_short_time = timestamp
            continue


        compressed.append({"time": timestamp, "text": text})
        
        # Reset tracking for new text
        if text_norm != last_short_norm:
            short_entry_first_time = timestamp
        
        last_short_norm = text_norm
        last_short_time = timestamp
        last_short_text = text

    return compressed


# ASR COMPRESSION

def compress_asr_data(asr_results):
   
    if isinstance(asr_results, dict):
        segments = asr_results.get("segments", [])
    else:
        segments = asr_results

    if not isinstance(segments, list):
        return []

    compressed = []

    for segment in segments:
        if not isinstance(segment, dict):
            continue

        text = str(segment.get("text", "")).strip()
        if not text:
            continue

        if _is_filler_segment(text):
            continue

     
        try:
            start = float(segment.get("start", 0))
            end   = float(segment.get("end",   0))
        except (TypeError, ValueError):
            continue

        if end <= start:
            continue

        duration = end - start
        word_count = len(text.split())

        if duration < 1.0 and word_count < 3:
            continue

        item = {
            "start": round(start, 1),
            "end":   round(end,   1),
            "text":  text,
        }

        language = segment.get("language")
        if language:
            item["language"] = language

        compressed.append(item)

    compressed.sort(key=lambda x: (x["start"], x["end"]))

  
    if len(compressed) > 1:
        merged = []
        current = compressed[0].copy()
        
        for next_seg in compressed[1:]:
            gap = next_seg["start"] - current["end"]

            should_merge = (
                gap < 0.3
                and not current["text"].rstrip().endswith((".", "!", "?", "。", "！", "？"))
                and current.get("language") == next_seg.get("language")
            )
            
            if should_merge:
                current["end"] = next_seg["end"]
                current["text"] = current["text"] + " " + next_seg["text"]
            else:
                merged.append(current)
                current = next_seg.copy()
        
        merged.append(current)
        compressed = merged


    languages = {s["language"] for s in compressed if "language" in s}
    if len(languages) <= 1:
        for s in compressed:
            s.pop("language", None)

    return compressed


# LLM PROMPT

def build_llm_prompt(ocr_results, asr_results, video_info):
    

    video_compact = {
        "fps": round(video_info.get("fps", 0), 1),
        "dur": round(video_info.get("duration", 0), 1),
        "w": video_info.get("width", 0),
        "h": video_info.get("height", 0),
    }
    video_json = json.dumps(video_compact, separators=(",", ":"))

    asr_rows = []
    for seg in asr_results:
        s    = round(float(seg.get("start", 0)), 1)
        e    = round(float(seg.get("end",   0)), 1)
        text = seg.get("text", "")
        asr_rows.append([s, e, text])
    asr_json = json.dumps(asr_rows, ensure_ascii=False, separators=(",", ":"))

    ocr_rows = []
    for evt in ocr_results:
        t    = round(float(evt.get("time", 0)), 1)
        text = evt.get("text", "")
        end  = evt.get("end")
        if end is not None:
            ocr_rows.append([t, round(float(end), 1), text])
        else:
            ocr_rows.append([t, text])
    ocr_json = json.dumps(ocr_rows, ensure_ascii=False, separators=(",", ":"))

    return f"""TV shopping highlight director. Live broadcast (QVC/HSE style). Presenter selling products — viewers buy by phone or online.

Input: ASR timestamps + OCR on-screen text + video metadata. You do NOT see the video.

TASK: Find the strongest moments that would make a viewer reach for the phone or website. Return a chronological highlight plan.

ASR SEGMENTS: Often fragmented. Many consecutive segments form ONE advertising thought. YOU decide which belong together. Use the START of the first relevant segment and END of the last. Never return one highlight per segment.

MERGE when segments share: same sentence, same product pitch, same price, same benefit, same promotion, same argument. Gap between segments is acceptable if the thought is continuous. Do NOT merge unrelated topics.

STANDALONE: Every highlight must work as a standalone clip. Never start with "und", "also", "weil", "because", "so" unless the needed context is inside the same highlight.

PRIORITY (conversion value):
1. Price reveal / offer mechanics (nur €14.99, halber Preis, 3x €9.99, TV-Exklusiv)
2. Discount / deal / promo announcement (50% Rabatt, gratis Versand, promo code)
3. Urgency / scarcity (nur noch 12 Stück, Angebot endet heute, Ausverkauft)
4. Product demonstration with clear benefit
5. Brand / product introduction
6. Product claims and benefits (material, comfort, quality)
7. Social proof (ratings, reviews, testimonials)
8. Call to action (phone, website, order)
9. Concluding information

SKIP: greetings, filler, conversation without commercial value, repeated info, generic transitions.

OCR: On-screen text (prices, promo codes, ratings, urgency banners). 3-element OCR rows [time, end, text] show overlay duration — longer = stronger signal. ASR + OCR covering the same moment = one highlight.

DURATION: Each highlight 4–15 s normally. One coherent sequence may exceed 15 s if splitting destroys the meaning. Total max 180 s, target ~150 s. Return less if less strong material exists.

TIMESTAMPS: Use only timestamps from supplied evidence. No invented timestamps. Chronological, non-overlapping. Use "priority" for importance not ordering.

OUTPUT: valid JSON only — no markdown, no explanation, no code fences.

{{"summary":"brief summary","target":150.0,"total":0.0,"highlights":[{{"s":30.4,"e":38.0,"dur":7.6,"pri":"critical","reason":"short explanation","ev":{{"asr":[[30.4,38.0,"excerpt"]],"ocr":[]}}}}]}}

Priority values: critical/high/medium/low. Evidence: 1 short phrase per ASR entry, max ~10 words. Never copy full sentences.

VERIFY before returning: highlights drive a purchase decision, filler removed, segments merged when appropriate, timestamps from evidence, chronological, non-overlapping, standalone, total ≤180 s, valid JSON.

VIDEO:{video_json}
ASR[[s,e,"text"]]:{asr_json}
OCR[[t,"text"]]or[[t,e,"text"]]:{ocr_json}"""


# ROBUST LLM JSON PARSER

def parse_llm_json(content):
    if not isinstance(content, str):
        raise RuntimeError("LLM response content is not text.")

    content = content.strip()

    if not content:
        raise RuntimeError("LLM returned an empty response.")

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    cleaned = content
    for prefix in ("```json", "```"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
            break
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    cleaned = _RE_THINK.sub("", cleaned).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end   = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            pass

    repaired = _repair_truncated_json(cleaned)
    if repaired:
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass

    raise RuntimeError(
        "LLM returned invalid JSON.\n\n"
        f"{content[:5000]}\n\n"
        "The response may be incomplete or malformed."
    )


def _repair_truncated_json(text: str) -> str:

    if not text or "{" not in text:
        return ""

    stack   = []
    in_str  = False
    escaped = False

    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack and stack[-1] == ch:
                stack.pop()

    if not stack:
        return ""

    suffix = ('"' if in_str else "") + "".join(reversed(stack))
    return text + suffix

# OLLAMA RESPONSE CONTENT

def extract_ollama_content(chunk) -> str:
    
    message = getattr(chunk, "message", None)
    if message is not None:
        content = getattr(message, "content", None)
        if content:
            return str(content)

    if isinstance(chunk, dict):
        msg = chunk.get("message", {})
        if isinstance(msg, dict):
            content = msg.get("content", "")
            if content:
                return str(content)

    return ""





def _call_llm_streaming(prompt: str, max_output: int) -> str:
    options = {
        "temperature": LLM_TEMPERATURE,
        "num_ctx":     LLM_CONTEXT,
        "num_predict": max_output,
        "top_p":       LLM_TOP_P,
    }

    response = llm_client.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert advertisement highlight-selection "
                    "system. Return valid JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        options=options,
        think=False,
        format="json",
        keep_alive=OLLAMA_KEEP_ALIVE,
        stream=True,
    )

    parts = []
    for chunk in response:
        text = extract_ollama_content(chunk)
        if text:
            parts.append(text)
            print(".", end="", flush=True)
    print("", flush=True)
    return "".join(parts).strip()


def _validate_highlights(highlights: list, duration_limit: float) -> list:

    valid = []
    for h in highlights:
        if not isinstance(h, dict):
            continue
        
        try:
            s = float(h.get("s") or h.get("start", 0))
            e = float(h.get("e") or h.get("end", 0))
        except (TypeError, ValueError):
            warning("Skipping highlight with invalid timestamps.")
            continue

        s = max(0.0, s)
        e = min(duration_limit, e)
        if e <= s:
            continue

        dur = e - s
        if dur < MIN_HIGHLIGHT_DURATION:
            warning(f"Skipping highlight shorter than {MIN_HIGHLIGHT_DURATION:.1f}s.")
            continue
        if dur > 30.0:
            warning(f"Highlight {s:.2f}s->{e:.2f}s too long ({dur:.1f}s). Trimming to 30 s.")
            e   = min(s + 30.0, duration_limit)
            dur = e - s

        h["start"]    = round(s,   3)
        h["end"]      = round(e,   3)
        h["duration"] = round(dur, 3)
        
        if "pri" in h and "priority" not in h:
            h["priority"] = h.pop("pri")
        
        if "ev" in h and "evidence" not in h:
            h["evidence"] = h.pop("ev")
            
        valid.append(h)

    valid.sort(key=lambda x: x["start"])
    return valid


def _remove_overlaps_and_cap(highlights: list) -> tuple:

    cleaned      = []
    previous_end = 0.0
    for h in highlights:
        s = float(h["start"])
        e = float(h["end"])
        if cleaned and s < previous_end:
            s = previous_end
            if e <= s:
                continue
            h["start"]    = round(s, 3)
            h["duration"] = round(e - s, 3)
        cleaned.append(h)
        previous_end = e

    final         = []
    total_duration = 0.0
    for h in cleaned:
        clip_dur  = float(h["duration"])
        remaining = MAX_HIGHLIGHT_DURATION - total_duration
        if remaining <= 0:
            break
        if clip_dur > remaining:
            if remaining < MIN_HIGHLIGHT_DURATION:
                break
            h["end"]      = round(h["start"] + remaining, 3)
            h["duration"] = round(remaining, 3)
            clip_dur      = remaining
        final.append(h)
        total_duration += clip_dur
        if total_duration >= MAX_HIGHLIGHT_DURATION:
            break

    return final, round(total_duration, 3)


# LLM ANALYSIS

def analyze_with_llm(video_info, video_path=None):
    section(7, "ANALYZING OCR + ASR WITH QWEN")

    ocr_raw = load_json(OCR_JSON)
    asr_raw = load_json(ASR_JSON)

    ocr_results = compress_ocr_data(ocr_raw)
    asr_results = compress_asr_data(asr_raw)

    if isinstance(ocr_raw, dict):
        ocr_raw_list  = ocr_raw.get("results", [])
        ocr_raw_count = len(ocr_raw_list) if isinstance(ocr_raw_list, list) else 0
    elif isinstance(ocr_raw, list):
        ocr_raw_count = len(ocr_raw)
    else:
        ocr_raw_count = 0

    if isinstance(asr_raw, dict):
        asr_raw_list  = asr_raw.get("segments", [])
        asr_raw_count = len(asr_raw_list) if isinstance(asr_raw_list, list) else 0
    elif isinstance(asr_raw, list):
        asr_raw_count = len(asr_raw)
    else:
        asr_raw_count = 0

    log(f"OCR input  : {ocr_raw_count} -> {len(ocr_results)} events  (after compression)")
    log(f"ASR input  : {asr_raw_count} -> {len(asr_results)} segments (preserved for LLM)")

    duration_limit = float(video_info["duration"])

    prompt       = build_llm_prompt(ocr_results, asr_results, video_info)
    prompt_chars = len(prompt)
    est_tokens   = estimate_tokens(prompt)
    hard_limit   = LLM_CONTEXT - LLM_MAX_OUTPUT

    log(f"LLM model  : {LLM_MODEL}")
    log(f"LLM prompt : {prompt_chars:,} characters")
    log(f"Est. tokens: ~{est_tokens:,}  (budget: {hard_limit:,})")

    if est_tokens > hard_limit:
        warning(
            f"Prompt (~{est_tokens:,} tokens) exceeds safe budget "
            f"({hard_limit:,}). Model may truncate. "
            "Consider raising LLM_CONTEXT or reducing OCR_SAMPLE_EVERY_SECONDS."
        )
    else:
        ok(f"Token budget OK (~{est_tokens:,} / {hard_limit:,})")

    log("Sending full video context to Qwen (single pass)...")

    t0 = time.perf_counter()
    try:
        content = _call_llm_streaming(prompt, LLM_MAX_OUTPUT)
    except Exception as exc:
        raise RuntimeError(
            f"Ollama LLM request failed after "
            f"{time.perf_counter() - t0:.2f}s:\n{exc}"
        )
    elapsed = time.perf_counter() - t0

    if not content:
        raise RuntimeError("Ollama returned an empty response.")

    ok(f"LLM analysis completed ({elapsed:.1f}s)")
    log(f"Response size: {len(content):,} characters")

    result = parse_llm_json(content)
    if not isinstance(result, dict):
        raise RuntimeError("LLM output must be a JSON object.")

    highlights = result.get("highlights", [])
    if not isinstance(highlights, list):
        raise RuntimeError("LLM output contains invalid highlights list.")

    valid      = _validate_highlights(highlights, duration_limit)
    final, dur = _remove_overlaps_and_cap(valid)

    result["target_duration"]          = TARGET_HIGHLIGHT_DURATION
    result["highlights"]               = final
    result["total_highlight_duration"] = dur

    if video_path is not None:
        result["source_video"] = str(video_path)

    PROCESSING.mkdir(parents=True, exist_ok=True)
    with HIGHLIGHT_JSON.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    ok(f"Highlight plan saved : {HIGHLIGHT_JSON}")
    ok(f"Highlights selected  : {len(final)}")
    ok(f"Total highlight dur  : {dur:.2f}s")

    return result


# VIDEO CUTTING


REEL_CRF = 18


def cut_highlight_clips(video_path: Path, highlights: list) -> list:
    
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    for old in CLIPS_DIR.glob("clip_*.mp4"):
        old.unlink(missing_ok=True)

    clip_paths = []

    for idx, h in enumerate(highlights, start=1):
        start    = float(h["start"])
        end      = float(h["end"])
        duration = round(end - start, 3)

        if duration <= 0:
            warning(f"Clip {idx}: zero/negative duration — skipping.")
            continue

        clip_path = CLIPS_DIR / f"clip_{idx:03d}.mp4"

        log(
            f"  Clip {idx:2d}/{len(highlights)}  "
            f"{start:.1f}s -> {end:.1f}s  ({duration:.1f}s)  "
            f"{h.get('priority', '?').upper()}"
        )


        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-i",  str(video_path),
            "-ss", str(start),
            "-t",  str(duration),
            "-c:v", "libx264",
            "-crf", str(REEL_CRF),
            "-preset", "fast",
            "-force_key_frames", "expr:gte(t,0)",
            "-c:a", "aac",
            "-b:a", "192k",
            "-ac",  "2",
            "-vsync", "cfr",
            str(clip_path),
        ]

        t0     = time.perf_counter()
        result = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        elapsed = time.perf_counter() - t0

        if result.returncode != 0:
            warning(
                f"FFmpeg failed for clip {idx}:\n"
                + result.stderr.strip()[-300:]
            )
            continue

        if not clip_path.exists() or clip_path.stat().st_size < 500:
            warning(f"Clip {idx}: output missing or empty — skipping.")
            continue

        ok(
            f"  Clip {idx:2d}: {clip_path.name}  "
            f"({clip_path.stat().st_size // 1024} KB, {elapsed:.1f}s)"
        )
        clip_paths.append(clip_path)

    return clip_paths


def concatenate_clips(clip_paths: list, output_path: Path) -> None:

    if len(clip_paths) == 1:
        import shutil as _shutil
        _shutil.copy2(clip_paths[0], output_path)
        return

    concat_list = CLIPS_DIR / "concat_list.txt"
    with concat_list.open("w", encoding="utf-8") as f:
        for clip in clip_paths:
            f.write(f"file '{clip.as_posix()}'\n")

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-f",    "concat",
        "-safe", "0",
        "-i",    str(concat_list),
        "-c",    "copy",
        str(output_path),
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg concat failed:\n" + result.stderr.strip()[-400:]
        )

    if not output_path.exists():
        raise RuntimeError(
            "FFmpeg concat completed but output file was not created."
        )


def build_highlight_reel(video_path: Path) -> None:

    section(9, "BUILDING HIGHLIGHT REEL")

    plan = load_json(HIGHLIGHT_JSON)
    if not isinstance(plan, dict):
        warning("highlight_plan.json is missing or invalid — skipping reel.")
        return

    highlights = plan.get("highlights", [])
    if not highlights:
        warning("No highlights in plan — skipping reel.")
        return

    total_dur = plan.get("total_highlight_duration", 0)
    log(f"Highlights   : {len(highlights)}")
    log(f"Reel duration: {total_dur:.1f}s")
    log(f"Output       : {REEL_OUTPUT.name}")

    reel_start = time.perf_counter()

    clip_paths = cut_highlight_clips(video_path, highlights)

    if not clip_paths:
        warning("No clips were extracted — reel not created.")
        return

    log(f"Extracted {len(clip_paths)} / {len(highlights)} clips.")

    log("Concatenating clips...")
    t0 = time.perf_counter()

    concatenate_clips(clip_paths, REEL_OUTPUT)

    concat_time = time.perf_counter() - t0

    for clip in clip_paths:
        clip.unlink(missing_ok=True)
    concat_list = CLIPS_DIR / "concat_list.txt"
    concat_list.unlink(missing_ok=True)
    try:
        CLIPS_DIR.rmdir()
    except OSError:
        pass

    reel_time = time.perf_counter() - reel_start
    size_mb   = REEL_OUTPUT.stat().st_size / (1024 * 1024)

    ok(f"Reel saved   : {REEL_OUTPUT}")
    ok(f"Reel size    : {size_mb:.1f} MB")
    ok(f"Reel time    : {reel_time:.1f}s  (cut: {reel_time - concat_time:.1f}s  concat: {concat_time:.1f}s)")


# UNLOAD OLLAMA MODEL

def unload_ollama_model():
    log(f"Unloading Ollama model: {LLM_MODEL}")

    try:
        result = subprocess.run(
            ["ollama", "stop", LLM_MODEL],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode == 0:
            ok("Ollama model unloaded from memory.")
        else:
            warning("Could not unload Ollama model: " + result.stderr.strip())
    except FileNotFoundError:
        warning("Ollama executable not found in PATH.")
    except Exception as exc:
        warning(f"Could not unload Ollama model: {exc}")




def print_final_results():
    section(8, "FINAL RESULTS")

    ocr_results       = load_json(OCR_JSON)
    asr_results       = load_json(ASR_JSON)
    highlight_results = load_json(HIGHLIGHT_JSON)

    print("\nASR RESULTS")
    print("-" * 70)

    asr_segments = (
        asr_results.get("segments", [])
        if isinstance(asr_results, dict)
        else asr_results
    )
    if not isinstance(asr_segments, list):
        asr_segments = []

    for seg in asr_segments:
        if not isinstance(seg, dict):
            continue
        try:
            s = float(seg.get("start", 0.0))
            e = float(seg.get("end",   0.0))
        except (TypeError, ValueError):
            continue
        print(f"[{s:.2f}s - {e:.2f}s] {seg.get('text', '')}", flush=True)

    print("\nSELECTED HIGHLIGHTS")
    print("-" * 70)

    highlights = highlight_results.get("highlights", []) if isinstance(highlight_results, dict) else []
    if not isinstance(highlights, list):
        highlights = []

    for idx, h in enumerate(highlights, start=1):
        try:
            s = float(h["start"])
            e = float(h["end"])
        except (KeyError, TypeError, ValueError):
            continue
        print(f"{idx}. [{s:.2f}s - {e:.2f}s] {h.get('priority', 'normal').upper()}", flush=True)
        print(f"   Duration : {h.get('duration', 0):.2f}s", flush=True)
        print(f"   Reason   : {h.get('reason', '')}", flush=True)

    print("\nSUMMARY")
    print("-" * 70)

    ocr_events = (
        ocr_results.get("results", [])
        if isinstance(ocr_results, dict)
        else ocr_results
    )
    if not isinstance(ocr_events, list):
        ocr_events = []

    total_dur = (
        highlight_results.get("total_highlight_duration", 0)
        if isinstance(highlight_results, dict)
        else 0
    )

    print(f"OCR events processed : {len(ocr_events)}")
    print(f"ASR segments         : {len(asr_segments)}")
    print(f"Highlights selected  : {len(highlights)}")
    print(f"Highlight duration   : {total_dur:.2f}s")
    print(f"OCR JSON             : {OCR_JSON}")
    print(f"ASR JSON             : {ASR_JSON}")
    print(f"Highlight JSON       : {HIGHLIGHT_JSON}")
    print(f"OCR log              : {OCR_LOG}")
    print(f"ASR log              : {ASR_LOG}")


# MAIN

def main():
    total_start = time.perf_counter()

    print("\n" + "=" * 70)
    print("       ADVERTISEMENT VIDEO PROCESSING PIPELINE")
    print("       OCR + ASR + QWEN HIGHLIGHT ANALYSIS")
    print("=" * 70)

    try:
        # 0. Verify Ollama is running before doing any heavy work
        check_ollama()

        # 1. Select video
        video_path = select_video()
        if video_path is None:
            return

        # 2. Video information
        video_info = read_video_info(video_path)

        # 3. Prepare processing directory
        prepare_processing_directory()

        # 4. Architecture check
        check_architecture()

        # 5. Extract audio
        extract_audio(video_path)

        # 6. Run ASR first (needed for adaptive OCR sampling)
        section(6, "RUNNING ASR WORKER")
        
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = "0"
        environment["PYTHONIOENCODING"] = "utf-8"
        
        asr_command = [
            str(ASR_PYTHON),
            str(ASR_WORKER),
            "--audio",    str(AUDIO_PATH),
            "--output",   str(ASR_JSON),
            "--language", "auto",
        ]
        
        def stream_output(process, label, log_path):
            """Stream subprocess output to console and log file."""
            with log_path.open("w", encoding="utf-8") as log_file:
                for raw_line in process.stdout:
                    line = raw_line.rstrip("\n")
                    log_file.write(line + "\n")
                    log_file.flush()
                    if line.strip():
                        print(f"{label} {line}", flush=True)
        
        log("Starting ASR worker...")
        asr_start = time.perf_counter()
        
        asr_process = subprocess.Popen(
            asr_command,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        log(f"ASR PID: {asr_process.pid}  ->  log: {ASR_LOG.name}")
        
        print("", flush=True)
        
        import threading
        asr_thread = threading.Thread(
            target=stream_output,
            args=(asr_process, "[ASR]", ASR_LOG),
            daemon=True,
        )
        asr_thread.start()
        
        asr_code = asr_process.wait()
        asr_time = time.perf_counter() - asr_start
        asr_thread.join()
        
        print("", flush=True)
        
        if asr_code != 0:
            tail = _read_log_tail(ASR_LOG, 40)
            raise RuntimeError(
                f"ASR worker failed (exit {asr_code}).\n\n"
                f"--- ASR log tail ---\n{tail}"
            )
        
        if not ASR_JSON.is_file():
            raise RuntimeError("ASR worker completed but did not create asr_results.json.")
        
        ok(f"ASR worker finished ({asr_time:.2f}s)")
        
        # 7. Generate adaptive OCR schedule (if enabled)
        section(7, "GENERATING ADAPTIVE OCR SCHEDULE")
        adaptive_enabled = create_adaptive_ocr_schedule(video_path, video_info)
        
        # 8. Run OCR worker
        section(8, "RUNNING OCR WORKER")
        worker_times = {"asr_time": asr_time}
        
        ocr_command = [
            str(OCR_PYTHON),
            str(OCR_WORKER),
            "--video",        str(video_path),
            "--output",       str(OCR_JSON),
            "--sample-every", str(OCR_SAMPLE_EVERY_SECONDS),
        ]
        
        if ADAPTIVE_SCHEDULE_JSON.exists():
            log("Using adaptive OCR sampling schedule")
            ocr_command.extend(["--adaptive-schedule", str(ADAPTIVE_SCHEDULE_JSON)])
        else:
            log("Using uniform OCR sampling (every 4s)")
        
        log("Starting OCR worker...")
        ocr_start = time.perf_counter()
        
        ocr_process = subprocess.Popen(
            ocr_command,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        log(f"OCR PID: {ocr_process.pid}  ->  log: {OCR_LOG.name}")
        
        print("", flush=True)
        
        ocr_thread = threading.Thread(
            target=stream_output,
            args=(ocr_process, "[OCR]", OCR_LOG),
            daemon=True,
        )
        ocr_thread.start()
        
        ocr_code = ocr_process.wait()
        ocr_time = time.perf_counter() - ocr_start
        ocr_thread.join()
        
        print("", flush=True)
        
        if ocr_code != 0:
            tail = _read_log_tail(OCR_LOG, 40)
            raise RuntimeError(
                f"PaddleOCR worker failed (exit {ocr_code}).\n\n"
                f"--- OCR log tail ---\n{tail}"
            )
        
        if not OCR_JSON.is_file():
            raise RuntimeError("PaddleOCR worker completed but did not create ocr_results.json.")
        
        ok(f"OCR worker finished ({ocr_time:.2f}s)")
        
        worker_times["ocr_time"] = ocr_time

        # 9. Qwen analysis
        llm_start = time.perf_counter()
        try:
            analyze_with_llm(video_info, video_path)
        except Exception:
            unload_ollama_model()
            raise
        else:
            unload_ollama_model()
        llm_time = time.perf_counter() - llm_start

        # 10. Results
        print_final_results()

        # 11. Build highlight reel
        reel_start = time.perf_counter()
        build_highlight_reel(video_path)
        reel_time = time.perf_counter() - reel_start

        # 10. Totals
        total_time = time.perf_counter() - total_start
        print("\n" + "=" * 70)
        ok(f"Total execution time : {total_time:.2f}s")
        ok(f"OCR worker time      : {worker_times['ocr_time']:.2f}s")
        ok(f"ASR worker time      : {worker_times['asr_time']:.2f}s")
        ok(f"LLM analysis time    : {llm_time:.2f}s")
        ok(f"Reel building time   : {reel_time:.2f}s")
        ok(f"Reel output          : {REEL_OUTPUT}")
        print("=" * 70)

    except KeyboardInterrupt:
        print("\n[WARN] Pipeline interrupted by user.", flush=True)

    except Exception as exc:
        import traceback
        print("\n[ERROR] Pipeline failed:", flush=True)
        traceback.print_exc()
        print(str(exc), flush=True)


if __name__ == "__main__":
    main()
