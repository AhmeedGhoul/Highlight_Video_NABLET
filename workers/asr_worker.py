import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from qwen_asr import Qwen3ASRModel
from silero_vad import get_speech_timestamps, load_silero_vad


# CONFIG

ASR_MODEL_NAME = "Qwen/Qwen3-ASR-1.7B"
ALIGNER_MODEL_NAME = "Qwen/Qwen3-ForcedAligner-0.6B"
TARGET_SAMPLE_RATE = 16000

VAD_THRESHOLD = 0.45
MIN_SPEECH_DURATION_MS = 500    
MIN_SILENCE_DURATION_MS = 1200  
SPEECH_PADDING_MS = 150        

ENERGY_FRAME_MS = 20
ENERGY_SMOOTH_MS = 100        
MIN_ACOUSTIC_PAUSE_MS = 200   

SENTENCE_ENDINGS = (".", "!", "?", "。", "！", "？")


SENTENCE_PAUSE_SECONDS = 1.8


MIN_SENTENCE_SECONDS = 1.0


MIN_REGION_SECONDS = 1.0

LANGUAGES = {
    "de": "German",
    "en": "English",
}


# AUDIO

def load_audio(path):
    path = str(Path(path).resolve())
    print(f"[AUDIO] Input: {path}", flush=True)

    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", path, "-vn", "-ac", "1",
        "-ar", str(TARGET_SAMPLE_RATE),
        "-f", "s16le", "pipe:1"
    ]

    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
    except FileNotFoundError:
        raise RuntimeError("FFmpeg was not found in PATH.")
    except subprocess.CalledProcessError as exc:
        error = exc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"FFmpeg error:\n{error}")

    if not result.stdout:
        raise RuntimeError("FFmpeg returned no audio.")

    audio = (
        np.frombuffer(result.stdout, dtype=np.int16)
        .astype(np.float32) / 32768.0
    )

    audio = np.nan_to_num(audio)

    if len(audio):
        audio -= np.mean(audio)

    return audio, TARGET_SAMPLE_RATE


def get_segment(audio, sample_rate, start, end):
    a = max(0, int(round(start * sample_rate)))
    b = min(len(audio), int(round(end * sample_rate)))

    if b <= a:
        return np.empty(0, dtype=np.float32)

    return audio[a:b]


# ACOUSTIC FEATURES

def calculate_audio_features(audio, sample_rate):
    frame_length = max(1, int(sample_rate * ENERGY_FRAME_MS / 1000))
    hop = frame_length

    if len(audio) < frame_length:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    count = 1 + (len(audio) - frame_length) // hop

    rms = np.zeros(count, dtype=np.float32)
    spectral = np.zeros(count, dtype=np.float32)

    freqs = np.fft.rfftfreq(frame_length, d=1.0 / sample_rate)

    speech_band = (freqs >= 250.0) & (freqs <= 4000.0)
    total_band = (freqs >= 80.0) & (freqs <= 8000.0)

    window = np.hanning(frame_length).astype(np.float32)

    for i in range(count):
        start = i * hop
        frame = audio[start:start + frame_length]

        rms[i] = np.sqrt(np.mean(frame * frame) + 1e-10)

        spectrum = np.abs(np.fft.rfft(frame * window))
        total = np.sum(spectrum[total_band]) + 1e-8
        speech = np.sum(spectrum[speech_band])

        spectral[i] = speech / total

    return rms, spectral


def smooth(values, kernel_size):
    if len(values) == 0 or kernel_size <= 1:
        return values

    kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
    return np.convolve(values, kernel, mode="same")


# SILERO VAD

def detect_speech(audio, sample_rate):
    print()
    print("=" * 70)
    print("[1/4] SILERO VAD + ACOUSTIC ANALYSIS")
    print("=" * 70)

    print("[VAD] Loading Silero VAD...", flush=True)
    vad_model = load_silero_vad()

    print("[VAD] Analyzing complete audio...", flush=True)

    waveform = torch.from_numpy(audio)
    started = time.time()

    timestamps = get_speech_timestamps(
        waveform,
        vad_model,
        sampling_rate=sample_rate,
        threshold=VAD_THRESHOLD,
        min_speech_duration_ms=MIN_SPEECH_DURATION_MS,
        min_silence_duration_ms=MIN_SILENCE_DURATION_MS,
        speech_pad_ms=SPEECH_PADDING_MS,
        return_seconds=False,
    )

    regions = []

    for item in timestamps:
        start = int(item["start"]) / sample_rate
        end = int(item["end"]) / sample_rate

        if end > start:
            regions.append({"start": start, "end": end})

    print(
        f"[VAD] Initial regions: {len(regions)} "
        f"({time.time() - started:.2f}s)",
        flush=True,
    )

    del vad_model, waveform
    gc.collect()

    return regions


# ACOUSTIC REFINEMENT

def find_acoustic_boundaries(audio, sample_rate, region):
    region_start = region["start"]
    region_end = region["end"]

    start_sample = max(0, int(region_start * sample_rate))
    end_sample = min(len(audio), int(region_end * sample_rate))

    segment = audio[start_sample:end_sample]

    if len(segment) / sample_rate < 1.0:
        return []

    rms, spectral = calculate_audio_features(segment, sample_rate)

    if len(rms) == 0:
        return []

    smooth_frames = max(1, int(ENERGY_SMOOTH_MS / ENERGY_FRAME_MS))

    rms = smooth(rms, smooth_frames)
    spectral = smooth(spectral, smooth_frames)

    rms_floor = np.percentile(rms, 15)
    rms_median = np.percentile(rms, 50)

    rms_threshold = max(
        rms_floor * 1.8,
        rms_median * 0.22,
    )

    spectral_floor = np.percentile(spectral, 15)
    spectral_median = np.percentile(spectral, 50)

    spectral_threshold = max(
        spectral_floor * 1.15,
        spectral_median * 0.45,
    )

    low_rms = rms <= rms_threshold
    low_spectral = spectral <= spectral_threshold

    strong_pause = low_rms & low_spectral

    very_low_rms = rms <= max(
        rms_floor * 1.35,
        rms_median * 0.12,
    )

    candidate = strong_pause | very_low_rms

    candidates = []
    i = 0
    frame_duration = ENERGY_FRAME_MS / 1000.0

    while i < len(candidate):
        if not candidate[i]:
            i += 1
            continue

        start_frame = i

        while i < len(candidate) and candidate[i]:
            i += 1

        pause_duration = (i - start_frame) * frame_duration

        if pause_duration >= MIN_ACOUSTIC_PAUSE_MS / 1000.0:
            pause_start = region_start + start_frame * frame_duration
            pause_end = region_start + i * frame_duration

            candidates.append({
                "start": pause_start,
                "end": pause_end,
                "duration": pause_duration,
            })

    return [
        pause for pause in candidates
        if pause["start"] - region_start >= MIN_REGION_SECONDS
        and region_end - pause["end"] >= MIN_REGION_SECONDS
    ]


def refine_speech_regions(audio, sample_rate, speech_regions):
    print()
    print("=" * 70)
    print("[2/4] REFINING SPEECH REGIONS")
    print("=" * 70)

    refined = []

    for index, region in enumerate(speech_regions, 1):
        duration = region["end"] - region["start"]

        if duration < 5.0:
            refined.append(region)
            print(
                f"[REFINE] {index}/{len(speech_regions)}: "
                f"{region['start']:.2f}s -> {region['end']:.2f}s "
                f"(kept intact - short region)",
                flush=True,
            )
            continue

        pauses = find_acoustic_boundaries(
            audio,
            sample_rate,
            region,
        )

        if not pauses:
            refined.append(region)

            print(
                f"[REFINE] {index}/{len(speech_regions)}: "
                f"{region['start']:.2f}s -> {region['end']:.2f}s "
                f"(no internal acoustic pause)",
                flush=True,
            )
            continue

        current_start = region["start"]
        split_count = 0

        for pause in pauses:
            if pause["start"] - current_start >= 2.0:
                refined.append({
                    "start": current_start,
                    "end": pause["start"],
                })
                split_count += 1

            current_start = pause["end"]

        if region["end"] - current_start >= 2.0:
            refined.append({
                "start": current_start,
                "end": region["end"],
            })

        print(
            f"[REFINE] {index}/{len(speech_regions)}: "
            f"{region['start']:.2f}s -> {region['end']:.2f}s "
            f"split={split_count}",
            flush=True,
        )

    cleaned = []

    for region in refined:
        start = max(0.0, region["start"])
        end = region["end"]

        if end - start < 1.0:
            continue

        if cleaned and start < cleaned[-1]["end"]:
            if cleaned[-1]["end"] - start < 0.15:
                start = cleaned[-1]["end"]

        if end > start:
            cleaned.append({
                "start": start,
                "end": end,
            })

    print(f"\n[REFINE] Final ASR regions: {len(cleaned)}", flush=True)

    for i, region in enumerate(cleaned, 1):
        print(
            f"[ASR-REGION] {i:03d}: "
            f"{region['start']:.3f}s -> {region['end']:.3f}s "
            f"({region['end'] - region['start']:.3f}s)",
            flush=True,
        )

    return cleaned


# QWEN3-ASR + FORCED ALIGNER

def load_model():
    print()
    print("=" * 70)
    print("[3/4] LOAD QWEN3-ASR + FORCED ALIGNER")
    print("=" * 70)

    if torch.cuda.is_available():
        device = "cuda:0"
        dtype = torch.float16

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        print(
            f"[ASR] GPU: {torch.cuda.get_device_name(0)}",
            flush=True,
        )
        print(
            f"[ASR] VRAM: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB",
            flush=True,
        )
    else:
        device = "cpu"
        dtype = torch.float32
        print("[ASR] CUDA unavailable -> CPU", flush=True)

    started = time.time()

    model = Qwen3ASRModel.from_pretrained(
        ASR_MODEL_NAME,
        dtype=dtype,
        device_map=device,
        max_inference_batch_size=2,
        max_new_tokens=768,
        forced_aligner=ALIGNER_MODEL_NAME,
        forced_aligner_kwargs={
            "dtype": dtype,
            "device_map": device,
        },
    )

    print(
        f"[ASR] Models ready in {time.time() - started:.2f}s",
        flush=True,
    )

    return model


# TEXT + SENTENCES

def clean_text(text):
    return " ".join(str(text).split()).strip() if text else ""


def make_sentences(timestamps, region_start, region_end):
    if not timestamps:
        return []

    sentences = []
    current = []
    current_start = None
    current_end = None
    previous_end = None

    def flush():
        nonlocal current, current_start, current_end

        if not current:
            return

        text = clean_text(" ".join(current))

        if not text:
            current = []
            current_start = current_end = None
            return

        start = region_start if current_start is None else current_start
        end = region_end if current_end is None else current_end

        if end > start:
            sentences.append({
                "start": round(max(region_start, start), 3),
                "end": round(min(region_end, end), 3),
                "text": text,
            })

        current = []
        current_start = current_end = None

    for item in timestamps:
        word = clean_text(getattr(item, "text", ""))

        if not word:
            continue

        start = float(getattr(item, "start_time", 0.0))
        end = float(getattr(item, "end_time", start))

        if current_start is None:
            current_start = start

        pause = (
            max(0.0, start - previous_end)
            if previous_end is not None
            else 0.0
        )

        if (
            current
            and pause >= SENTENCE_PAUSE_SECONDS
            and current_end is not None
            and current_end - current_start >= MIN_SENTENCE_SECONDS
        ):
            flush()
            current_start = start

        current.append(word)
        current_end = end

        if (
            word.endswith(SENTENCE_ENDINGS)
            and current_end - current_start >= MIN_SENTENCE_SECONDS
        ):
            flush()

        previous_end = end

    flush()
    return sentences


# TRANSCRIPTION

def transcribe_regions(model, audio, sample_rate, regions, language):
    results = []

    print()
    print("=" * 70)
    print("[4/4] QWEN3-ASR + FORCED ALIGNMENT")
    print("=" * 70)

    for index, region in enumerate(regions, 1):
        region_start = region["start"]
        region_end = region["end"]
        duration = region_end - region_start

        print(
            f"\n[ASR] Region {index}/{len(regions)}",
            flush=True,
        )
        print(
            f"[ASR] {region_start:.3f}s -> "
            f"{region_end:.3f}s ({duration:.3f}s)",
            flush=True,
        )

        segment_audio = get_segment(
            audio,
            sample_rate,
            region_start,
            region_end,
        )

        if len(segment_audio) == 0:
            continue

        started = time.time()

        try:
            output = model.transcribe(
                audio=(segment_audio, sample_rate),
                language=language,
                return_time_stamps=True,
            )
        except Exception as exc:
            print(f"[ASR] ERROR: {exc}", flush=True)
            continue

        elapsed = time.time() - started

        if not output:
            print("[ASR] No result.", flush=True)
            continue

        result = output[0]
        text = clean_text(getattr(result, "text", ""))

        detected_language = (
            getattr(result, "language", None) or language
        )

        timestamps = getattr(result, "time_stamps", None)

        print(
            f"[ASR] Inference: {elapsed:.2f}s "
            f"({duration / elapsed:.2f}x realtime)"
            if elapsed > 0
            else "[ASR] Inference complete",
            flush=True,
        )

        if not text:
            continue

        aligned = []

        if timestamps:
            for item in timestamps:
                item_text = clean_text(
                    getattr(item, "text", "")
                )

                if not item_text:
                    continue

                relative_start = float(
                    getattr(item, "start_time", 0.0)
                )
                relative_end = float(
                    getattr(item, "end_time", relative_start)
                )

                aligned.append({
                    "text": item_text,
                    "start_time": region_start + relative_start,
                    "end_time": region_start + relative_end,
                })

        if aligned:
            class TimestampItem:
                __slots__ = ("text", "start_time", "end_time")

                def __init__(self, text, start_time, end_time):
                    self.text = text
                    self.start_time = start_time
                    self.end_time = end_time

            items = [
                TimestampItem(
                    item["text"],
                    item["start_time"],
                    item["end_time"],
                )
                for item in aligned
            ]

            sentences = make_sentences(
                items,
                region_start,
                region_end,
            )
        else:
            sentences = [{
                "start": round(region_start, 3),
                "end": round(region_end, 3),
                "text": text,
            }]

        for sentence in sentences:
            sentence["language"] = detected_language
            results.append(sentence)

            print(
                f"  [{sentence['start']:.2f}s - "
                f"{sentence['end']:.2f}s] "
                f"{sentence['text']}",
                flush=True,
            )

        del segment_audio
        gc.collect()
        if torch.cuda.is_available() and index % 10 == 0:
            torch.cuda.empty_cache()

    return results


# SAVE

def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# MAIN

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Silero VAD + acoustic refinement -> "
            "Qwen3-ASR -> ForcedAligner -> sentence timestamps"
        )
    )

    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--language",
        default="de",
        choices=["de", "en", "auto"],
    )

    args = parser.parse_args()

    print()
    print("=" * 70)
    print("QWEN3-ASR 1.7B + SILERO VAD")
    print("ADAPTIVE ACOUSTIC SENTENCE PIPELINE")
    print("=" * 70)

    language = (
        None
        if args.language == "auto"
        else LANGUAGES[args.language]
    )

    print(
        f"[ASR] Language: "
        f"{'AUTO' if language is None else language}",
        flush=True,
    )

    total_started = time.time()

    print("\n[AUDIO] Loading complete audio...", flush=True)

    audio, sample_rate = load_audio(args.audio)
    duration = len(audio) / sample_rate

    print(f"[AUDIO] Duration: {duration:.3f}s", flush=True)
    print(f"[AUDIO] Sample rate: {sample_rate} Hz", flush=True)

    # 1. VAD
    vad_started = time.time()

    speech_regions = detect_speech(
        audio,
        sample_rate,
    )

    vad_time = time.time() - vad_started

    if not speech_regions:
        print("[VAD] No speech detected.", flush=True)
        save_json(args.output, [])
        return

    # 2. Acoustic refinement
    refine_started = time.time()

    asr_regions = refine_speech_regions(
        audio,
        sample_rate,
        speech_regions,
    )

    refine_time = time.time() - refine_started

    if not asr_regions:
        print("[REFINE] No usable speech regions.", flush=True)
        save_json(args.output, [])
        return

    # 3. Load models
    model = load_model()

    # 4. Transcription
    asr_started = time.time()

    results = transcribe_regions(
        model,
        audio,
        sample_rate,
        asr_regions,
        language,
    )

    asr_time = time.time() - asr_started

    # 5. Sort + save
    results.sort(key=lambda x: (x["start"], x["end"]))
    save_json(args.output, results)

    total_time = time.time() - total_started

    print()
    print("=" * 70)
    print("[COMPLETE]")
    print("=" * 70)
    print(f"[AUDIO] Duration: {duration:.2f}s", flush=True)
    print(
        f"[VAD] Initial regions: {len(speech_regions)}",
        flush=True,
    )
    print(
        f"[REFINE] Final ASR regions: {len(asr_regions)}",
        flush=True,
    )
    print(f"[VAD] Time: {vad_time:.2f}s", flush=True)
    print(f"[REFINE] Time: {refine_time:.2f}s", flush=True)
    print(f"[ASR] Time: {asr_time:.2f}s", flush=True)

    if asr_time > 0:
        print(
            f"[ASR] Speed: {duration / asr_time:.2f}x realtime",
            flush=True,
        )

    print(f"[ASR] Sentences: {len(results)}", flush=True)
    print(f"[TOTAL] Time: {total_time:.2f}s", flush=True)
    print(f"[OUTPUT] {args.output}", flush=True)
    print("=" * 70)


if __name__ == "__main__":
    main()