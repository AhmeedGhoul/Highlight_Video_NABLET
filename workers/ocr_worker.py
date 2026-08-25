import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import cv2
from paddleocr import PaddleOCR


DEFAULT_SAMPLE_EVERY = 5.0
MIN_TEXT_SCORE = 0.50


MIN_ALNUM_CHARS = 8


PAGE_DUMP_MIN_LEN = 200
PAGE_DUMP_SIMILARITY_THRESHOLD = 0.85  

_RE_WHITESPACE = re.compile(r"\s+")


def normalize_text(text):
    if not text:
        return ""
    return _RE_WHITESPACE.sub(" ", str(text)).strip()


def _tokens(text: str) -> set:
    return set(_RE_WHITESPACE.sub(" ", text.lower()).split())


def _is_same_page_dump(a: str, b: str) -> bool:
   
    if len(a) < PAGE_DUMP_MIN_LEN or len(b) < PAGE_DUMP_MIN_LEN:
        return False
    ta = _tokens(a)
    tb = _tokens(b)
    if not ta or not tb:
        return False
    overlap = len(ta & tb) / len(ta | tb)
    return overlap >= PAGE_DUMP_SIMILARITY_THRESHOLD



def is_noise_text(text):

    if not text:
        return True

    alnum_count = sum(1 for c in text if c.isalnum())
    if alnum_count < MIN_ALNUM_CHARS:
        return True

    

    if all(
        unicodedata.category(c).startswith("P")
        or unicodedata.category(c).startswith("S")
        or c.isspace()
        for c in text
    ):
        return True

    return False


def extract_text(result):
    try:
        raw = result.json
        if isinstance(raw, str):
            raw = json.loads(raw)
    except Exception:
        return ""

    if not isinstance(raw, dict):
        return ""

    res = raw.get("res", raw)
    if not isinstance(res, dict):
        return ""

    rec_texts  = res.get("rec_texts",  [])
    rec_scores = res.get("rec_scores", [])

    if not isinstance(rec_texts, list):
        return ""

    texts = []
    for i, text in enumerate(rec_texts):
        text = normalize_text(text)
        if not text:
            continue
        if i < len(rec_scores):
            try:
                if float(rec_scores[i]) < MIN_TEXT_SCORE:
                    continue
            except (TypeError, ValueError):
                pass
        texts.append(text)

    return normalize_text(" ".join(texts))


def run_ocr(ocr, frame):
    try:
        prediction = list(ocr.predict(frame))
    except Exception as exc:
        print(f"[OCR] Prediction error: {exc}", flush=True)
        return ""

    texts = []
    for result in prediction:
        text = extract_text(result)
        if text:
            texts.append(text)

    return normalize_text(" ".join(texts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video",        required=True)
    parser.add_argument("--output",       required=True)
    parser.add_argument(
        "--sample-every",
        type=float,
        default=DEFAULT_SAMPLE_EVERY,
        help="Seconds between OCR checks.",
    )
    parser.add_argument(
        "--adaptive-schedule",
        type=str,
        help="JSON file with adaptive sampling schedule (optional)",
    )
    args = parser.parse_args()

    print("=" * 70, flush=True)
    print("PADDLEOCR WORKER - TEXT CHANGE DETECTION", flush=True)
    print("=" * 70, flush=True)

    import paddle

    print(f"[OCR] PaddlePaddle     : {paddle.__version__}", flush=True)
    print(f"[OCR] CUDA compiled    : {paddle.device.is_compiled_with_cuda()}", flush=True)
    print(f"[OCR] GPU count        : {paddle.device.cuda.device_count()}", flush=True)

    if not paddle.device.is_compiled_with_cuda():
        raise RuntimeError(
            "This OCR environment is not using a CUDA PaddlePaddle build."
        )

    print("[OCR] Loading PP-OCRv6 model (lang=de -> Latin-script)...", flush=True)
    started = time.time()

    ocr = PaddleOCR(
        lang="de",
        device="gpu",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    print(f"[OCR] Model ready in {time.time() - started:.2f}s", flush=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    fps         = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        cap.release()
        raise RuntimeError("Could not read video FPS.")

    duration     = frame_count / fps
    sample_every = max(0.5, args.sample_every)

    sample_times = None
    if args.adaptive_schedule:
        schedule_path = Path(args.adaptive_schedule)
        if schedule_path.exists():
            try:
                with schedule_path.open('r', encoding='utf-8') as f:
                    schedule_data = json.load(f)
                    sample_times = schedule_data.get('sample_times', [])
                    print(f"[OCR] Using adaptive schedule: {len(sample_times)} samples", flush=True)
                    print(f"[OCR] Reduction: {schedule_data.get('reduction_percent', 0):.1f}%", flush=True)
            except Exception as e:
                print(f"[OCR] Failed to load adaptive schedule: {e}", flush=True)
                print(f"[OCR] Falling back to uniform sampling", flush=True)
                sample_times = None
    
    if sample_times is None:
        interval_frames = max(1, int(round(fps * sample_every)))
        
        target_frames = list(range(0, frame_count, interval_frames))
        total_checks  = len(target_frames)
        
        print(f"[OCR] Video duration   : {duration:.2f}s", flush=True)
        print(f"[OCR] FPS              : {fps:.2f}", flush=True)
        print(f"[OCR] Sample every     : {sample_every:.2f}s ({interval_frames} frames)", flush=True)
        print(f"[OCR] OCR checks       : {total_checks}", flush=True)
    else:
        target_frames = [int(t * fps) for t in sample_times]
        target_frames = [f for f in target_frames if 0 <= f < frame_count]
        total_checks = len(target_frames)
        
        print(f"[OCR] Video duration   : {duration:.2f}s", flush=True)
        print(f"[OCR] FPS              : {fps:.2f}", flush=True)
        print(f"[OCR] Adaptive sampling: {total_checks} checks", flush=True)
    
    print(f"[OCR] Min alnum chars  : {MIN_ALNUM_CHARS}", flush=True)

    results        = []
    previous_text  = ""
    noise_rejected = 0
    processing_started = time.time()

    for idx, frame_number in enumerate(target_frames, start=1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_number))
        ret, frame = cap.read()

        if not ret:
            print(f"[OCR] Could not read frame {frame_number} -- skipping.", flush=True)
            continue

        timestamp = frame_number / fps

        print(f"[OCR] {idx}/{total_checks} | {timestamp:.2f}s", flush=True)

        current_text = run_ocr(ocr, frame)

        if current_text and is_noise_text(current_text):
            print(f"[OCR] NOISE REJECTED -> {current_text!r}", flush=True)
            current_text = ""
            noise_rejected += 1

        if not current_text:
            if previous_text:
                print("[OCR] Text disappeared.", flush=True)
                results.append({"start": round(timestamp, 3), "end": None, "text": ""})
                previous_text = ""
            continue

        if current_text == previous_text:
            print("[OCR] Text unchanged -> skip", flush=True)
            continue

        if _is_same_page_dump(current_text, previous_text):
            print("[OCR] Page dump semantically unchanged -> skip", flush=True)
            continue

        print(f"[OCR] TEXT CHANGED -> {current_text}", flush=True)
        results.append({"start": round(timestamp, 3), "end": None, "text": current_text})
        previous_text = current_text

    cap.release()

    for i in range(len(results)):
        results[i]["end"] = (
            results[i + 1]["start"]
            if i + 1 < len(results)
            else round(duration, 3)
        )

    results = [r for r in results if r["text"]]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    final_output = {
        "metadata": {
            "sample_every_seconds":  sample_every,
            "duration_seconds":      round(duration, 3),
            "language_model":        "de",
            "ocr_model":             "PP-OCRv6",
            "text_change_detection": True,
            "noise_rejected":        noise_rejected,
        },
        "results": results,
    }

    with output.open("w", encoding="utf-8") as file:
        json.dump(final_output, file, ensure_ascii=False, indent=2)

    elapsed = time.time() - processing_started

    print()
    print("=" * 70, flush=True)
    print("OCR COMPLETE", flush=True)
    print("=" * 70, flush=True)
    print(f"[OCR] Video duration  : {duration:.2f}s",   flush=True)
    print(f"[OCR] Frames checked  : {total_checks}",    flush=True)
    print(f"[OCR] Text changes    : {len(results)}",    flush=True)
    print(f"[OCR] Noise rejected  : {noise_rejected}",  flush=True)
    print(f"[OCR] Processing time : {elapsed:.2f}s",    flush=True)
    print(f"[OCR] Output          : {output}",          flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
