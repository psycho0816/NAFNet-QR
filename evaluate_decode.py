
import cv2
import csv
import time
from pathlib import Path
from pyzbar import pyzbar

# ==================================================
# Path Configuration
# ==================================================

IMAGE_DIR = Path("./results/QRcode/NAFNet/restored")

OUTPUT_CSV = Path(
    "./results/QRcode/NAFNet/decode_results.csv"
)

INFERENCE_CSV = Path(
    "./results/QRcode/NAFNet/inference_times.csv"
)

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
}

# ==================================================
# Load Inference Time
# ==================================================

inference_total_time = 0.0
inference_count = 0

if INFERENCE_CSV.exists():
    with open(INFERENCE_CSV, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if row["status"] == "success":
                inference_total_time += (
                    float(row["inference_time_ms"]) / 1000
                )
                inference_count += 1
else:
    print("WARNING: inference_times.csv not found!")

# ==================================================
# Load Images
# ==================================================

image_paths = sorted(
    p for p in IMAGE_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
)

if not image_paths:
    raise RuntimeError(f"No images found: {IMAGE_DIR}")

# ==================================================
# Evaluation
# ==================================================

pyzbar_success = 0
opencv_success = 0
both_success = 0

pyzbar_total_time = 0.0
opencv_total_time = 0.0

results = []

detector = cv2.QRCodeDetector()

print("=" * 60)
print("NAFNet QR Code Evaluation")
print("=" * 60)
print(f"Images: {len(image_paths)}")
print("Starting decoding...\n")

for index, image_path in enumerate(image_paths, 1):

    image = cv2.imread(str(image_path))

    pyzbar_ok = False
    opencv_ok = False

    pyzbar_text = ""
    opencv_text = ""

    pyzbar_time = 0.0
    opencv_time = 0.0

    if image is not None:

        # ------------------------------
        # pyzbar decoding
        # ------------------------------
        start_time = time.perf_counter()

        try:
            decoded = pyzbar.decode(image)

            if decoded:
                pyzbar_ok = True
                pyzbar_text = decoded[0].data.decode(
                    "utf-8", errors="replace"
                )

        except Exception:
            pass

        pyzbar_time = time.perf_counter() - start_time

        # ------------------------------
        # OpenCV decoding
        # ------------------------------
        start_time = time.perf_counter()

        try:
            opencv_text, points, _ = detector.detectAndDecode(image)
            opencv_ok = bool(opencv_text)

        except cv2.error:
            pass

        opencv_time = time.perf_counter() - start_time

    pyzbar_total_time += pyzbar_time
    opencv_total_time += opencv_time

    pyzbar_success += int(pyzbar_ok)
    opencv_success += int(opencv_ok)
    both_success += int(pyzbar_ok and opencv_ok)

    results.append({
        "filename": str(image_path.relative_to(IMAGE_DIR)),
        "pyzbar": pyzbar_ok,
        "opencv": opencv_ok,
        "pyzbar_text": pyzbar_text,
        "opencv_text": opencv_text,
        "pyzbar_time_ms": round(pyzbar_time * 1000, 3),
        "opencv_time_ms": round(opencv_time * 1000, 3)
    })

    print(
        f"[{index}/{len(image_paths)}] {image_path.name}: "
        f"pyzbar={pyzbar_ok}, "
        f"opencv={opencv_ok}, "
        f"pyzbar_time={pyzbar_time * 1000:.2f} ms, "
        f"opencv_time={opencv_time * 1000:.2f} ms"
    )

# ==================================================
# Summary
# ==================================================

total = len(image_paths)

pyzbar_rate = pyzbar_success / total * 100
opencv_rate = opencv_success / total * 100

print("\n" + "=" * 60)
print("NAFNet Evaluation Summary")
print("=" * 60)

print(f"Total images:       {total}")
print(f"pyzbar:             {pyzbar_success}/{total} ({pyzbar_rate:.2f}%)")
print(f"OpenCV:             {opencv_success}/{total} ({opencv_rate:.2f}%)")
print(f"Both:               {both_success}/{total}")

print("\n---------- Inference Time ----------")

print(f"Inference images:   {inference_count}")
print(f"Total inference:    {inference_total_time:.3f} s")

avg_inference = (
    inference_total_time / inference_count
    if inference_count else 0
)

print(f"Average inference:  {avg_inference * 1000:.3f} ms/image")

print("\n---------- Decode Time ----------")

print(f"pyzbar total:       {pyzbar_total_time:.3f} s")
print(f"pyzbar average:     {pyzbar_total_time / total * 1000:.3f} ms/image")

print(f"OpenCV total:       {opencv_total_time:.3f} s")
print(f"OpenCV average:     {opencv_total_time / total * 1000:.3f} ms/image")

# 以 pyzbar 作为主要解码器，避免将两个解码器的耗时重复计入
total_processing_time = inference_total_time + pyzbar_total_time

print("\n---------- End-to-End Time ----------")

print(f"Total processing:   {total_processing_time:.3f} s")
print(
    f"Average per image:  "
    f"{total_processing_time / total * 1000:.3f} ms/image"
)

print("=" * 60)

# ==================================================
# Save CSV
# ==================================================

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print(f"\nSaved: {OUTPUT_CSV}")
