import os
import sys
import csv
import time
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from basicsr.train import parse_options
from basicsr.models import create_model
from basicsr.utils import FileClient, imfrombytes, img2tensor, tensor2img, imwrite


# ==================== 路径配置 ====================
OPT_PATH = "options/test/GoPro/NAFNet-width32.yml"
INPUT_DIR = Path("datasets/QRcode/input_150")
OUTPUT_DIR = Path("results/QRcode/NAFNet/restored")
CSV_PATH = Path("results/QRcode/NAFNet/inference_times.csv")

EXPECTED_COUNT = 150
PAD_MULTIPLE = 16

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def pad_image(img, multiple=16):
    """将输入补齐到指定倍数，返回补齐后的图像和原始尺寸。"""
    _, _, h, w = img.shape

    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple

    if pad_h > 0 or pad_w > 0:
        img = F.pad(img, (0, pad_w, 0, pad_h), mode="reflect")

    return img, h, w


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default=str(INPUT_DIR))
    parser.add_argument("--output_dir", type=str, default=str(OUTPUT_DIR))
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    image_paths = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    total = len(image_paths)

    print("=" * 60)
    print("NAFNet Batch Inference")
    print("=" * 60)
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Images: {total}")

    if total != EXPECTED_COUNT:
        print(f"WARNING: Expected {EXPECTED_COUNT} images, found {total}.")

    if total == 0:
        raise RuntimeError("No images found.")

    output_dir.mkdir(parents=True, exist_ok=True)
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 解析官方 YAML 配置
    sys.argv = [sys.argv[0], "-opt", OPT_PATH]
    opt = parse_options(is_train=False)
    opt["num_gpu"] = torch.cuda.device_count()
    opt["dist"] = False

    # 初始化模型，只初始化一次
    print("\nLoading NAFNet model...")
    model = create_model(opt)
    model.net_g.eval()

    device = model.device
    print(f"Device: {device}")

    file_client = FileClient("disk")

    results = []
    total_time = 0.0
    success_count = 0

    print("\nStarting inference...\n")

    for index, image_path in enumerate(image_paths, 1):
        try:
            # 读取图片，沿用官方 BasicSR 预处理
            img_bytes = file_client.get(str(image_path), None)
            img = imfrombytes(img_bytes, float32=True)
            img = img2tensor(img, bgr2rgb=True, float32=True)
            img = img.unsqueeze(0).to(device)

            # 补齐到 16 的倍数
            img, original_h, original_w = pad_image(img, PAD_MULTIPLE)

            # 推理计时
            if device.type == "cuda":
                torch.cuda.synchronize()

            start_time = time.perf_counter()

            with torch.inference_mode():
                output = model.net_g(img)
                if isinstance(output, list):
                    output = output[-1]

            if device.type == "cuda":
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start_time
            total_time += elapsed

            # 裁剪回原始尺寸
            output = output[:, :, :original_h, :original_w]

            # 转回图像并保存，保持相对路径和文件名
            result_img = tensor2img([output[0].detach().cpu()])

            relative_path = image_path.relative_to(input_dir)
            save_path = output_dir / relative_path
            imwrite(result_img, str(save_path))

            success_count += 1

            results.append({
                "filename": str(relative_path),
                "inference_time_ms": round(elapsed * 1000, 3),
                "status": "success"
            })

            print(
                f"[{index}/{total}] {image_path.name} | "
                f"{elapsed * 1000:.2f} ms"
            )

        except Exception as e:
            print(f"[{index}/{total}] FAILED: {image_path.name} | {e}")

            results.append({
                "filename": str(image_path.relative_to(input_dir)),
                "inference_time_ms": "",
                "status": f"failed: {e}"
            })

    # 保存耗时记录
    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["filename", "inference_time_ms", "status"]
        )
        writer.writeheader()
        writer.writerows(results)

    avg_time = total_time / success_count if success_count else 0

    print("\n" + "=" * 60)
    print("Inference Summary")
    print("=" * 60)
    print(f"Total images:       {total}")
    print(f"Successful:         {success_count}")
    print(f"Failed:             {total - success_count}")
    print(f"Total inference:    {total_time:.3f} s")
    print(f"Average per image:  {avg_time * 1000:.3f} ms")
    print(f"Restored images:    {output_dir}")
    print(f"Timing CSV:         {CSV_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
