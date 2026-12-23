#!/usr/bin/env python3
"""Run NaVIDA visual inference on saved RGB images."""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


DEFAULT_MODEL = Path(os.environ.get(
    "NAVIDA_MODEL_DIR", "/media/winery/新加卷/zed_office/models/NaVIDA"
))
DEFAULT_IMAGE = Path(__file__).with_name("zed_left_test.png")


def load_model(model_dir, gpu_memory_gib):
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    processor.image_processor.max_pixels = 501760
    memory = {"cpu": "24GiB"}
    if torch.cuda.is_available():
        memory[0] = f"{gpu_memory_gib}GiB"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory=memory,
        attn_implementation="sdpa",
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).eval()
    return processor, model


def read_image(path):
    with Image.open(path) as image:
        return image.convert("RGB").resize((308, 252))


def infer(processor, model, image_path, previous_path, goal, max_new_tokens):
    image = read_image(image_path)
    previous = read_image(previous_path) if previous_path else image
    # Match the project's first-observation prompt: the current frame fills
    # both the history and current-image slots when no past frames exist.
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
        {"role": "user", "content": [
            {"type": "text", "text": "Imagine you are a robot programmed for navigation tasks. You have been given a video of historical observations"},
            {"type": "image"},
            {"type": "text", "text": "and an image of the current observation"},
            {"type": "image"},
            {"type": "text", "text": f". Your assigned task is: '{goal}'. Analyze this series of images to decide your next move, which could involve turning left or right by a specific degree or moving forward a certain distance."},
        ]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[previous, image], padding=True, return_tensors="pt")
    print(f"Image: {image_path}; goal: {goal}", flush=True)
    print(f"Input tokens: {inputs.input_ids.shape[1]}; image pixels: {tuple(inputs.pixel_values.shape)}", flush=True)

    input_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    inputs = inputs.to(input_device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    result = processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
    return result.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--previous-image", type=Path)
    parser.add_argument("--goal", default="Find the office door and move toward it.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--gpu-memory-gib", type=int, default=6)
    parser.add_argument("--worker", action="store_true", help="Load once and answer JSON lines from stdin")
    args = parser.parse_args()
    if not (args.model / "model.safetensors.index.json").is_file():
        parser.error(f"NaVIDA checkpoint missing: {args.model}")
    if args.worker:
        with redirect_stdout(sys.stderr):
            processor, model = load_model(args.model, args.gpu_memory_gib)
        detector = None
        for line in sys.stdin:
            request = json.loads(line)
            with redirect_stdout(sys.stderr):
                if "target" in request:
                    if detector is None:
                        from navida_target_check import TargetDetector
                        detector = TargetDetector()
                    result = {"detection": detector.locate(request["image"], request["target"])}
                else:
                    result = {"response": infer(
                        processor, model, request["image"], request.get("previous_image"),
                        request["goal"], args.max_new_tokens,
                    )}
            print(json.dumps(result, ensure_ascii=False), flush=True)
        return

    if not args.image.is_file():
        parser.error(f"RGB image missing: {args.image}")
    processor, model = load_model(args.model, args.gpu_memory_gib)
    response = infer(processor, model, args.image, args.previous_image, args.goal, args.max_new_tokens)
    print("NaVIDA output:\n" + response, flush=True)


if __name__ == "__main__":
    main()
