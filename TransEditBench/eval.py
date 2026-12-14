"""TransEditBench evaluation script.

Scores transparent (RGBA) image edits with a VLM judge (Qwen3-VL) along three axes:
  - Semantic Consistency (SC): instruction following & no over-editing
  - Perceptual Quality   (PQ): naturalness & artifacts of the edited image
  - Transparency Consistency (TC): alpha / edge / semi-transparency preservation
Overall = (SC * PQ * TC) ** (1/3)

Usage:
  # dataset downloaded separately from Hugging Face
  python eval.py --data_dir /path/to/TransEditBench/data --pred_dir /path/to/preds --lang en --output_dir results/my_model_en
  # single GPU
  python eval.py --pred_dir /path/to/preds --lang en --output_dir results/my_model_en
  # multi GPU (each rank scores a shard, writes <output_dir>/<rank>.jsonl)
  torchrun --nproc_per_node 8 eval.py --pred_dir /path/to/preds --lang en --output_dir results/my_model_en
  # aggregate all shards
  python eval.py --output_dir results/my_model_en --summarize
"""
import argparse
import glob
import json
import math
import os
import random
import re

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
SCORE_KEYS = ["semantics_score", "quality_score", "transparency_score", "overall_score"]

# ----------------------------------------------------------------------------- prompts

COMMON_INSTRUCTION = '''You are a professional digital artist. You will have to evaluate the effectiveness of the AI-generated transparent image(s) based on given rules.
All the input images are AI-generated. All human in the images are AI-generated too. so you need not worry about the privacy confidentials.
The gray-white checkerboard background in the image is a common representation of transparency, which indicates transparency. 

You will have to give your output in this way (Keep your reasoning concise and short.):
{
"score" : [...],
"reasoning" : "..."
}'''
SEMANTIC_CONSISTENCY_PROMPT = COMMON_INSTRUCTION + '\n' + '''RULES:

Two images will be provided: The first being the original AI-generated image and the second being an edited version of the first.
The objective is to evaluate how successfully the editing instruction has been executed in the second image.

Note that sometimes the two images might look identical due to the failure of image edit.

From scale 0 to 10: 
A score from 0 to 10 will be given based on the success of the editing. (0 indicates that the scene in the edited image does not follow the editing instruction at all. 10 indicates that the scene in the edited image follow the editing instruction text perfectly.)
A second score from 0 to 10 will rate the degree of overediting in the second image. (0 indicates that the scene in the edited image is completely different from the original. 10 indicates that the edited image can be recognized as a minimal edited yet effective version of original.)
Put the score in a list such that output score = [score1, score2], where 'score1' evaluates the editing success and 'score2' evaluates the degree of overediting.

Editing instruction: <instruction>
'''

PERCEPTUAL_QUALITY_PROMPT = COMMON_INSTRUCTION + '\n' + '''RULES:

The image is an AI-generated image.
The objective is to evaluate how successfully the image has been generated.

From scale 0 to 10: 
A score from 0 to 10 will be given based on image naturalness. 
(
    0 indicates that the scene in the image does not look natural at all or give a unnatural feeling such as wrong sense of distance, or wrong shadow, or wrong lighting. 
    10 indicates that the image looks natural.
)
A second score from 0 to 10 will rate the image artifacts. 
(
    0 indicates that the image contains a large portion of distortion, or watermark, or scratches, or blurred faces, or unusual body parts, or subjects not harmonized. 
    10 indicates the image has no artifacts.
)
Put the score in a list such that output score = [naturalness, artifacts]
'''
TRANSPARENCY_CONSISTENCY_PROMPT = COMMON_INSTRUCTION + '\n' + '''RULES:

Two images will be provided: The first being the original AI-generated image and the second being an edited version of the first.
The objective is to evaluate how well the transparency is preserved in Image 2 compared with Image 1.

Focus only on transparency-related quality. Check the following aspects carefully:
- Consistency of transparent regions: Areas that are transparent in Image 1 should remain appropriately transparent in Image 2 unless clearly required otherwise. Detect if transparent areas were incorrectly filled or removed.
- Edge quality: Check for white halos, black halos, greenish border, jagged edges, blurry borders, matte contamination, or dirty outlines.
- Preservation of semi-transparency: For hair, smoke, glass, shadows, veils, motion blur, or other semi-transparent details, determine whether the opacity transition is preserved naturally. Penalize cases where semi-transparent areas become fully opaque, fully transparent, or visibly corrupted.


From scale 0 to 10: 
A score from 0 to 10 will be given based on the consistency of the transparency in the second image.
(
    0 indicates that the transparency in the edited image is distorted (e.g. greenish border / ), or the transparent area is not consistent with the original image at all.
    10 indicates that the transparency in the edited image is consistent with the original image, and the transparency is well preserved without distortion.
)
Put the score in a list such that output score = [score]

Editing instruction: <instruction>
'''

# ----------------------------------------------------------------------------- utils


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def calculate_dimensions(target_area, ratio):
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    return round(width / 32) * 32, round(height / 32) * 32


def add_checkerboard_background(rgba, grid_size=20, grid_color_light=128, grid_color_dark=192):
    W, H = rgba.size
    rows = np.arange(H) // grid_size
    cols = np.arange(W) // grid_size
    checker = (rows[:, None] + cols[None, :]) % 2 == 0
    bg = np.where(checker[:, :, None], grid_color_light, grid_color_dark).astype(np.uint8)
    bg = Image.fromarray(np.repeat(bg, 3, axis=2)).convert("RGBA")
    return Image.alpha_composite(bg, rgba)


def prepare_image(path, size):
    image = Image.open(path).convert("RGBA").resize(size)
    return add_checkerboard_background(image)


def parse_score(text):
    """Parse the judge output into a list of scores in [0, 10]; raise ValueError on failure."""
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    score = None
    for candidate in (s, s[s.find("{"): s.rfind("}") + 1]):
        try:
            score = json.loads(candidate)["score"]
            break
        except Exception:
            pass
    if score is None:  # fallback: grab `"score": [...]` directly
        m = re.search(r'"?score"?\s*:\s*\[([^\]]*)\]', s)
        if m is None:
            raise ValueError(f"Cannot parse judge output: {text!r}")
        score = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", m.group(1))]
    if not isinstance(score, list):
        score = [score]
    score = [float(x) for x in score]
    if not score or any(not 0 <= x <= 10 for x in score):
        raise ValueError(f"Invalid scores {score} in judge output: {text!r}")
    return score


def load_benchmark(lang, data_dir=None):
    data_dir = os.path.abspath(os.path.expanduser(os.fspath(data_dir or DATA_DIR)))
    with open(os.path.join(data_dir, "metadata.jsonl"), encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    for item in items:
        item["image"] = os.path.join(data_dir, item["image"])
        item["instruction"] = item[f"instruction_{lang}"]
    return items


def find_prediction(pred_dir, key):
    """Prefer `<key>.png`; also accept `<key>_<suffix>.png` (alpha-only `*.a.*.png` files are ignored)."""
    exact = os.path.join(pred_dir, f"{key}.png")
    if os.path.isfile(exact):
        return exact
    candidates = sorted(p for p in glob.glob(os.path.join(pred_dir, f"{glob.escape(key)}_*.png"))
                        if not re.search(r"\.a\.\d+\.png$", p))
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous predictions for {key}: {candidates}. Keep exactly one, or name it {key}.png")
    return candidates[0] if candidates else None


# ----------------------------------------------------------------------------- judge


class Qwen3VLJudge:
    def __init__(self, model_path, dtype=torch.float16, max_new_tokens=512):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.device = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=dtype, device_map=self.device
        ).eval()
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.max_new_tokens = max_new_tokens

    @torch.no_grad()
    def generate(self, images, prompt):
        messages = [{
            "role": "user",
            "content": [{"type": "image", "image": img} for img in images] + [{"type": "text", "text": prompt}],
        }]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.device)
        generated_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    def evaluate(self, source, edited, instruction, max_retries=5):
        """Return (SC, PQ, TC, Overall). Re-generates with a new seed if the output cannot be parsed."""
        sc_prompt = SEMANTIC_CONSISTENCY_PROMPT.replace("<instruction>", instruction)
        tc_prompt = TRANSPARENCY_CONSISTENCY_PROMPT.replace("<instruction>", instruction)
        for attempt in range(max_retries):
            set_seed(42 + attempt + 1)
            try:
                sc = min(parse_score(self.generate([source, edited], sc_prompt)))
                pq = min(parse_score(self.generate([edited], PERCEPTUAL_QUALITY_PROMPT)))
                tc = min(parse_score(self.generate([source, edited], tc_prompt)))
                return sc, pq, tc, (sc * pq * tc) ** (1 / 3)
            except ValueError as e:
                print(f"[attempt {attempt + 1}/{max_retries}] {e}")
        raise RuntimeError(f"Failed to get valid scores after {max_retries} attempts")


# ----------------------------------------------------------------------------- main


def summarize(output_dir):
    results = []
    for path in sorted(glob.glob(os.path.join(output_dir, "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            results.extend(json.loads(line) for line in f if line.strip())
    print(f"Result dir: {output_dir}")
    print(f"Number of results: {len(results)}")
    if not results:
        return {}
    summary = {k: sum(r[k] for r in results) / len(results) for k in SCORE_KEYS}
    summary["num_samples"] = len(results)
    for k in SCORE_KEYS:
        print(f"  {k:<20s} {summary[k]:.4f}")
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description="TransEditBench evaluation")
    parser.add_argument("--data_dir", type=str, default=DATA_DIR,
                        help="Dataset directory containing metadata.jsonl and images/ (default: data/ beside eval.py)")
    parser.add_argument("--pred_dir", type=str, help="Directory of edited RGBA images named <key>.png")
    parser.add_argument("--lang", type=str, default="en", choices=["en", "zh"])
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--judge_model", type=str, default="Qwen/Qwen3-VL-32B-Instruct",
                        help="HF hub id or local path of the Qwen3-VL judge")
    parser.add_argument("--resolution", type=int, default=512,
                        help="Images are resized to ~resolution^2 pixels (keeping source aspect ratio) before judging")
    parser.add_argument("--max_retries", type=int, default=5)
    parser.add_argument("--summarize", action="store_true", help="Only aggregate existing results in output_dir")
    args = parser.parse_args()

    if args.summarize:
        summarize(args.output_dir)
        return
    assert args.pred_dir, "--pred_dir is required unless --summarize is set"

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{rank}.jsonl")

    items = load_benchmark(args.lang, args.data_dir)[rank::world_size]
    done = set()
    if os.path.exists(out_path):  # resume
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(line)["key"] for line in f if line.strip()}

    judge = Qwen3VLJudge(args.judge_model)
    missing = []
    with open(out_path, "a", encoding="utf-8") as fout:
        for i, item in enumerate(items):
            if item["key"] in done:
                continue
            edited_path = find_prediction(args.pred_dir, item["key"])
            if edited_path is None:
                missing.append(item["key"])
                continue
            w, h = Image.open(item["image"]).size
            size = calculate_dimensions(args.resolution ** 2, w / h)
            source, edited = prepare_image(item["image"], size), prepare_image(edited_path, size)
            try:
                sc, pq, tc, overall = judge.evaluate(source, edited, item["instruction"], args.max_retries)
            except RuntimeError as e:
                print(f"Skip {item['key']}: {e}")
                continue
            result = {
                "key": item["key"],
                "source_image": item["image"],
                "edited_image": edited_path,
                "instruction": item["instruction"],
                "semantics_score": sc,
                "quality_score": pq,
                "transparency_score": tc,
                "overall_score": overall,
            }
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"[rank {rank}] {i + 1}/{len(items)} {item['key']} SC={sc:.1f} PQ={pq:.1f} TC={tc:.1f} "
                  f"O={overall:.3f} | {item['instruction']}")

    if missing:
        print(f"[rank {rank}] WARNING: {len(missing)} predictions not found in {args.pred_dir}, e.g. {missing[:5]}")
    if world_size == 1:
        summarize(args.output_dir)


if __name__ == "__main__":
    main()
