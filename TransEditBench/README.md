# TransEditBench

TransEditBench is a benchmark for **instruction-based editing of transparent images**. It contains **556 source images**, each paired with an **English** and a **Chinese** editing instruction. The two language tracks share the same images and are evaluated separately.

The evaluator uses **Qwen3-VL-32B-Instruct** to score semantic consistency (SC), perceptual quality (PQ), and transparency consistency (TC). All scores range from 0 to 10; higher is better.

The dataset is hosted separately at [Qwen/TransEditBench](https://huggingface.co/datasets/Qwen/TransEditBench). The evaluation code is located in `TransEditBench/` at the root of [QwenLM/Qwen-Image-Layered](https://github.com/QwenLM/Qwen-Image-Layered).

## Code layout

```text
TransEditBench/
├── README.md
├── requirements.txt
└── eval.py
```

Use `--data_dir` to select the dataset directory containing `metadata.jsonl` and `images/`. If the option is omitted, the evaluator keeps the original behavior and reads `data/` beside `eval.py`. Judge weights and model predictions are downloaded or generated separately.

## Dataset format

The selected data directory's `metadata.jsonl` is UTF-8 JSON Lines, with one sample per line:

```json
{"key": "fbdd7d58-19b2-465b-a6ae-c63227b25b64", "image": "images/fbdd7d58-19b2-465b-a6ae-c63227b25b64.png", "instruction_en": "Remove the sunglasses from the woman's face", "instruction_zh": "去掉女人脸上的太阳镜"}
```

| Field | Meaning |
|---|---|
| `key` | Unique UUID v4 sample identifier; also the prediction filename stem. |
| `image` | Source image path relative to `--data_dir`. |
| `instruction_en` | English editing instruction. |
| `instruction_zh` | Chinese editing instruction. |

Image filenames and sample identifiers are anonymized. Original names and identifier mappings are not included. Source pixels, transparency, and color profiles have been preserved while identifying embedded text and EXIF/XMP metadata have been removed.

Load source images with an image decoder such as `PIL.Image.open(...).convert("RGBA")`. Source filenames retain the `.png` suffix; 518 files contain PNG data and 38 contain WebP data, which Pillow detects from their contents. Prediction images must be saved as RGBA PNG files.

## Installation

The recorded evaluation environment uses **Python 3.12.3** and the direct dependency versions pinned in `requirements.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Evaluation requires a CUDA-capable GPU and a compatible PyTorch/CUDA installation. The judge is loaded in float16; its weights alone require approximately 64 GB of memory. An 80 GB GPU is recommended to leave room for inference. Each worker loads the entire judge on one GPU; adding workers does not split the model across GPUs.

By default, the evaluator loads [`Qwen/Qwen3-VL-32B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) from the Hugging Face Hub. To use a local copy, pass `--judge_model /path/to/Qwen3-VL-32B-Instruct`.

## Download the dataset

Install the dependencies above, then download the dataset separately from the code:

```bash
hf download Qwen/TransEditBench --repo-type dataset --local-dir "$HOME/datasets/TransEditBench"
export TRANSEDITBENCH_DATA="$HOME/datasets/TransEditBench/data"
```

The directory passed to `--data_dir` must directly contain `metadata.jsonl` and `images/`; pass the downloaded `data/` subdirectory, not the dataset repository root. You can also point `TRANSEDITBENCH_DATA` to an existing local copy.

## Generate predictions

For each metadata row:

1. Open `<data_dir>/<image>` and retain its alpha channel.
2. Apply `instruction_en` or `instruction_zh` using your image-editing model.
3. Save the edited image as `<prediction_directory>/<key>.png` in RGBA mode.

Use separate prediction directories for English and Chinese, for example:

```text
predictions/
├── en/
│   └── fbdd7d58-19b2-465b-a6ae-c63227b25b64.png
└── zh/
    └── fbdd7d58-19b2-465b-a6ae-c63227b25b64.png
```

Each language track should contain 556 predictions. Save transparency in the alpha channel; the evaluator adds a checkerboard for the judge itself.

The evaluator prefers the exact filename `<key>.png`. If it is absent, it also accepts a single `<key>_<suffix>.png` file. Multiple matching alternatives cause an error. Alpha-only files ending in `.a.<number>.png` are excluded from suffix matching.

## Evaluate

Run the following commands from `TransEditBench/` after setting `TRANSEDITBENCH_DATA` as shown above.

### Single GPU

```bash
python eval.py --data_dir "$TRANSEDITBENCH_DATA" --pred_dir predictions/en --lang en --output_dir results/run_en
python eval.py --data_dir "$TRANSEDITBENCH_DATA" --pred_dir predictions/zh --lang zh --output_dir results/run_zh
```

Single-worker evaluation automatically writes `summary.json` when it finishes.

### Multiple GPUs

```bash
torchrun --standalone --nproc_per_node=8 eval.py \
  --data_dir "$TRANSEDITBENCH_DATA" --pred_dir predictions/en --lang en --output_dir results/run_en
python eval.py --output_dir results/run_en --summarize

torchrun --standalone --nproc_per_node=8 eval.py \
  --data_dir "$TRANSEDITBENCH_DATA" --pred_dir predictions/zh --lang zh --output_dir results/run_zh
python eval.py --output_dir results/run_zh --summarize
```

Set `--nproc_per_node` to the number of available GPUs that can each hold the judge. Workers process separate sample shards and write separate `<rank>.jsonl` files; run `--summarize` after all workers finish.

### Options

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | `data/` beside `eval.py` | Dataset directory containing `metadata.jsonl` and `images/`. |
| `--pred_dir` | Required for scoring | Directory containing prediction images. |
| `--lang` | `en` | Instruction language: `en` or `zh`. |
| `--output_dir` | Required | Directory for per-sample results and summary. |
| `--judge_model` | `Qwen/Qwen3-VL-32B-Instruct` | Judge model identifier or local directory. |
| `--resolution` | `512` | Approximate square-root image area used by the judge. |
| `--max_retries` | `5` | Maximum attempts to obtain parseable judge scores. |
| `--summarize` | Off | Aggregate existing result JSONL files without loading the judge. |

## Metrics

Source and prediction images are resized to the same dimensions using the source aspect ratio, targeting approximately `512²` pixels by default. Width and height are rounded to multiples of 32. Both images are composited onto a gray checkerboard before judging.

| Metric | Judge inputs | Definition |
|---|---|---|
| **SC**: Semantic Consistency | Source, prediction, editing instruction | Minimum of instruction-following and avoidance-of-overediting scores. |
| **PQ**: Perceptual Quality | Prediction | Minimum of naturalness and artifact-quality scores. |
| **TC**: Transparency Consistency | Source, prediction, editing instruction | Transparency preservation, including regions, edges, and semitransparent details. |
| **Overall** | SC, PQ, TC | Per-sample geometric mean: `(SC * PQ * TC) ** (1/3)`. |

Each reported metric is the arithmetic mean of the corresponding per-sample scores. In particular, the reported Overall is the **mean of the per-sample geometric means**, rather than the geometric mean of the three aggregate metrics.

`summary.json` contains:

```text
semantics_score
quality_score
transparency_score
overall_score
num_samples
```

Per-sample `<rank>.jsonl` records include the UUID key, source and prediction paths, editing instruction, and four scores.

## Coverage, resuming, and reproducibility

- Report English and Chinese scores separately, together with `num_samples`. A complete run has **556 scored samples per language**.
- Missing predictions and samples that fail judge-score parsing after all retries are skipped. They are not assigned zero and are not included in the average. Review logs and coverage before reporting benchmark scores.
- An existing `<rank>.jsonl` is resumed by skipping its recorded keys. Resume only with the same dataset, predictions, language, judge, settings, and worker count. Use a new output directory when any of these change.
- Summarization reads every `*.jsonl` in the output directory without deduplicating keys. Keep one result per sample and do not place backup or unrelated JSONL files there.
- The evaluator uses a seed of 43 for the first attempt and increments it for retries. Generation otherwise inherits the judge checkpoint's generation configuration. The reference configuration uses sampling (`do_sample=true`, `temperature=0.7`, `top_p=0.8`, `top_k=20`) with at most 512 new tokens per judge response.
- For comparisons, record the dataset checksums, model revision, software versions, GPU/CUDA environment, language, and evaluation settings. Fixed seeds do not guarantee identical scores across different environments or implementations.

## Citation

If you use TransEditBench in your research, please cite:

```bibtex
@inproceedings{yin2026qwen,
  title={Qwen-Image-Layered 1.5: Unified Image Generation and Editing with Native Transparency Awareness},
  author={Yin, Shengming and Zhang, Zekai and Xu, Yixian and Gao, Kaiyuan and Wang, Zhendong and Jiang, Lihan and Tang, Ningyuan and Wu, Tianhe and Chen, Xiaoyue and Zhang, Yanran and others},
  booktitle={Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  pages={54711--54723},
  year={2026}
}
```
