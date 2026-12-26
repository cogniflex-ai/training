# Cogniflex Training

[![Hugging Face](https://img.shields.io/badge/Hugging_Face-cogniflex-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/cogniflex)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![Service](https://img.shields.io/badge/GitHub-cogniflex--ai%2Fservice-181717?logo=github)](https://github.com/cogniflex-ai/service)

Research workspace for exploring, training, and evaluating Cogniflex AI-content detection models. Nothing here runs in production: trained weights are published to [Hugging Face](https://huggingface.co/cogniflex) and served by [cogniflex-ai/service](https://github.com/cogniflex-ai/service).

Related repositories: [service](https://github.com/cogniflex-ai/service) | [extension](https://github.com/cogniflex-ai/extension) | [website](https://github.com/cogniflex-ai/website) | [training](https://github.com/cogniflex-ai/training) | [Hugging Face](https://huggingface.co/cogniflex)

## Models

All current models run on CPU and are released under Apache-2.0 on [Hugging Face](https://huggingface.co/cogniflex).

| Family | Model | Detects | Benchmark AUROC | CPU time* |
|---|---|---|---:|---:|
| **Litmus** | [litmus-text-en](https://huggingface.co/cogniflex/litmus-text-en) | English text | 0.998 | 533 ms |
| | [litmus-text-lite-en](https://huggingface.co/cogniflex/litmus-text-lite-en) | English text, faster | 0.998 | 332 ms |
| **Sepia** | [sepia-image](https://huggingface.co/cogniflex/sepia-image) | Images | 0.959 | 315 ms |
| | [sepia-image-lite](https://huggingface.co/cogniflex/sepia-image-lite) | Images, faster | 0.938 | 96 ms |
| **Sienna** | [sienna-image](https://huggingface.co/cogniflex/sienna-image) | Images, smallest | 0.888 | 45 ms |

\* median per input on 2 threads. Text and image scores come from different benchmarks; compare them only within one modality.

Pick `litmus-text-en` for text and `sepia-image` for images. Use the `lite` variants when latency matters more than accuracy. `sienna-image` is kept as a lightweight baseline.

### All published versions

| Model | Architecture | Training data | Recorded result |
|---|---|---|---|
| [litmus-text-en](https://huggingface.co/cogniflex/litmus-text-en/tree/v1.0) v1.0 | DeBERTa-v3-base + custom head | Text detector v2 mix (148,960 texts) | Core AUROC 0.998, TPR 98.4% @ 1% FPR |
| [litmus-text-lite-en](https://huggingface.co/cogniflex/litmus-text-lite-en/tree/v2.0) v2.0 | RoBERTa-base + custom head | Text detector v2 mix (148,960 texts) | Core AUROC 0.998, TPR 97.1% @ 1% FPR |
| [litmus-text-lite-en](https://huggingface.co/cogniflex/litmus-text-lite-en/tree/v1.0) v1.0 | RoBERTa-base + custom head | [AI vs Human Text](https://www.kaggle.com/datasets/shanegerami/ai-vs-human-text) (97,447 texts) | F1 0.994 in-dist, core AUROC 0.786 |
| [sepia-image](https://huggingface.co/cogniflex/sepia-image/tree/v1.0) v1.0 | PE-Core ViT-B/16 (224x224) | Image detector v2 pool (~142,000 images) | AUROC 0.959, TPR 83.6% @ 5% FPR |
| [sepia-image-lite](https://huggingface.co/cogniflex/sepia-image-lite/tree/v1.0) v1.0 | PE-Core ViT-S/16 (224x224) | Image detector v2 pool (~142,000 images) | AUROC 0.938, TPR 77.1% @ 5% FPR |
| [sienna-image](https://huggingface.co/cogniflex/sienna-image/tree/v2.0) v2.0 | ResNet-18 (224x224) | Image detector v2 pool (~142,000 images) | AUROC 0.888, TPR 58.3% @ 5% FPR |
| [sienna-image](https://huggingface.co/cogniflex/sienna-image/tree/v1.0) v1.0 | Two ResNet-18 (face / non-face) | [Tiny GenImage](https://www.kaggle.com/datasets/yangsangtai/tiny-genimage) + [DeepDetect 2025](https://www.kaggle.com/datasets/ayushmandatta1/deepdetect-2025) | 93.1% / 88.1% in-dist acc, AUROC 0.588 |

In-distribution numbers were measured on held-out splits of the training datasets and should not be compared to out-of-distribution benchmark scores. See each model card on Hugging Face for full details. There is no video model yet (early experiments live in `utils/video_utils/`).

## Structure

- `notebooks/` - exploration, training, and optimization notebooks (v1 image/text models)
- `text_v2/` - English text detector v2: benchmark, OpenRouter generation, Kaggle training, evaluation
- `image_v2/` - image detector v2: benchmark, paired generations, Kaggle training, evaluation
- `utils/` - data loading, training, and visualization helpers
- `prod_utils/` - model utilities prepared for the inference service
- `workflow_model/` - validation script for trained models
- `docs/` - detailed training reports

## Text detector v2

Scripts in `text_v2/`; heavy steps run as private Kaggle kernels (`text_v2/kaggle/*`). Full report: [docs/litmus-text-training.md](docs/litmus-text-training.md).

1. `kaggle/build_raid` and `kaggle/build_pool` - filter public corpora into human pools and labelled extras
2. `make_jobs.py` + `generate.py` - generate AI counterparts via OpenRouter (`OPENROUTER_TOKEN`) from matched titles
3. `make_bench.py` - assemble the held-out benchmark
4. `kaggle/build_human2` - add pre-2022 human text, dropping chunks sharing an 8-gram with the benchmark
5. `kaggle/train` - fine-tune (`python push.py <run> CFX_BASE=<encoder>`) and score the benchmark
6. `evaluate.py` / `static_scores/` / `fusion.py` / `cpu_latency.py` - evaluate, fit score fusion, and measure CPU latency

Text is whitespace-flattened before tokenization in both training and serving so paragraph layout is not a false AI cue.

| Dataset | Use | License |
|---|---|---|
| [RAID](https://huggingface.co/datasets/liamdugan/raid) | training (clean, paraphrase, synonym) | MIT |
| [MAGE](https://huggingface.co/datasets/yaful/MAGE) | training (labels inverted in source) | Apache-2.0 |
| [rasbt/human-vs-ai-50k](https://huggingface.co/datasets/rasbt/human-vs-ai-50k) | training (Kimi rows dropped) | mixed |
| [AESLC](https://huggingface.co/datasets/Yale-LILY/aeslc), [ELI5](https://huggingface.co/datasets/sentence-transformers/eli5), [Amazon polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity) | human prompts and text | unknown, Apache-2.0 |
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (2019/2021), [CNN/DailyMail](https://huggingface.co/datasets/abisee/cnn_dailymail), [XSum](https://huggingface.co/datasets/EdinburghNLP/xsum), [PG-19](https://huggingface.co/datasets/emozilla/pg19), [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), [WritingPrompts](https://huggingface.co/datasets/euclaise/writingprompts), [arXiv abstracts 2021](https://huggingface.co/datasets/gfissore/arxiv-abstracts-2021), [arXiv](https://huggingface.co/datasets/ccdv/arxiv-summarization) / [PubMed](https://huggingface.co/datasets/ccdv/pubmed-summarization) | pre-2022 human text | ODC-By, Apache-2.0, unknown, CC-BY-SA |
| OpenRouter generations | ~3.5k train / ~1.1k bench AI texts (4 models bench-only) | generated |
| [TextSight 2026](https://huggingface.co/datasets/textsightai/ai-text-detection-benchmark-2026), [SemEval-2024 Task 8](https://huggingface.co/datasets/d0rj/SemEval2024-task8), [20 Newsgroups](https://huggingface.co/datasets/SetFit/20_newsgroups), [ASAP](https://huggingface.co/datasets/llm-aes/asap-7-original) | benchmark only | per source |

## Image detector v2

Scripts in `image_v2/`; heavy steps run as private Kaggle kernels (`image_v2/kaggle/push.py`). Full report: [docs/sepia-image-training.md](docs/sepia-image-training.md).

| Dataset | Use | License |
|---|---|---|
| [Frontier Synthetic Images 2026](https://huggingface.co/datasets/Thermostatic/frontier-synthetic-images-2026), [CommunityForensics](https://huggingface.co/datasets/OwensLab/CommunityForensics), [Midjourney v6](https://huggingface.co/datasets/brivangl/midjourney-v6-llava), [FLUX-Reason-6M](https://huggingface.co/datasets/LucasFang/FLUX-Reason-6M), [DALL-E 3](https://huggingface.co/datasets/OpenDatasets/dalle-3-dataset), [Nano Banana](https://huggingface.co/datasets/bitmind/nano-banana) | training, AI | Apache-2.0, CDLA-Permissive-2.0, CC BY 4.0, MIT, CC0 |
| [CommonCatalog CC BY](https://huggingface.co/datasets/common-canvas/commoncatalog-cc-by), [Open Images](https://huggingface.co/datasets/finedet/openimages), [PD12M](https://huggingface.co/datasets/Spawning/PD12M), [Megalith CC0](https://huggingface.co/datasets/Spawning/megalith-cc0), [StockImages-CC0](https://huggingface.co/datasets/KoalaAI/StockImages-CC0), [Openclipart](https://huggingface.co/datasets/nyuuzyou/openclipart), [webui](https://huggingface.co/datasets/ronantakizawa/webui) | training, real | CC BY, CC BY 4.0, CDLA-Permissive-2.0, CC0, MIT |
| [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake), [So-Fake-OOD](https://huggingface.co/datasets/saberzl/So-Fake-OOD), [CommunityForensics-Eval](https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval), [WikiArt](https://huggingface.co/datasets/huggan/wikiart), [Unsplash Lite](https://huggingface.co/datasets/1aurent/unsplash-lite), [DOCCI](https://huggingface.co/datasets/google/docci) | benchmark only | per source |
| OpenRouter and Codex generations | 281 paired benchmark images from 11 models + Codex | generated |

## Getting started

Requires [uv](https://docs.astral.sh/uv/). Datasets and trained weights are not stored in Git.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
```

## Shipping a model

1. Train, evaluate, and export weights (`.safetensors` preferred).
2. Publish weights and model card to [Hugging Face](https://huggingface.co/cogniflex).
3. Update the detector code and pinned revision in [cogniflex-ai/service](https://github.com/cogniflex-ai/service/blob/master/inference/README.md#updating-a-model).
