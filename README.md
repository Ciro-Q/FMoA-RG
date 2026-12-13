# FMoA-RG

FMoA-RG generates English reports from visible–infrared (VIF), multi-focus (MFF), and multi-exposure (MEF) image pairs.

## Setup

Run all commands from the repository root. Install PyTorch and a matching torchvision build for your hardware, then install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

Fusion training requires CUDA. Inference requires a compatible trained FMoA-RG checkpoint, a trained STRL checkpoint, and access to the configured CLIP weights and Qwen API. Initial fusion training also requires the [ViT-L/16 MAE checkpoint](https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_large_ganloss.pth). Set the API key in your shell.

```bash
export DASHSCOPE_API_KEY="your_key"
```

In PowerShell, use `$env:DASHSCOPE_API_KEY = "your_key"`. Keyword extraction and report generation share `VLM_MODEL` and `VLM_BASE_URL`.

## Data and splits

Point `data_root` in the fusion configuration at your local data directory. The paths in [the split manifest](data_splits/dataset_splits.json) are relative to this directory.

```text
data/
  MSRS/
  MFI-WHU/
  EDMF/
```

Use the paths recorded in the manifest, including any upstream MSRS train/test folder names. The record's `split` field determines the FMoA-RG split. EDMF preserves its A/B order.

| Scenario | Dataset | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| VIF | [MSRS](https://github.com/Linfeng-Tang/MSRS) | 1,044 | 100 | 300 |
| MFF | [MFI-WHU](https://github.com/HaoZhang1018/MFI-WHU) | 75 | 11 | 34 |
| MFF | [EDMF](https://github.com/stywmy/EDMF) | 595 | 89 | 266 |

The public test split contains 600 image pairs: 300 for VIF and 300 for MFF.

PowerGrid-MEF and its split information are not publicly available due to data privacy requirements.

Download the public images from the dataset links above. Keep the MSRS `train/` and `test/` folders, the MFI-WHU `source_2/` (A), `source_1/` (B) and `full_clear/` folders, and the EDMF `Source_A/` and `Source_B/` folders under their respective dataset roots.

## Source descriptions and keywords

Our annotations for the three public datasets are organized by [train](annotations/train), [validation](annotations/val) and [test](annotations/test). Join each JSONL record to the split manifest by `sample_id`. A and B follow the image paths in the manifest.

| Dataset | Image pairs | Descriptions for both images | Keywords for both images |
| --- | ---: | ---: | ---: |
| MSRS | 1,444 | 1,443 | 1,444 |
| MFI-WHU | 120 | 119 | 119 |
| EDMF | 950 | 50 | 950 |

- `source_descriptions.jsonl` contains paired English descriptions in `source_a_groundtruth` and `source_b_groundtruth`. The 50 EDMF pairs have model-generated captions (Qwen3.8-Flash). Two [single-source descriptions](annotations/train/partial_descriptions.jsonl) and the [MFI-WHU all-in-focus annotations](annotations/mfi_whu_reference.jsonl) are provided separately.
- `report_keywords.jsonl` contains `source_a_keywords` and `source_b_keywords`. An empty list marks the missing source A keywords for `mfiwhu_51`. The fusion stage also needs the CLIP feature cache generated below.

## Prepare source-bound keywords

The default model for extraction and report generation is `qwen3.8-flash`.

```bash
python scripts/image_keyword_pipeline.py prepare --input-json data_splits/dataset_splits.json --image-root data --split test --output runs/test/images.json
python scripts/image_keyword_pipeline.py extract --input runs/test/images.json --image-root data --output runs/test/candidates.json --resume
python scripts/image_keyword_pipeline.py filter --input runs/test/candidates.json --image-root data --fusion-config FG-MoA/config/predict.yaml --output-dir runs/test/keywords
```

For training, use `--split train` and the corresponding `runs/train/` paths. For validation, use `--split val` and `runs/val/`. The default CLIP model is `openai/clip-vit-base-patch32` with 512-dimensional text features. Use the same model in keyword filtering and fusion. To use an existing local CLIP model, set `ftem.clip_model_name` to its directory and pass the same directory via `--clip-local-dir` with `--local-files-only` during filtering. The default cosine threshold is 0.20. The filter keeps at most eight phrases per source.

The filter writes `keywords.json` and `keywords_text_features.pt` for fusion, and `report_keywords.jsonl` for STRL and reporting. Keep the JSON and corresponding feature cache together.

## Fuse images

Set `data_root`, `split_json`, and `keyword_dir` in the chosen YAML configuration. For inference, set `checkpoint` to your full FMoA-RG checkpoint and `result_path` to the desired fused-image directory. The default checkpoint path is `weights/fmoa_rg.pth`.

```bash
python FG-MoA/main_predict.py --config_path FG-MoA/config/predict.yaml
```

## Train the fusion model

Joint training requires all three scenarios. Add your own MEF training pairs to a local copy of the manifest before preparing the training keywords. Set `pretrain_weight_path` in `train.yaml` to the MAE checkpoint. Joint training freezes the pretrained backbone and uses cached CLIP text features. Fine-tuning loads the joint checkpoint, unfreezes the visual backbone except for the fixed positional embeddings, and adds frozen CLIP image evidence with weight 1.0.

```bash
python FG-MoA/main_train.py --config_path FG-MoA/config/train.yaml
python FG-MoA/main_train.py --config_path FG-MoA/config/finetune.yaml
```

By default, fine-tuning reads `runs/train/fusion/checkpoint-14-FMoA-RG.pth`. To use the final model, set `checkpoint` in `predict.yaml` to `runs/finetune/fusion/checkpoint-4-FMoA-RG.pth`.

## Select a policy and generate reports

Use an existing STRL checkpoint or train one with the paired descriptions and matching keywords. STRL derives weak labels from the descriptions and learns from the keywords. By default, the selector reserves 10% of the supplied training records for validation and saves the final epoch. Inference requires only the trained selector, keywords and fused images.

The example below uses the 1,117 public training pairs with both descriptions and the 600 public test pairs (VIF and MFF).

```bash
python train_strl.py --input-json annotations/train/source_descriptions.jsonl --keywords annotations/train/report_keywords.jsonl --policy-path weights/relation_policy_selector.pt
python generate_reports.py --keywords annotations/test/report_keywords.jsonl --fused-dir runs/test/fused --policy-path weights/relation_policy_selector.pt --output runs/test/reports.jsonl --resume
```

For all three scenarios, supply paired training descriptions for VIF, MFF and MEF, and use the filtered keyword files `runs/train/keywords/report_keywords.jsonl` and `runs/test/keywords/report_keywords.jsonl` from the keyword pipeline.

The report generator expects a fused image at `<fused-dir>/<label>/<sample_id>.png` for every keyword record. Each output line contains a sample ID, scenario, dataset, selected policy, report and request fingerprint. `--resume` skips completed requests with matching inputs. The defaults are temperature 0.2 and at most 220 output tokens.
