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
| VIF | MSRS | 1,044 | 100 | 300 |
| MFF | MFI-WHU | 75 | 11 | 34 |
| MFF | EDMF | 595 | 89 | 266 |

The public test split contains 600 image pairs: 300 for VIF and 300 for MFF.

PowerGrid-MEF and its split information are not publicly available due to data privacy requirements.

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

Use an existing trained STRL checkpoint or train one separately from the training split. The input descriptions are JSONL records keyed by `sample_id`, with a scenario `label` and two description fields, `source_a_groundtruth` and `source_b_groundtruth`. Match the source order in the manifest. Each description must have a matching training keyword record. STRL derives weak labels from the descriptions and learns from the filtered keywords. By default, the selector reserves 10% of the supplied training records for validation and saves the final epoch. Inference requires only the trained selector, filtered keywords and fused images.

```bash
python train_strl.py --input-json training_source_descriptions.jsonl --keywords runs/train/keywords/report_keywords.jsonl --policy-path weights/relation_policy_selector.pt
python generate_reports.py --keywords runs/test/keywords/report_keywords.jsonl --fused-dir runs/test/fused --policy-path weights/relation_policy_selector.pt --output runs/test/reports.jsonl --resume
```

The report generator expects a fused image at `<fused-dir>/<label>/<sample_id>.png` for every keyword record. Each output line contains a sample ID, scenario, dataset, selected policy, report and request fingerprint. `--resume` skips completed requests with matching inputs. The defaults are temperature 0.2 and at most 220 output tokens.
