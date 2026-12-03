# EchoRisk

Training and inference pipeline that fine-tunes an improved DINOv2 (ViT-B/14 backbone + task-expert LoRA adapters + feature distillation) on cardiac ultrasound DICOM videos.

| Task | Target | Metric |
| --- | --- | --- |
| Task 1 | LVEF regression | MAE / RMSE / Pearson r |
| Task 2 | GLS-based LV dysfunction classification | AUC-ROC |
| Task 3 | Cardiotoxicity (TOX) classification | `echorisk_eval.score_task3` |

## 1. Setup

1. **Dependencies** — `pip install -r dino_v2/requirements.txt`.
2. **Compute** — single GPU with distillation only (`optim_distill.distill: true`); the model classes define neither a distributed nor a non-distill branch.
3. **Paths** — `sys.path` (for `echorisk_eval`) and `args.config_file` are derived from each script's own location, so they need no editing. What does need editing:
   - the GPU index: `os.environ["CUDA_VISIBLE_DEVICES"]` and `torch.cuda.set_device(0)` at the top of every entry script;
   - the `/path/to/echorisk/...` placeholders in the three YAMLs (`train.csv_file`, `train.output_dir`, `student.pretrained_weights`, `student.task12_checkpoint_path`, `inference.task*_checkpoint_path`);
   - the data roots in the same YAMLs: `train.dicom_root`, `train.indices_root`, `train/evaluation.label_csv_path`, `train/evaluation.labelLVEF_csv_path` (the `/mnt/d/EchoRisk/...` values are just the original author's disk layout).
4. **Backbone weights** — place `dinov2_vitb14_pretrain.pth` (the official DINOv2 ViT-B/14 checkpoint) at the path set in `student.pretrained_weights`. Every entry point (training and inference) loads it unconditionally while building the model, so the file must always exist.

> All `python -m dinov2.train.xxx` commands must be run from the `dino_v2/` directory.

## 2. Data and Config

The inputs are the EchoRisk challenge release (Task 1–3 DICOMs plus the label CSVs). Training data is fully described by the `train.*` keys of the YAML; validation and inference use `evaluation.*` / `inference.*` with the same frame and cycle counts.

| Key | Meaning |
| --- | --- |
| `train.csv_file` | Per-video view / keyframe index CSV |
| `train.dicom_root` | Training DICOM root |
| `train.indices_root` | Pre-extracted frame shards (`<patient_id>/<timepoint>/group_0..9.pth`), see below |
| `train.label_csv_path` / `train.labelLVEF_csv_path` | GLS/TOX labels, Task 1 LVEF labels |
| `train.num_frames_per_cycle` / `train.max_cycles` | Frames per cardiac cycle and cycles (default 16 / 2) |
| `train.output_dir` | Output directory, supports the `{exp_name}` placeholder |

**Input contract** — DICOMs live at `<dicom_root>/<patient_id>/<timepoint>/` and the two views are paired by the `_A2C` / `_A4C` substring in the filename (validation and inference discover samples by scanning that tree, not by reading a CSV). `label_csv_path` needs `patient_id,timepoint,lv_dysfunction` (`cardiotoxicity` for Task 3); `labelLVEF_csv_path` needs `patient_id,timepoint,lvef,biomarker_elevated`. These column names are hard-coded — a missing column silently drops the labels instead of raising.

**ED/ES index CSVs** — the four root-level `*_pred_ed_es.csv` files hold the predicted end-diastole / end-systole frame indices per video (`patient_id`, `timepoint`, `video_a4c`, `a4c_pred_ed_idx`, `a4c_pred_es_idx`, and the `a2c` counterparts), produced by the upstream view-recognition model:

| File | Use |
| --- | --- |
| `task2_train_pred_ed_es.csv` | Training indices for Task 1 & 2, wired to `train.csv_file` in `vitb14_echorisk_repeat.yaml` / `vitb14_echorisk.yaml` |
| `task3_train_pred_ed_es.csv` | Training indices for Task 3, wired to `train.csv_file` in `vitb14_echorisk_task3.yaml` |

ED/ES indices are **training-only**: the shard builder and the offline training dataset read these columns, while validation (`evaluation.dicom_root`) and inference (`inference.dicom_root`) discover videos by scanning the DICOM tree and sample frames blind — neither reads ED/ES, and the shipped `*_val_pred_ed_es.csv` files (plus `evaluation.csv_file`) are never opened.

**Frame shards (required before training)** — the trainer never decodes DICOM. It reads pre-extracted tensors from `train.indices_root/<patient_id>/<timepoint>/group_0..9.pth`, so build them once from the `train.csv_file` / `train.dicom_root` already set in the YAML:

```bash
# Task 1 & 2 shards -> train.indices_root of vitb14_echorisk.yaml
# (vitb14_echorisk_repeat.yaml uses the same CSV and shard path, so one build serves Step 1 and Step 2)
python -m dinov2.utils.extract_keyframes_multi_group

# Task 3 shards -> vitb14_echorisk_task3.yaml's train.indices_root
python -m dinov2.utils.extract_keyframes_multi_group_task3
```

Each patient gets 10 groups (tight ED/ES, jittered cycles, and inference-style blind sampling) with `train.num_frames_per_cycle` frames per cycle and up to `train.max_cycles` cycles; rerunning skips patients whose 10 groups are already complete. Validation and inference decode DICOM online and need no shards.

## 3. Training

The three entry points depend on each other — run them in order:

```bash
# Step 1 - Task 1 & 2 (vitb14_echorisk_repeat.yaml, num_classes=16)
python -m dinov2.train.train_echorisk_repeat

# Step 2 - Task 1 & 2 weights consumed by Task 3 (vitb14_echorisk.yaml, num_classes=2)
python -m dinov2.train.train_echorisk

# Step 3 - Task 3 (vitb14_echorisk_task3.yaml, loads the Step 2 checkpoint)
python -m dinov2.train.train_echorisk_task3
```

- The 16-class setup in Step 1 is intentional: the Task 2 GLS score is taken as `softmax(logits)[:, 1]` of the 16-class `gls_classifier`.
- Step 3 needs **two** weight files: `student.pretrained_weights` (ViT-B/14 backbone, see Setup) and `student.task12_checkpoint_path` (Step 2 output, loaded with `strict=False` so the new TOX head stays randomly initialized). It cannot run standalone — the task12 path goes straight into `torch.load`, with no existence check.
- Outputs land in `train.output_dir/{exp_name}`: `model_*.pth`, `last_checkpoint`, TensorBoard logs, and a `logs/official_val_raw_metrics.csv` row appended at every evaluation; `evaluation.eval_period_iterations` controls the cadence.
- Validation is **online** like inference: it reuses the inference dataset classes (scans `evaluation.dicom_root`, blind equidistant frames, no ED/ES). On top of that it averages **5 TTA passes** per exam (mean logits for the classifiers, mean LVEF) before scoring with `echorisk_eval`; the standalone inference scripts run a single pass. Frame offsets are random, so scores vary slightly between runs.
- Common knobs: `train.batch_size_per_gpu`, `train.num_workers`, `optim.epochs`, `optim_distill.lora_lr` / `rank` / `alpha` / `accumulation_steps`.
- `--eval_only` skips training and runs one 5-pass TTA evaluation against the latest checkpoint.

## 4. Inference

The standalone scripts take no CLI flags — each hard-codes its config in `__main__`, so retarget them by editing the YAML `inference:` section.

| Script | YAML | Weight key |
| --- | --- | --- |
| `inference_echorisk_task1.py` | `vitb14_echorisk_repeat.yaml` | `inference.task1_checkpoint_path` |
| `inference_echorisk_task2.py` | `vitb14_echorisk_repeat.yaml` | `inference.task2_checkpoint_path` |
| `inference_echorisk_task3.py` | `vitb14_echorisk_task3.yaml` | `inference.task3_checkpoint_path` |

```bash
python -m dinov2.train.inference_echorisk_task1   # likewise _task2 / _task3
```

Results are appended to `{inference.output_dir}/logs/official_val_raw_metrics*.csv`, where `{exp_name}` is filled from `inference.exp_name` (`inference_task1` for Task 1 & 2, `inference_task3` for Task 3) — independent of the training `exp_name`.

## 5. Docker Inference

```bash
docker build --build-arg TASK_ID=2 -f Docker/Dockerfile -t echorisk-task2:test .
```

The image always runs Task 2 inference: mount `/input` (must contain `manifest.csv`) and `/output`, and the entrypoint runs `inference_echorisk_task2.py` and then requires a non-empty `/output/predictions.csv`. Note the script currently writes only `official_val_raw_metrics.csv` and never produces `predictions.csv`, so the Docker route fails until that output is added.

## 6. Repository Layout

| Path | Contents |
| --- | --- |
| `dino_v2/dinov2/train/` | Training / inference entry points and model definitions (`ssl_meta_arch.py`, `ssl_meta_arch_task3.py`) |
| `dino_v2/dinov2/configs/train/` | The three training YAMLs |
| `dino_v2/dinov2/datasets/dataset_echorisk.py` | Online / offline dataset classes |
| `dino_v2/dinov2/utils/` | Config parsing, metrics, offline data-preparation scripts |
| `evaluation/` | Official evaluation package `echorisk_eval` (`score_task1/2/3`) |
| `Docker/` | Submission container (`Dockerfile`, `entrypoint.sh`) |
