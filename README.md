> **Note:** If you need to train the models, please switch to the `train_infer` branch.

# EchoRisk-MICCAI 2026 — Inference Container

Early prediction of cancer-therapy-induced cardiotoxicity from echocardiography.
The model is a DINOv2 ViT-B/14 backbone with rsLoRA adapters and feature distillation,
whose decision fuses frozen Task 1 (volumetric) and Task 2 (temporal) features.

The image is built for Task 3 by default, but it is not Task 3 specific: the same code base and
`Dockerfile` serve Task 1 and Task 2 as well — see section 7.

**Container contract** — the task is fixed at build time; the container takes no arguments,
reads only `/input`, and writes only `/output/predictions.csv`.

## 1. Build and run

The repository ships no `.pth` file, so place the Task 3 checkpoint first:

```bash
mkdir -p dino_v2/dinov2/pretrain
cp /path/to/task3.pth dino_v2/dinov2/pretrain/task3.pth
```

**Task 3 Docker image building:**

```
cd /path/to/echorisk-docker_task3
docker build \
  --build-arg TASK_ID=3 \
  -f Docker/Dockerfile \
  -t echorisk-task3:final \
  .
```

**Start the container in interactive mode:**

```
docker run -it \
    --gpus '"device=0"' \
    --memory 40g \
    --shm-size=512m \
    -v /path/to/Task3/dicom:/input:ro \
    -v /path/to/output_task3:/output \
    --entrypoint bash \
    echorisk-task3:final
```

**Start the container in non-interactive mode:**

```
docker run --rm --network none --gpus '"device=0"' \
    --memory 40g \
    --shm-size=512m \
    -v /path/to/Task3/dicom:/input:ro \
    -v /path/to/output_task3:/output \
    echorisk-task3:final
```

Three things worth knowing before you run it:

- `--build-arg TASK_ID=3` is mandatory. It is frozen into the image as `ENV TASK_ID=3` and
  selects the output column name. Omitting it raises `ValueError` on `int("")`; passing a
  wrong value writes a wrong column name, and the runtime cannot override it.
- The mounted directory must contain `manifest.csv` and `videos/` — see section 4.
- Success is `/output/predictions.csv` existing and holding one row per manifest row.

The image is large (CUDA runtime + torch + the ~1 GB checkpoint copied in by `COPY . /app`),
so the first build is slow. For offline builds, pre-pull the base image first:

```bash
docker pull nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04
```

## 2. What happens inside the container

```
Docker/entrypoint.sh
  └─ check /input/manifest.csv exists
     └─ python3 -m dinov2.train.inference_echorisk_task3   (cwd = /app/dino_v2)
        └─ check /output/predictions.csv is non-empty, else exit 1

inference_echorisk_task3.py
  config (/app/dino_v2/dinov2/configs/train/vitb14_echorisk_task3.yaml)
    → LoRAFeatureDistill_task3 on cuda
    → load cfg.inference.task3_checkpoint_path
    → EchoRiskKNNViewDataset_Task3_online over /input
    → forward under torch.no_grad, batch_size=1
    → probability remap
    → write /output/predictions.csv
```

Data flow:

```
/input/manifest.csv + /input/videos/**.dcm
        │  per view: 2 random-start segments x 16 frames, resize 224x224,
        │  ImageNet normalization, zero padding for a missing view
        ▼
LoRAFeatureDistill_task3
        │  ViT-B/14 + rsLoRA(rank=4) over A4C/A2C, late fusion of
        │  T3 features (2x) + T2 valve (1x) + T1 valve (2x)
        ▼
tox_classifier → softmax(logits)[:, 1]        continuous positive-class probability
        ▼
monotone piecewise-linear remap (pivot 0.34)  order-preserving, so AUC is unchanged;
                                              it only moves the operating point onto 0.5
        ▼
/output/predictions.csv
```

## 3. Key files

| Path | Purpose |
|---|---|
| `Docker/Dockerfile` | Image definition. **Only the Task 3 stage is active** (`nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04` + python3/pip); the Task 1 stage is fully commented out |
| `Docker/entrypoint.sh` | The single entrypoint: validate `/input/manifest.csv` → run inference → validate `/output/predictions.csv` |
| `Docker/requirements.txt` | Runtime dependencies (torch 2.10, torchvision, xformers, pydicom, omegaconf, fvcore, ...). `requirements_bak.txt` is a backup and is not used by the build |
| `dino_v2/dinov2/train/inference_echorisk_task3.py` | **Inference entrypoint**: build model, load checkpoint, build dataloader, forward, remap, write CSV. `__main__` hardcodes `config_file` to `/app/dino_v2/dinov2/configs/train/vitb14_echorisk_task3.yaml` |
| `dino_v2/dinov2/train/ssl_meta_arch_task3.py` | **Model definition** `LoRAFeatureDistill_task3`: ViT-B/14 backbone → three expert feature groups (T3 / T2 valve / T1 valve) → `tox_classifier` with 2 logits |
| `dino_v2/dinov2/train/ssl_meta_arch.py` | Task 1/2 model classes. Not used by Task 3 inference, but imported by `train/__init__.py` — **removing it breaks package initialization** |
| `dino_v2/dinov2/datasets/dataset_echorisk.py` | Reads the manifest, decodes multi-frame DICOM, samples and normalizes frames. Class `EchoRiskKNNViewDataset_Task3_online`; `/input/manifest.csv` and `/input/videos` are hardcoded here |
| `dino_v2/dinov2/configs/train/vitb14_echorisk_task3.yaml` | Inference hyperparameters and paths (`dicom_root=/input`, `output_dir=/output`, 16 frames per segment, `max_cycles=2`, checkpoint path, `img_size=224`). The `train` / `evaluation` sections are training-time placeholders and are not read |
| `dino_v2/dinov2/configs/ssl_default_config.yaml` | Base DINOv2 config, **loaded at import time** of `dinov2.configs` — required |
| `dino_v2/dinov2/{models,layers,data,fsdp,utils}/` | Upstream DINOv2 components (ViT, attention, collate, `utils/config.setup`, ...) — all required by the inference path |
| `dino_v2/dinov2/pretrain/task3.pth` | **Model weights** for the default task, not shipped with the repository; must be copied in before the build (~1 GB). Task 1/2 read `task1.pth` / `task2.pth` from the same directory |
| `dino_v2/dinov2/train/inference_echorisk_task1.py`, `inference_echorisk_task2.py` | Task 1/2 inference scripts, fully functional; not invoked by the default Task 3 entrypoint (see section 7) |

## 4. Input / output contract

`/input` layout — the manifest path is fixed, the mounted directory must match:

```
/input/
├── manifest.csv
└── videos/
    └── <patient_id>/<timepoint>/<patient_id>_<timepoint>_{A4C,A2C}.dcm
```

`manifest.csv` requires exactly these four columns; a missing column exits with
`error: manifest is missing required columns: [...]`.

| Column | Meaning |
|---|---|
| `patient_id` | Case identifier |
| `timepoint` | Follow-up timepoint (e.g. `T1`) |
| `video_a4c` | A4C video path relative to `videos/`; may be empty |
| `video_a2c` | A2C video path relative to `videos/`; may be empty |

`/output/predictions.csv`:

| Column | Meaning |
|---|---|
| `patient_id` | Case identifier |
| `timepoint` | Follow-up timepoint |
| `cardiotoxicity_pred` | Cardiotoxicity probability in `[0, 1]` |

One row per manifest row, in manifest order. With `TASK_ID=3` the prediction column is
`cardiotoxicity_pred` (Task 1 uses `lvef_pred`, Task 2 uses `dysfunction_pred`).

## 5. Troubleshooting

| Symptom | Cause |
|---|---|
| `error: /input/manifest.csv not found` | Wrong mount: the left-hand side of `-v` must point at the directory holding `manifest.csv` and `videos/` |
| `error: manifest is missing required columns: [...]` | Header does not match the four-column contract |
| `TASK_ID environment variable is missing` | Image was built without `--build-arg TASK_ID=3` |
| `FileNotFoundError: .../pretrain/task3.pth` | The checkpoint was not in place before `docker build` |
| `Torch not compiled with CUDA` / `no CUDA-capable device` | No GPU passed through; CPU-only execution is not supported |
| `error: /output/predictions.csv was not written or is empty` | Inference failed; scroll up for the first traceback |

## 6. Notes and limitations

- An NVIDIA GPU is required; the image is built on the CUDA 12.8 runtime.
- This repository contains the inference path only: training entrypoints, the offline dataset
  classes, `dinov2/eval` and the `evaluation` package have been removed.
- The `except` branch in `do_infer_submit` references `pid` / `tp`, which are not yet bound at
  that point, and appends a scalar to a list later passed to `torch.cat`. A single failing case
  therefore aborts the whole run instead of emitting a fallback value.
- Inference is single-GPU and sequential (`batch_size=1`); runtime grows linearly with the
  number of cases, while DICOM decoding parallelism comes from `cfg.inference.num_workers=8`.

## 7. Switching to Task 1 or Task 2

Only the two files under `Docker/` need editing; the Python code is untouched.

**`Docker/entrypoint.sh`** — comment the Task 3 line and uncomment the one you want:

```bash
### task1 ###
# python3 -m dinov2.train.inference_echorisk_task1
### task2 ###
# python3 -m dinov2.train.inference_echorisk_task2
### task3 ###
python3 -m dinov2.train.inference_echorisk_task3
```

**`Docker/Dockerfile`** — only one `FROM` may be active, so comment out the `# Task 3` stage and
uncomment the `# Task 1` or `# Task 2` stage. The three stages are otherwise identical.

Then build exactly as in section 1 with `--build-arg TASK_ID=1` (or `=2`), and drop the matching
checkpoint into `pretrain/` (`task1.pth` / `task2.pth`). `TASK_ID` picks the output column
(`lvef_pred` / `dysfunction_pred` / `cardiotoxicity_pred`), so it must match the module enabled in
`entrypoint.sh`. Task 1/2 load `vitb14_echorisk_repeat.yaml`, whose `inference` section already
points at `/input` and `/output`.
