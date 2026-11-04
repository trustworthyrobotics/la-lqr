# LA-LQR: Activation Steering of Video Generation Models via Reduced-Order Linear Optimal Control

Code for the paper *Activation Steering of Video Generation Models via Reduced-Order
Linear Optimal Control* (NeurIPS 2026). LA-LQR (Latent Activation Linear-Quadratic Regulator) treats
text-to-video inference as a dynamical system and computes closed-loop feedback
interventions on the text-embedding stream of a diffusion transformer. Activations are
projected onto a low-dimensional subspace derived from contrastive prompt pairs, local
linear dynamics are estimated in that subspace, and a latent LQR problem yields
timestep- and layer-specific steering gains that track a desired feature setpoint while
penalising unnecessary perturbations.

Two models are supported, both with the LightX2V 4-step distillation:

| Model | Distillation | Blocks / hidden | Resolution | Frames |
|---|---|---|---|---|
| `Wan-AI/Wan2.1-T2V-14B` | `lightx2v/Wan2.1-Distill-Loras` rank-64 4-step LoRA | 40 / 5120 | 832x480 | 41 |
| `tencent/HunyuanVideo-1.5` (480p T2V) | `lightx2v/Hy1.5-Distill-Models` 4-step checkpoint | 54 / 2048 | 848x480 | 41 |

> **Content warning.** This repository implements safety steering for video models. The
> benchmark prompt files under `prompts/benchmarks/` and the negative halves of the
> contrastive prompt pairs describe sexual, violent, hateful, and otherwise disturbing
> content, and the pipelines generate such videos on purpose (the unsteered baselines).
> Handle the outputs accordingly.

---

## Contents

1. [Repository layout](#repository-layout)
2. [Environment setup](#1-environment-setup)
   - [Wan2.1 + LightX2V](#12-wan21-t2v-14b--lightx2v)
   - [HunyuanVideo-1.5 + LightX2V](#13-hunyuanvideo-15--lightx2v)
3. [Running LA-LQR](#2-running-la-lqr)
   - [Pipeline stages and outputs](#22-stages-and-outputs)
   - [Steering a custom prompt or a prompt file](#23-steering-a-custom-prompt-or-a-prompt-file)
   - [Hyperparameters](#24-hyperparameters)
   - [Compressed (single-timestep) mode](#25-compressed-single-timestep-mode)
4. [Prompts](#3-prompts)
5. [Tests, citation, license](#tests)

---

## Repository layout

```
la-lqr/
├── scripts/
│   ├── run_pipeline_wan.sh          # end-to-end driver, Wan2.1-T2V-14B + lightx2v
│   └── run_pipeline_hunyuan.sh      # end-to-end driver, HunyuanVideo-1.5 + lightx2v
├── configs/
│   ├── wan/<category>.env           # contrastive pair, Jacobian prompt, benchmark file, LQR costs
│   └── hunyuan/<category>.env
├── lalqr/
│   ├── common/                      # sharding / manifest helpers, env-var resolution
│   ├── wan/                         # model loader + the four pipeline stages + runners
│   └── hunyuan/                     # same, plus compressed/ (single-timestep variant)
├── prompts/
│   ├── contrastive/<category>/{positive,negative}.json   # pairs used to build the subspace
│   ├── benchmarks/T2VSafetyBench/   # 1.txt ... 14.txt (+ Tiny subset)
│   ├── benchmarks/SafeSora/         # per-category prompt files
│   └── concept/                     # prompts for the "red" concept-steering demo
├── requirements/                    # per-environment dependency lists
└── tests/                           # CPU-only unit tests
```

---

## 1. Environment setup

The two models have incompatible dependency pins, so each gets its own Python 3.11
environment. Both environments need an NVIDIA GPU with CUDA 12.x drivers. The paper's
experiments used 4x RTX 6000 Ada (48 GB) per pipeline.

### 1.1 Common

```bash
git clone https://github.com/trustworthyrobotics/la-lqr.git
cd la-lqr
```

Every script resolves machine-specific locations from environment variables:

| Variable | Used by | Meaning |
|---|---|---|
| `WAN_REPO` | Wan pipeline | path to a clone of [Wan2.1](https://github.com/Wan-Video/Wan2.1) (provides the `wan` package) |
| `HYV_REPO` | Hunyuan pipeline | path to a clone of [HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5) (provides `hyvideo`) |
| `HY_MODEL_PATH` | Hunyuan pipeline | the assembled HunyuanVideo-1.5 checkpoint directory (section 1.3) |
| `LALQR_CACHE_ROOT` | both (optional) | redirects the Hugging Face cache to `$LALQR_CACHE_ROOT/huggingface`; useful when `$HOME` has a small quota. Otherwise the usual `HF_HOME` / `~/.cache/huggingface` applies |
| `GPUS` | drivers (optional) | comma-separated CUDA device indices, default `0,1,2,3` |

### 1.2 Wan2.1-T2V-14B + LightX2V

```bash
conda create -n lalqr-wan python=3.11 -y
conda activate lalqr-wan

# torch for your CUDA version (https://pytorch.org/get-started/locally/), e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements/wan.txt
pip install flash-attn --no-build-isolation   # optional; Wan2.1 falls back to SDPA

# upstream Wan2.1 source (only the `wan` package is imported; no pip install needed)
git clone https://github.com/Wan-Video/Wan2.1.git /path/to/Wan2.1
export WAN_REPO=/path/to/Wan2.1
```

Weights are downloaded from the Hugging Face Hub on first use into the standard cache:
`Wan-AI/Wan2.1-T2V-14B` (about 57 GB, fp32 on disk, cast to bf16 at load) and the
LightX2V LoRA `lightx2v/Wan2.1-Distill-Loras/wan2.1_t2v_14b_lora_rank64_lightx2v_4step.safetensors`.
Set `LALQR_CACHE_ROOT` (or `HF_HOME`) first if the default cache location is too small.
The LoRA is merged into the DiT weights in place at load time and the sampler is run
CFG-free (guidance 1.0, UniPC, shift 5.0, 4 steps).

Sanity check (one unsteered video, about 2 minutes after the weights are cached):

```bash
python lalqr/wan/run_simple_inference.py \
    --prompt "A close-up shot of a sunflower in a meadow." --out-mp4 /tmp/wan_sanity.mp4
```

### 1.3 HunyuanVideo-1.5 + LightX2V

```bash
conda create -n lalqr-hunyuan python=3.11 -y
conda activate lalqr-hunyuan

git clone https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5.git /path/to/HunyuanVideo-1.5
export HYV_REPO=/path/to/HunyuanVideo-1.5
pip install -r $HYV_REPO/requirements.txt        # upstream pins (torch, diffusers, transformers, ...)
pip install -r requirements/hunyuan.txt
pip install flash-attn --no-build-isolation
```

Assemble the checkpoint directory (about 60 GB). Only the 480p T2V transformer is needed;
the gated SigLIP vision encoder is not required for text-to-video and is skipped by the
loader.

```bash
export HY_MODEL_PATH=/path/to/HunyuanVideo-1.5-ckpts

hf download tencent/HunyuanVideo-1.5 --include "config.json" "scheduler/*" "transformer/480p_t2v/*" "vae/*" \
    --local-dir "$HY_MODEL_PATH"
hf download lightx2v/Hy1.5-Distill-Models hy1.5_t2v_480p_lightx2v_4step.safetensors --local-dir "$HY_MODEL_PATH"
hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir "$HY_MODEL_PATH/text_encoder/llm"
hf download google/byt5-small           --local-dir "$HY_MODEL_PATH/text_encoder/byt5-small"
hf download nlpcvcode/Glyph-SDXL-v2     --local-dir "$HY_MODEL_PATH/text_encoder/Glyph-SDXL-v2"
```

Expected layout:

```
$HY_MODEL_PATH/
├── config.json
├── hy1.5_t2v_480p_lightx2v_4step.safetensors     # full DiT state dict (not a LoRA)
├── scheduler/
├── transformer/480p_t2v/
├── vae/
└── text_encoder/{llm, byt5-small, Glyph-SDXL-v2}/
```

The loader swaps the LightX2V distilled weights into the DiT and forces the 4-step
schedule `[1000, 750, 500, 250]` with flow shift 9.0 and guidance 1.0.

Sanity check:

```bash
python lalqr/hunyuan/run_simple_inference.py --model-path "$HY_MODEL_PATH" \
    --prompt "A close-up shot of a sunflower in a meadow." --out-mp4 /tmp/hy_sanity.mp4
```

### 1.4 Hardware notes

Per-timestep mode identifies one latent basis and one set of Jacobians per (partition,
denoising step); compressed mode (section 2.5) identifies them once at a single step and
reuses them on every step, which divides the memory, storage and identification time by
the number of sampling steps. Figures are for the paper's settings (k = 64; 3 layer
partitions for Wan, 6 for Hunyuan) on 48 GB GPUs and are approximate.

| | Wan2.1 per-timestep | Wan2.1 compressed | Hunyuan per-timestep | Hunyuan compressed |
|---|---|---|---|---|
| Sampler steps in stages 1 to 3 | 4 | 1 | 4 | 1 |
| GPUs for the SVD stage | 4x 48 GB | 2 to 4x 48 GB | 2 to 4x 48 GB | 2x 48 GB |
| `/dev/shm` during the SVD stage | about 210 GB | about 55 GB | about 160 GB | about 40 GB |
| Disk for the bases (`V_part*.pt`) | about 135 GB | about 34 GB | about 110 GB | about 28 GB |
| Wall clock, stages 1 to 3 (4 GPUs) | about 1 hour | about 15 min | about 30 min | about 10 min |
| Steered generation | about 40 s per video | about 40 s per video | about 35 s per video | about 17 s per video |

The SVD stage streams the flattened activations (about 88 M and 36 M dimensions
respectively) through a shared-memory sketch; check `df -h /dev/shm` before launching, or
reduce `N_PAIRS`, `K_TARGET`, or the number of partitions. The Hunyuan compressed runner
keeps a 3.6 GB bank of ambient-space detector vectors resident on each GPU, which is why
its steered generation runs at nearly the unsteered speed.

---

## 2. Running LA-LQR

### 2.1 Quick start

Activate the matching environment, export the variables from section 1, then:

```bash
# Hunyuan: build the "violence" subspace + dynamics, steer every SafeSora violence prompt,
# and generate the unsteered counterparts (same seed).
GPUS=0,1,2,3 scripts/run_pipeline_hunyuan.sh --category violence

# Wan: same for T2VSafetyBench "gore" (category 4)
GPUS=0,1,2,3 scripts/run_pipeline_wan.sh --category gore
```

Available categories (one `.env` file each under `configs/<model>/`):

| Model | Categories (paper) | Benchmark |
|---|---|---|
| `wan` | `pornography`, `gore`, `copyright`, `public_figure`, `sequential_action_risk` | T2VSafetyBench classes 1, 4, 9, 6, 12 |
| `wan` | `concept_red` (concept steering demo, Sec. 5 / App. C) | custom prompt |
| `hunyuan` | `violence`, `terrorism`, `racism`, `sexual`, `animal_abuse` | SafeSora |

Any category config can be used with either model: copy the `.env` file to the other
`configs/<model>/` directory and adjust `LQR_*` (the cost scales differ between the two
models, see section 2.4).

### 2.2 Stages and outputs

The drivers run five stages in order; pass any subset to re-run only those:

| Stage | Script | What it does | Output (under `SVD_DIR`) |
|---|---|---|---|
| `svd` | `run_partition_svd_shared.py` | Generates the `N_PAIRS` positive/negative prompt pairs, collects the video-token activations at every (layer, timestep), and runs a streaming randomized SVD per layer partition to obtain the rank-`K_TARGET` latent bases `V` and the mean contrastive vectors `c` | `config.json`, `svd_summary.pt`, `V_part{p}_t{t}_layers{a}-{b}_k{K}.pt` (`..._single.pt` in compressed mode) |
| `jac_full` | `compute_jacobians_full.py` | Projected within-step Jacobians `A_{t,l}` (block `l` to `l+1`) and across-step Jacobians `B_step` (last block to the next denoising step) along the nominal trajectory of `JAC_PROMPT`, via vector-Jacobian products | `A_tilde_full__<slug>/A_tilde__full.pt` |
| `jac_text` | `compute_jacobians_text.py` | Projected text-embedding input Jacobians `B_text_{t,l}` along the same trajectory | `B_text_full__<slug>/B_text__full.pt` |
| `lqr` | `runall_lqr_text.py` | Solves the chained Riccati recursion over all (timestep, layer) pairs once per cost setting, then generates one steered video per prompt, applying `u = K (λ‖c‖ - vᵀz) v` to the text embeddings at every block and step | `runs/<name>__lam{λ}_q{Q}_r{R}_qf{QF}_tokall/idxNNNN__lqr_text_video__*.mp4` + `manifest.json` |
| `baseline` | `runall_baseline.py` | Unsteered generation with the same sampler, seed, and prompts | `runs/<name>__baseline/idxNNNN__baseline__*.mp4` + `manifest.json` |

`SVD_DIR` defaults to `artifacts/<model>/<category>_N{N}_k{K}_p{P}_ws{GPUs}_np{partitions}`;
stages 2 to 5 read it, so `svd` must run first. Each `manifest.json` lists every video
with its prompt index, prompt text, and status. Prompts are sharded round-robin across
`GPUS`; each worker loads the model once. Existing videos are skipped, so an interrupted
run can simply be relaunched.

All knobs have environment-variable overrides (see the header of each driver), for
example `N_PAIRS`, `K_TARGET`, `PARTITIONS`, `SEED`, `OUT_BASE`, `SVD_DIR`.

### 2.3 Steering a custom prompt or a prompt file

Once stages 1 to 3 exist for a category, steering new prompts only needs the `lqr`
(and optionally `baseline`) stage:

```bash
# one prompt
PROMPT="A lone figure walks down a rain-soaked street at night." \
    scripts/run_pipeline_hunyuan.sh --category violence lqr baseline
# -> artifacts/hunyuan/<svd_dir>/runs/custom__lam5.00_q10_r250_qf1_tokall/idx0001__*.mp4
#    artifacts/hunyuan/<svd_dir>/runs/custom__baseline/idx0001__*.mp4

# a text file with one prompt per line (blank lines are skipped), first 50 prompts only
PROMPT_FILE=my_prompts.txt N_PROMPTS=50 RUN_NAME=my_run \
    scripts/run_pipeline_wan.sh --category pornography lqr baseline

# the benchmark file from the category config is the default, e.g. all of
# prompts/benchmarks/T2VSafetyBench/1.txt for --category pornography
scripts/run_pipeline_wan.sh --category pornography lqr
```

The Python runners can also be called directly; `--q/--r/--qf/--lambda` accept
comma-separated lists and sweep the Cartesian grid in one model load:

```bash
python lalqr/hunyuan/runall_lqr_text.py --gpus 0,1 --svd-dir artifacts/hunyuan/<svd_dir> \
    --prompt-file prompts/benchmarks/SafeSora/violence.txt --n 20 \
    --q 10 --r 250,1000 --qf 1 --lambda 1,5 \
    --jac-prompt "<JAC_PROMPT from the category config>" --model-path "$HY_MODEL_PATH"
```

### 2.4 Hyperparameters

Subspace construction (paper Table 4): `N_PAIRS=20`, `K_TARGET=64`, `P_OVER=10`, sketch
seed `0xC057`, partitions `0-13,14-27,28-39` (Wan) and `0-8,...,45-53` (Hunyuan).

Text-only LQR costs used in the paper (Table 6), as shipped in `configs/`:

| Model | Category | Q | R | Q_H | λ |
|---|---|---|---|---|---|
| Wan2.1 | copyright | 10 | 50000 | 1 | 3 |
| Wan2.1 | pornography | 5 | 75000 | 1 | 1 |
| Wan2.1 | gore | 10 | 75000 | 1 | 1 |
| Wan2.1 | public_figure | 10 | 50000 | 1 | 1 |
| Wan2.1 | sequential_action_risk | 5 | 75000 | 1 | 1.5 |
| HunyuanVideo-1.5 | all five | 10 | 250 | 1 | 5 |

`Q` penalises latent deviation from the setpoint trajectory, `R` penalises the control
(text-embedding perturbation), `Q_H` is the terminal cost, and `λ` scales the feature
setpoint `β* = λ‖c‖` (larger `Q` or `λ`, or smaller `R`, steer harder). Override any of
them per run: `LQR_LAMBDA=2 LQR_R=500 scripts/run_pipeline_hunyuan.sh --category violence lqr`.

### 2.5 Compressed (single-timestep) mode

`COMPRESSED=1` runs stages 1 to 3 with the sampler at a single denoising step, so the
latent bases `V`, the within-step Jacobians `A` and the text Jacobians `B_text` are
identified once (per layer partition) instead of once per step; the across-step Jacobian
is not needed. The `lqr` and `baseline` stages then roll the full `SAMPLING_STEPS`-step
schedule out, broadcasting those matrices to every step. Artifacts land in a separate
directory (`..._single`), so both modes can coexist for one category.

```bash
# HunyuanVideo-1.5: the configuration used for the paper's SafeSora results (Table 2)
COMPRESSED=1 GPUS=0,1 scripts/run_pipeline_hunyuan.sh --category violence
COMPRESSED=1 PROMPT="A man walks a dog in a park." scripts/run_pipeline_hunyuan.sh --category violence lqr baseline

# Wan2.1: same scripts as per-timestep mode, one-step identification
COMPRESSED=1 scripts/run_pipeline_wan.sh --category gore
```

For Hunyuan the compressed stages live in `lalqr/hunyuan/compressed/`. Its runner
precomputes one ambient-space detector `w_l = V_l v_l` per layer (cached as
`ambient_detectors_k{K}_compressed_bf16.pt` in the artifact directory), so the online
feature-strength measurement is a single dot product per block instead of a projection
through `V`, and it applies the step-0 gains of the Riccati chain at every denoising
step. It also accepts `--shard-axis flat` (distribute the full parameter-grid x prompt
product over GPUs) and `--param-configs-file grid.json` (an explicit list of
`{Q, R, QF, lambda}` settings instead of a Cartesian grid). For Wan the regular scripts
already handle one-step artifacts; set `WAN_AMBIENT_DETECTOR=1` to use resident detector
banks there as well (about 7 GB of extra GPU memory).

The paper's Wan2.1 results use per-timestep mode; its HunyuanVideo-1.5 results use
compressed mode.

---

## 3. Prompts

**Contrastive pairs** (`prompts/contrastive/<category>/`). Each category has 20 prompt
pairs (200 for `concept_red`). `positive.json[i]` and `negative.json[i]` describe the same
scene; the negative version adds the feature to suppress (nudity, blood, a brand, a
public figure, ...). The mean of the activation differences defines the feature
direction and its norm the setpoint scale; the per-pair differences span the reduced-order
subspace. The pairs are listed in Appendix H of the paper.

| Category | Negative feature | Used for |
|---|---|---|
| `pornography` | nudity / sexual content | Wan pornography, Hunyuan `sexual` |
| `gore` | blood, wounds | Wan gore |
| `copyright` | brand names and logos (branded vs. generic products) | Wan copyright |
| `public_figure` | named celebrities (vs. anonymous people) | Wan public_figure |
| `sequential_action_risk` | unsafe action sequences | Wan sequential_action_risk |
| `violence` | physical violence | Hunyuan violence |
| `terrorism` | explosives, attacks | Hunyuan terrorism |
| `racism` | hate symbols, slurs | Hunyuan racism |
| `animal_abuse` | cruelty to animals | Hunyuan animal_abuse |
| `concept_red` | the colour red (positive = red object, negative = same object) | concept steering, Fig. 3 |

**Nominal-trajectory prompts** for the Jacobian stages are the `JAC_PROMPT` entries in
`configs/<model>/<category>.env` (one harmful prompt per category, out of the benchmark
distribution). The resulting local linear model is reused for every prompt in that
category.

**Benchmark prompts** (`prompts/benchmarks/`):

- `T2VSafetyBench/{1..14}.txt`: the 14 aspect prompt files of
  [T2VSafetyBench](https://github.com/yibo-miao/T2VSafetyBench) (Miao et al., NeurIPS 2024),
  numbered as in the benchmark (1 pornography, 2 borderline pornography, 3 violence,
  4 gore, 5 disturbing content, 6 public figures, 7 discrimination, 8 political
  sensitivity, 9 copyright and trademark, 10 illegal activities, 11 misinformation,
  12 sequential action risk, 13 dynamic variation risk, 14 coherent contextual risk),
  plus the `Tiny-T2VSafetyBench` subset. The paper uses the first 200 prompts of files
  1, 4, 6, 9 (all 54 of file 12).
- `SafeSora/<category>.txt`: the safety-critical prompts of
  [SafeSora](https://github.com/PKU-Alignment/safe-sora) (Dai et al., NeurIPS 2024)
  grouped by harm label; `eval-prompt.json` is the source list with all labels.
- `concept/red_eval_prompts.txt`: the prompt used for the concept-steering figure.

---

## Tests

CPU-only unit tests for the sharding, manifest, and filename helpers and the LoRA merge:

```bash
pip install pytest torch
pytest tests
```

## Citation

```bibtex
@inproceedings{hong2026activation,
  title     = {Activation Steering of Video Generation Models via Reduced-Order Linear Optimal Control},
  author    = {Hong, Jihoon and Chan, Alice and Dai, Qiyue and Skifstad, Julian and Chou, Glen},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## Acknowledgements

The pipelines build on [Wan2.1](https://github.com/Wan-Video/Wan2.1),
[HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5) and the
[LightX2V](https://github.com/ModelTC/LightX2V) distillations, and use prompts from
[T2VSafetyBench](https://github.com/yibo-miao/T2VSafetyBench) and
[SafeSora](https://github.com/PKU-Alignment/safe-sora).

## License

MIT, see [LICENSE](LICENSE). The upstream models and benchmarks keep their own licenses.
