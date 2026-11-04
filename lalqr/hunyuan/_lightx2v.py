"""HunyuanVideo-1.5 loader for the lightx2v 4-step T2V distill checkpoint.

Mirror of `lalqr/wan/_lightx2v.py`, retargeted at HunyuanVideo-1.5.
The recipe follows the lightx2v 4-step T2V reference setup:

  * Base architecture: `tencent/HunyuanVideo-1.5` (transformer_version=
    "480p_t2v" — autograd-friendly nn.Module DiT with 20 double + 40 single
    blocks).
  * Distill checkpoint: full DiT state-dict swap from
    `lightx2v/Hy1.5-Distill-Models/hy1.5_t2v_480p_lightx2v_4step.safetensors`.
    Not a LoRA — it's the entire DiT, ~16 GB.
  * 4 inference steps with explicit `denoising_step_list=[1000, 750, 500, 250]`.
  * `flow_shift=9.0`, `guidance_scale=1.0` (CFG-free).

Local model directory layout (per the upstream `checkpoints-download.md` recipe):

    <model_path>/
      config.json
      scheduler/scheduler_config.json
      transformer/480p_t2v/{config.json, diffusion_pytorch_model.safetensors}
      vae/{config.json, diffusion_pytorch_model.safetensors}
      text_encoder/llm/                    (Qwen2.5-VL-7B-Instruct)
      text_encoder/byt5-small/             (google/byt5-small)
      text_encoder/Glyph-SDXL-v2/          (nlpcvcode/Glyph-SDXL-v2)
      hy1.5_t2v_480p_lightx2v_4step.safetensors  (lightx2v/Hy1.5-Distill-Models)

We do NOT require the FLUX.1-Redux-dev siglip vision encoder (gated). The
T2V path feeds zeros for `vision_states`, so we monkey-patch
`HunyuanVideo_1_5_Pipeline._load_vision_encoder` to return None when the path
is missing. This matches LightX2V's HunyuanVideo15Runner.load_image_encoder
which only loads siglip for I2V.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Sequence

import torch


_COMMON_DIR = Path(__file__).resolve().parents[1] / "common"
if str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
from _paths import ensure_upstream, hf_hub_cache, setup_hf_env  # noqa: E402

setup_hf_env()


def _setup_hf_env() -> None:
    setup_hf_env()


def _ensure_hyv_on_path() -> None:
    ensure_upstream("hyvideo")


def _bucket_metas_by_step(
    metas: list[tuple[int, int, int]],
) -> dict[int, list[int]]:
    """Group buffer-row indices by their `step` tag."""
    buckets: dict[int, list[int]] = {}
    for i, (step, _layer, _row) in enumerate(metas):
        buckets.setdefault(step, []).append(i)
    return buckets


def _patch_vision_encoder_optional():
    """Make `_load_vision_encoder` return None instead of raising when the
    siglip dir is missing. T2V never invokes the vision encoder anyway."""
    _ensure_hyv_on_path()
    from hyvideo.pipelines.hunyuan_video_pipeline import HunyuanVideo_1_5_Pipeline

    if getattr(HunyuanVideo_1_5_Pipeline, "_lightx2v_vision_patched", False):
        return
    real = HunyuanVideo_1_5_Pipeline._load_vision_encoder.__func__

    def _patched(cls, pretrained_model_name_or_path, device):
        path = f'{pretrained_model_name_or_path}/vision_encoder/siglip'
        if not os.path.exists(path):
            print(f"[lightx2v-hy1.5] vision encoder not found at {path}; "
                  f"returning None (OK for T2V).", flush=True)
            return None
        return real(cls, pretrained_model_name_or_path, device)

    HunyuanVideo_1_5_Pipeline._load_vision_encoder = classmethod(_patched)
    HunyuanVideo_1_5_Pipeline._lightx2v_vision_patched = True


def _patch_scheduler_for_lightx2v_steps(scheduler, denoising_step_list: Sequence[int]):
    """Override scheduler.set_timesteps to honour the lightx2v 4-step grid.

    `FlowMatchDiscreteScheduler` derives timesteps via `linspace(1, 0, n+1) * 1000`
    optionally shifted; with `flow_shift=9.0` that does not produce
    `[1000, 750, 500, 250]`. We force the schedule explicitly. Sigmas are
    recomputed as `t / num_train_timesteps` so `step()` math (Euler dt) stays
    consistent.
    """
    real = scheduler.set_timesteps

    def patched_set_timesteps(num_inference_steps, device=None, n_tokens=None):
        real(num_inference_steps, device=device, n_tokens=n_tokens)
        ts = torch.tensor(
            list(denoising_step_list)[:num_inference_steps],
            dtype=torch.float32, device=device,
        )
        sigmas = torch.cat([ts / scheduler.config.num_train_timesteps,
                            torch.zeros(1, device=device)])
        scheduler.timesteps = ts
        scheduler.sigmas = sigmas.cpu()
        scheduler._step_index = None

    scheduler.set_timesteps = patched_set_timesteps


def _patch_to_include_byt5(pipe):
    """Make `pipe.to(...)` also move the glyph byT5 encoder.

    diffusers' `DiffusionPipeline.to()` only moves components that are
    *required* in the pipeline's __init__ signature; `byt5_model` has a
    `=None` default, so it is classified optional and silently left on the
    construction device (CPU here, since we build on CPU and let the caller
    `.to(cuda)` later). byT5 is only invoked for prompts containing paired
    double quotes (glyph text rendering), so the stranded module crashes
    exactly those prompts with a cpu/cuda index_select mismatch. Follow the
    transformer's device (dtype untouched, matching upstream behavior where
    construction on cuda leaves byT5 in its load dtype).
    """
    real_to = pipe.to

    def to_with_byt5(*args, **kwargs):
        result = real_to(*args, **kwargs)
        byt5 = getattr(result, "byt5_model", None)
        if byt5 is not None:
            byt5.to(device=next(result.transformer.parameters()).device)
        return result

    pipe.to = to_with_byt5


def load_distilled_hyvideo_t2v(
    *,
    model_path,
    distill_ckpt_filename: str = "hy1.5_t2v_480p_lightx2v_4step.safetensors",
    distill_repo_id: str = "lightx2v/Hy1.5-Distill-Models",
    transformer_version: str = "480p_t2v",
    target_dtype: torch.dtype = torch.bfloat16,
    device_id: int = 0,
    flow_shift: float = 9.0,
    denoising_step_list: tuple = (1000, 750, 500, 250),
    skip_vision_encoder: bool = True,
):
    """Build the pipeline and swap in the lightx2v 4-step distill DiT.

    Args:
      model_path: local directory laid out per the upstream checkpoints-download
        recipe (transformer/, vae/, scheduler/, text_encoder/llm,
        text_encoder/byt5-small, text_encoder/Glyph-SDXL-v2, plus the distill
        safetensors at the root).
      distill_ckpt_filename: lightx2v 4-step DiT state-dict file. Looked up
        first under `<model_path>/<filename>`; if not
        present, downloaded from `lightx2v/Hy1.5-Distill-Models` into the HF
        cache.

    Returns the pipeline. Caller is responsible for moving it to the target
    GPU (`pipe.to(device)`) — we don't `.to(...)` here so the master process
    in shared-mem mode can avoid CUDA initialisation before mp.spawn.
    """
    _setup_hf_env()
    _ensure_hyv_on_path()
    if skip_vision_encoder:
        _patch_vision_encoder_optional()

    from hyvideo.pipelines.hunyuan_video_pipeline import HunyuanVideo_1_5_Pipeline

    model_path = str(model_path)
    if not os.path.isdir(model_path):
        raise FileNotFoundError(
            f"model_path {model_path!r} does not exist. Assemble the local ckpts "
            f"directory per the upstream checkpoints-download.md recipe (see README)."
        )

    print(f"[lightx2v-hy1.5] HunyuanVideo_1_5_Pipeline.create_pipeline("
          f"{model_path}, transformer_version={transformer_version!r}) ...",
          flush=True)
    pipe = HunyuanVideo_1_5_Pipeline.create_pipeline(
        pretrained_model_name_or_path=model_path,
        transformer_version=transformer_version,
        create_sr_pipeline=False,
        transformer_dtype=target_dtype,
        device=torch.device("cpu"),               # Build on CPU; caller .to(cuda) later.
        transformer_init_device=torch.device("cpu"),
    )

    # Locate distill ckpt: prefer local under model_path,
    # fall back to HF download.
    local_distill = Path(model_path) / distill_ckpt_filename
    if local_distill.is_file():
        distill_path = str(local_distill)
        print(f"[lightx2v-hy1.5] using local distill ckpt: {distill_path}",
              flush=True)
    else:
        from huggingface_hub import hf_hub_download
        print(f"[lightx2v-hy1.5] downloading {distill_repo_id}/{distill_ckpt_filename} ...",
              flush=True)
        distill_path = hf_hub_download(
            repo_id=distill_repo_id, filename=distill_ckpt_filename,
            cache_dir=hf_hub_cache(),
        )

    print(f"[lightx2v-hy1.5] swapping DiT weights with distill ckpt "
          f"({Path(distill_path).name}) ...", flush=True)
    pipe.transformer.load_hunyuan_state_dict(distill_path)
    pipe.transformer.to(target_dtype)

    # Force CFG-free + lightx2v 4-step grid.
    pipe.config.guidance_scale = 1.0
    pipe.config.num_inference_steps = len(denoising_step_list)
    pipe.config.flow_shift = flow_shift
    if pipe.scheduler is not None:
        _patch_scheduler_for_lightx2v_steps(pipe.scheduler, denoising_step_list)
    pipe._lightx2v_step_list = tuple(denoising_step_list)
    pipe._lightx2v_flow_shift = flow_shift

    # create_pipeline hardcodes execution_device='cuda' (-> cuda:0). Honor the
    # device_id arg so callers that .to(cuda:N) for N != 0 don't get cross-GPU
    # input/weight mismatches inside encode_prompt / transformer forward.
    pipe.execution_device = torch.device("cuda", device_id)

    # `pipe.to()` must also carry the optional byt5_model (see helper docstring).
    _patch_to_include_byt5(pipe)

    print(f"[lightx2v-hy1.5] ready: "
          f"double={len(pipe.transformer.double_blocks)} blocks, "
          f"single={len(pipe.transformer.single_blocks)} blocks, "
          f"hidden={pipe.transformer.hidden_size}, "
          f"steps={len(denoising_step_list)} ({list(denoising_step_list)}), "
          f"flow_shift={flow_shift}", flush=True)
    return pipe


def hyv_block_count(pipe) -> tuple[int, int, int]:
    """(num_double, num_single, num_total) for the loaded pipeline."""
    nd = len(pipe.transformer.double_blocks)
    ns = len(pipe.transformer.single_blocks)
    return nd, ns, nd + ns


def hyv_block_at(pipe, layer_idx: int):
    nd, _, total = hyv_block_count(pipe)
    if not (0 <= layer_idx < total):
        raise IndexError(f"layer_idx {layer_idx} out of [0, {total})")
    if layer_idx < nd:
        return pipe.transformer.double_blocks[layer_idx], "double"
    return pipe.transformer.single_blocks[layer_idx - nd], "single"
