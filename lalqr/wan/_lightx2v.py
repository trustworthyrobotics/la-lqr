"""LoRA-merging WanT2V loader for Wan2.1-T2V-14B + lightx2v 4-step distill.

The lightx2v distillation safetensors mixes three delta families per the
probe (see probe_lightx2v_keys.md):

  * Rank-r LoRA on Linears: <base>.lora_down.weight + <base>.lora_up.weight
    -> <base>.weight += (alpha / r) * lora_up @ lora_down

  * Bias deltas (full-rank): <base>.diff_b -> <base>.bias += diff_b

  * Weight deltas (full-rank, non-Linear): <base>.diff -> <base>.weight += diff

Every key carries a `diffusion_model.` prefix that strips to align with
`WanModel.named_parameters()` names.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import torch


_COMMON_DIR = Path(__file__).resolve().parents[1] / "common"
if str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
from _paths import ensure_upstream, hf_hub_cache, setup_hf_env  # noqa: E402

# Run at import time so the env is set before *any* downstream module
# (huggingface_hub, transformers, diffusers) caches its constants.
setup_hf_env()


def _setup_hf_env() -> None:
    setup_hf_env()


def _ensure_wan_on_path() -> None:
    ensure_upstream("wan")


_LORA_DOWN = ".lora_down.weight"
_LORA_UP   = ".lora_up.weight"
_DIFF      = ".diff"
_DIFF_B    = ".diff_b"


def _classify_key(key_after_strip: str) -> tuple[str, str]:
    """Return (kind, base) for a stripped LoRA key.

    kind is one of {"lora_down", "lora_up", "diff", "diff_b"}; base is the
    base parameter path (without the suffix). Raises ValueError on unknown
    suffixes — the caller filters early so this is a defensive guard.
    """
    # Order matters: ".diff_b" must be checked before ".diff".
    if key_after_strip.endswith(_LORA_DOWN):
        return "lora_down", key_after_strip[: -len(_LORA_DOWN)]
    if key_after_strip.endswith(_LORA_UP):
        return "lora_up", key_after_strip[: -len(_LORA_UP)]
    if key_after_strip.endswith(_DIFF_B):
        return "diff_b", key_after_strip[: -len(_DIFF_B)]
    if key_after_strip.endswith(_DIFF):
        return "diff", key_after_strip[: -len(_DIFF)]
    raise ValueError(f"unknown LoRA suffix in key: {key_after_strip!r}")


def _merge_lora_state_dict(
    model: torch.nn.Module,
    lora_sd: dict[str, torch.Tensor],
    *,
    prefix_strip: str,
) -> int:
    """Merge a lightx2v-format LoRA `state_dict` into `model` parameters in-place.

    See module docstring for the three delta families. Raises ``KeyError`` listing
    every base whose target parameter is missing or whose lora pair is incomplete.
    Returns the total count of merged keys.
    """
    name_to_param = dict(model.named_parameters())
    # Collect deltas per base.
    bases: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        if not k.startswith(prefix_strip):
            continue
        stripped = k[len(prefix_strip):]
        try:
            kind, base = _classify_key(stripped)
        except ValueError:
            continue  # alphas, schedulers, anything else — silently skipped.
        bases.setdefault(base, {})[kind] = v
    # Skip any "alpha" keys present (rare; defaults to r when absent).
    for k, v in lora_sd.items():
        if not k.startswith(prefix_strip):
            continue
        stripped = k[len(prefix_strip):]
        if stripped.endswith(".alpha"):
            base = stripped[: -len(".alpha")]
            bases.setdefault(base, {})["alpha"] = float(v.item())

    unmatched: list[str] = []
    n_merged = 0
    for base, parts in bases.items():
        weight_target = name_to_param.get(f"{base}.weight")
        bias_target   = name_to_param.get(f"{base}.bias")

        # Validate: every base must touch at least one valid target.
        has_lora = "lora_down" in parts and "lora_up" in parts
        has_diff = "diff" in parts
        has_diff_b = "diff_b" in parts
        if "lora_down" in parts and "lora_up" not in parts:
            unmatched.append(f"{base} (orphan lora_down)")
            continue
        if "lora_up" in parts and "lora_down" not in parts:
            unmatched.append(f"{base} (orphan lora_up)")
            continue
        if (has_lora or has_diff) and weight_target is None:
            unmatched.append(f"{base} (no <base>.weight)")
            continue
        if has_diff_b and bias_target is None:
            unmatched.append(f"{base} (no <base>.bias)")
            continue

        if has_lora:
            A = parts["lora_down"]
            B = parts["lora_up"]
            r = A.shape[0]
            alpha = parts.get("alpha", float(r))
            scale = alpha / r
            delta = (scale * (B.float() @ A.float())).to(
                dtype=weight_target.dtype, device=weight_target.device,
            )
            with torch.no_grad():
                weight_target.data.add_(delta)
            n_merged += 2  # counts lora_down + lora_up

        if has_diff:
            delta = parts["diff"].to(
                dtype=weight_target.dtype, device=weight_target.device,
            )
            with torch.no_grad():
                weight_target.data.add_(delta)
            n_merged += 1

        if has_diff_b:
            delta = parts["diff_b"].to(
                dtype=bias_target.dtype, device=bias_target.device,
            )
            with torch.no_grad():
                bias_target.data.add_(delta)
            n_merged += 1

    if unmatched:
        raise KeyError(
            f"{len(unmatched)} LoRA base(s) had no matching target in model: "
            + ", ".join(unmatched[:5])
            + (" ..." if len(unmatched) > 5 else "")
        )
    return n_merged


def _bucket_metas_by_step(
    metas: list[tuple[int, int, int]],
) -> dict[int, list[int]]:
    """Group buffer-row indices by their `step` tag."""
    buckets: dict[int, list[int]] = {}
    for i, (step, _layer, _row) in enumerate(metas):
        buckets.setdefault(step, []).append(i)
    return buckets


def load_distilled_wan_t2v(
    *,
    base_repo_id: str = "Wan-AI/Wan2.1-T2V-14B",
    lora_repo_id: str = "lightx2v/Wan2.1-Distill-Loras",
    lora_filename: str = "wan2.1_t2v_14b_lora_rank64_lightx2v_4step.safetensors",
    device_id: int = 0,
    rank: int = 0,
    t5_cpu: bool = True,
    use_usp: bool = False,
    t5_fsdp: bool = False,
    dit_fsdp: bool = False,
    prefix_strip: Optional[str] = None,
):
    """Construct WanT2V on T2V-14B and merge the lightx2v 4-step distillation
    LoRA into wan_t2v.model in-place. See probe_lightx2v_keys.md for the
    `prefix_strip` rule (defaults to ``"diffusion_model."`` per the probe)."""
    _setup_hf_env()
    _ensure_wan_on_path()

    from huggingface_hub import snapshot_download, hf_hub_download
    from safetensors.torch import load_file
    import wan
    from wan.configs import WAN_CONFIGS

    print(f"[lightx2v] resolving base checkpoint {base_repo_id} in the HF cache ...",
          flush=True)
    # Pass cache_dir explicitly: env-var resolution can be subverted by
    # earlier imports that latched the default $HOME/.cache.
    ckpt_dir = snapshot_download(repo_id=base_repo_id, cache_dir=hf_hub_cache())

    # Wan2.1 stores T2V-14B weights in fp32 (56 GB), and WanT2V.__init__
    # calls .to(self.device) before any dtype cast — that overflows a 48 GB
    # GPU. Patch WanModel.from_pretrained to cast to the configured
    # param_dtype (bf16 for Wan2.1) immediately after loading. Scoped
    # via try/finally so the global class state is restored after
    # construction.
    from wan.modules.model import WanModel
    target_dtype = WAN_CONFIGS["t2v-14B"].param_dtype
    _orig_from_pretrained = WanModel.from_pretrained

    @classmethod
    def _from_pretrained_cast(cls, *a, **kw):
        m = _orig_from_pretrained.__func__(cls, *a, **kw)
        return m.to(target_dtype)

    print(f"[lightx2v] constructing wan.WanT2V on device_id={device_id} "
          f"(t5_cpu={t5_cpu}, dit_dtype={target_dtype}) ...", flush=True)
    WanModel.from_pretrained = _from_pretrained_cast
    try:
        wan_t2v = wan.WanT2V(
            config=WAN_CONFIGS["t2v-14B"],
            checkpoint_dir=ckpt_dir,
            device_id=device_id, rank=rank,
            t5_fsdp=t5_fsdp, dit_fsdp=dit_fsdp, use_usp=use_usp,
            t5_cpu=t5_cpu,
        )
    finally:
        WanModel.from_pretrained = _orig_from_pretrained

    print(f"[lightx2v] downloading LoRA {lora_repo_id}/{lora_filename} ...",
          flush=True)
    lora_path = hf_hub_download(repo_id=lora_repo_id, filename=lora_filename,
                                cache_dir=hf_hub_cache())
    lora_sd = load_file(lora_path, device="cpu")
    print(f"[lightx2v] loaded {len(lora_sd)} LoRA tensors from "
          f"{Path(lora_path).name}", flush=True)

    if prefix_strip is None:
        prefix_strip = "diffusion_model."

    n = _merge_lora_state_dict(wan_t2v.model, lora_sd, prefix_strip=prefix_strip)
    print(f"[lightx2v] merged {n} LoRA key(s) into wan_t2v.model", flush=True)

    _patch_generate_skip_uncond(wan_t2v)
    print("[lightx2v] patched WanT2V.generate to skip uncond pass when "
          "guide_scale==1.0 (true CFG-free)", flush=True)
    return wan_t2v


def _patch_generate_skip_uncond(wan_t2v) -> None:
    """Replace `wan_t2v.generate` with a copy that skips the uncond model
    call when `guide_scale == 1.0`.

    The upstream wan.WanT2V.generate runs cond and uncond unconditionally:
        noise_pred_cond   = self.model(x, **arg_c)[0]
        noise_pred_uncond = self.model(x, **arg_null)[0]
        noise_pred = noise_pred_uncond + guide_scale * (cond - uncond)
    At guide_scale=1.0 the combine is the identity (= cond), so we save the
    second forward pass (and the second hook fire) by short-circuiting to
    `noise_pred = cond` directly. For guide_scale != 1.0 we fall back to
    the upstream behaviour.

    This is what allows downstream hooks to assert `pass_idx + 1 == T`
    instead of `2*T` and avoid an extra pass through the 14B DiT every
    sampling step.
    """
    import math
    import random as _random
    import sys as _sys
    from contextlib import contextmanager
    import torch
    import torch.cuda.amp as _amp
    import torch.distributed as _dist
    from tqdm import tqdm
    from wan.utils.fm_solvers import (
        FlowDPMSolverMultistepScheduler,
        get_sampling_sigmas,
        retrieve_timesteps,
    )
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

    def generate(self, input_prompt, size=(1280, 720), frame_num=81, shift=5.0,
                 sample_solver='unipc', sampling_steps=50, guide_scale=5.0,
                 n_prompt="", seed=-1, offload_model=True):
        """Patched copy of WanT2V.generate: skips uncond pass at guide_scale=1.0."""
        F = frame_num
        target_shape = (self.vae.model.z_dim, (F - 1) // self.vae_stride[0] + 1,
                        size[1] // self.vae_stride[1],
                        size[0] // self.vae_stride[2])
        seq_len = math.ceil((target_shape[2] * target_shape[3]) /
                            (self.patch_size[1] * self.patch_size[2]) *
                            target_shape[1] / self.sp_size) * self.sp_size

        if n_prompt == "":
            n_prompt = self.sample_neg_prompt
        seed = seed if seed >= 0 else _random.randint(0, _sys.maxsize)
        seed_g = torch.Generator(device=self.device)
        seed_g.manual_seed(seed)

        if not self.t5_cpu:
            self.text_encoder.model.to(self.device)
            context = self.text_encoder([input_prompt], self.device)
            context_null = self.text_encoder([n_prompt], self.device)
            if offload_model:
                self.text_encoder.model.cpu()
        else:
            context = self.text_encoder([input_prompt], torch.device('cpu'))
            context_null = self.text_encoder([n_prompt], torch.device('cpu'))
            context = [t.to(self.device) for t in context]
            context_null = [t.to(self.device) for t in context_null]

        noise = [torch.randn(target_shape[0], target_shape[1],
                             target_shape[2], target_shape[3],
                             dtype=torch.float32, device=self.device,
                             generator=seed_g)]

        @contextmanager
        def noop_no_sync():
            yield

        no_sync = getattr(self.model, 'no_sync', noop_no_sync)
        skip_uncond = (guide_scale == 1.0)

        with _amp.autocast(dtype=self.param_dtype), torch.no_grad(), no_sync():
            if sample_solver == 'unipc':
                sample_scheduler = FlowUniPCMultistepScheduler(
                    num_train_timesteps=self.num_train_timesteps,
                    shift=1, use_dynamic_shifting=False)
                sample_scheduler.set_timesteps(
                    sampling_steps, device=self.device, shift=shift)
                timesteps = sample_scheduler.timesteps
            elif sample_solver == 'dpm++':
                sample_scheduler = FlowDPMSolverMultistepScheduler(
                    num_train_timesteps=self.num_train_timesteps,
                    shift=1, use_dynamic_shifting=False)
                sampling_sigmas = get_sampling_sigmas(sampling_steps, shift)
                timesteps, _ = retrieve_timesteps(
                    sample_scheduler, device=self.device, sigmas=sampling_sigmas)
            else:
                raise NotImplementedError("Unsupported solver.")

            latents = noise
            arg_c    = {'context': context,      'seq_len': seq_len}
            arg_null = {'context': context_null, 'seq_len': seq_len}

            for _, t in enumerate(tqdm(timesteps)):
                latent_model_input = latents
                timestep = torch.stack([t])
                self.model.to(self.device)
                noise_pred_cond = self.model(
                    latent_model_input, t=timestep, **arg_c)[0]
                if skip_uncond:
                    noise_pred = noise_pred_cond
                else:
                    noise_pred_uncond = self.model(
                        latent_model_input, t=timestep, **arg_null)[0]
                    noise_pred = noise_pred_uncond + guide_scale * (
                        noise_pred_cond - noise_pred_uncond)
                temp_x0 = sample_scheduler.step(
                    noise_pred.unsqueeze(0), t, latents[0].unsqueeze(0),
                    return_dict=False, generator=seed_g)[0]
                latents = [temp_x0.squeeze(0)]

            x0 = latents
            if offload_model:
                self.model.cpu()
                torch.cuda.empty_cache()
            if self.rank == 0:
                videos = self.vae.decode(x0)

        del noise, latents, sample_scheduler
        if offload_model:
            import gc
            gc.collect()
            torch.cuda.synchronize()
        if _dist.is_initialized():
            _dist.barrier()
        return videos[0] if self.rank == 0 else None

    import types as _types
    wan_t2v.generate = _types.MethodType(generate, wan_t2v)
