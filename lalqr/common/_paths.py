"""Locate the upstream model repositories and the Hugging Face cache.

Every script in this repository understands the following environment
variables:

  WAN_REPO            path to a clone of https://github.com/Wan-Video/Wan2.1
                      (provides the ``wan`` package). Not needed if ``wan`` is
                      pip-installed into the active environment.
  HYV_REPO            path to a clone of
                      https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5
                      (provides the ``hyvideo`` package). Not needed if
                      ``hyvideo`` is importable already.
  LALQR_CACHE_ROOT    optional. When set, the Hugging Face cache is forced to
                      ``$LALQR_CACHE_ROOT/huggingface`` (useful on clusters
                      whose home directories have a small quota). When unset,
                      the standard ``HF_HOME`` / ``~/.cache/huggingface``
                      resolution applies and nothing is modified.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

_UPSTREAM = {
    "wan": ("WAN_REPO", "https://github.com/Wan-Video/Wan2.1"),
    "hyvideo": ("HYV_REPO", "https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5"),
}


def setup_hf_env() -> None:
    """Redirect the Hugging Face cache when ``LALQR_CACHE_ROOT`` is set.

    Called at import time by the model loaders so the variables are in place
    before ``huggingface_hub`` / ``transformers`` / ``diffusers`` read them.
    """
    root = os.environ.get("LALQR_CACHE_ROOT")
    if not root:
        return
    root_path = Path(root).expanduser()
    hf = str(root_path / "huggingface")
    hub = hf + "/hub"
    Path(hub).mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = hf
    os.environ["HUGGINGFACE_HUB_CACHE"] = hub
    os.environ["HF_HUB_CACHE"] = hub
    os.environ["TRANSFORMERS_CACHE"] = hub
    os.environ["XDG_CACHE_HOME"] = str(root_path)


def hf_hub_cache() -> str | None:
    """``cache_dir`` to pass to ``huggingface_hub`` (``None`` = library default)."""
    return os.environ.get("HF_HUB_CACHE") or None


def ensure_upstream(package: str) -> str:
    """Make the upstream ``package`` importable; return the path added (or '').

    Resolution order: the ``*_REPO`` environment variable, then whatever is
    already installed in the environment. Raises a ``RuntimeError`` with
    setup instructions if neither works.
    """
    env_var, url = _UPSTREAM[package]
    repo = os.environ.get(env_var)
    if repo:
        repo = str(Path(repo).expanduser().resolve())
        if not Path(repo, package).is_dir():
            raise RuntimeError(
                f"{env_var}={repo!r} does not contain a `{package}/` package "
                f"directory. Point it at a clone of {url}."
            )
        if repo not in sys.path:
            sys.path.insert(0, repo)
        return repo
    try:
        mod = importlib.import_module(package)
    except ImportError as e:
        raise RuntimeError(
            f"cannot import `{package}`. Clone {url} and set "
            f"{env_var}=/path/to/clone (see README, Environment setup)."
        ) from e
    _check_upstream_version(package, mod, env_var, url)
    return ""


def _check_upstream_version(package: str, mod, env_var: str, url: str) -> None:
    """Guard against a same-named package from a different model release.

    A Wan2.2 checkout also installs a ``wan`` package, but its configs lack the
    ``t2v-14B`` entry this repository needs.
    """
    if package == "wan":
        from wan.configs import WAN_CONFIGS
        if "t2v-14B" not in WAN_CONFIGS:
            raise RuntimeError(
                f"the importable `wan` package ({getattr(mod, '__file__', '?')}) is not "
                f"Wan2.1 (no 't2v-14B' config). Set {env_var} to a clone of {url}."
            )
