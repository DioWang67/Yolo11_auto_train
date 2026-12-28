"""Pretrained backbone weights carried by the repository, for offline stations.

Anomalib's PatchCore and PaDiM build their backbone with
``timm.create_model(..., pretrained=True)``, and timm fetches the weights from
the Hugging Face hub. The stations are offline. In the 2026-12-02 sandbox
PatchCore on a pretrained resnet18 (layer2+layer3) reached AUROC 0.984 on
Cable1/A, where the random backbone a non-pretrained run gets could not
separate anything. That test was split by image, so it is optimistic: against
good boards the model had not seen, the mean is 0.75 (2026-12-28).

The repository therefore carries the hub's own files under
``pre_trained/huggingface/hub`` (Git LFS), pinned by revision and SHA-256, and
training copies them into the hub cache before the model is built. timm then
finds them as if it had downloaded them, online or not.

The weights are ``timm/resnet18.a1_in1k``, Apache-2.0; see
``pre_trained/huggingface/README.md``.
"""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE_ROOT = _REPO_ROOT / "pre_trained" / "huggingface" / "hub"


@dataclass(frozen=True)
class VendoredWeights:
    hub_folder: str  # the hub cache folder name, models--<org>--<name>
    revision: str  # the commit the snapshot came from
    filename: str
    sha256: str


#: Backbone name as Anomalib passes it to timm -> the weights timm fetches for it.
VENDORED_BACKBONES: dict[str, VendoredWeights] = {
    "resnet18": VendoredWeights(
        hub_folder="models--timm--resnet18.a1_in1k",
        revision="491b427b45c94c7fb0e78b5474cc919aff584bbf",
        filename="model.safetensors",
        sha256="80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612",
    ),
}


class PretrainedWeightsError(RuntimeError):
    """The repository's copy of the pretrained weights is missing or not the pinned file."""


def seed_hub_cache(
    backbone: str,
    *,
    source_root: Path | None = None,
    cache_dir: Path | None = None,
) -> bool:
    """Put the repository's weights for ``backbone`` where timm will look for them.

    Args:
        backbone: The backbone name the model is built with (``cfg.backbone``).
        source_root: The vendored hub tree. Defaults to ``pre_trained/huggingface/hub``.
        cache_dir: The hub cache. Defaults to ``huggingface_hub.constants.HF_HUB_CACHE``.

    Returns:
        False when the repository carries no weights for ``backbone``; the
        model will then need the network to fetch them.

    Raises:
        PretrainedWeightsError: The vendored file is missing, is a Git LFS
            pointer, or does not match the pinned SHA-256.
    """
    weights = VENDORED_BACKBONES.get(backbone)
    if weights is None:
        return False
    root = source_root or DEFAULT_SOURCE_ROOT
    source = root / weights.hub_folder / "snapshots" / weights.revision / weights.filename
    if not source.is_file() or _is_lfs_pointer(source):
        raise PretrainedWeightsError(
            f"The pretrained {backbone} weights are not in this checkout ({source}). "
            "They are stored with Git LFS: run `git lfs pull` in Yolo11_auto_train."
        )
    actual = _sha256(source)
    if actual != weights.sha256:
        raise PretrainedWeightsError(
            f"{source} is not the pinned {backbone} weights "
            f"(sha256 {actual} != {weights.sha256})."
        )

    cache = cache_dir or _default_cache_dir()
    target_repo = cache / weights.hub_folder
    target = target_repo / "snapshots" / weights.revision / weights.filename
    if not (target.is_file() and _sha256(target) == weights.sha256):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    ref = target_repo / "refs" / "main"
    if not ref.is_file() or ref.read_text(encoding="utf-8").strip() != weights.revision:
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(weights.revision, encoding="utf-8")
    return True


def _default_cache_dir() -> Path:
    from huggingface_hub import constants  # imported late: only needed to seed

    return Path(constants.HF_HUB_CACHE)


def _is_lfs_pointer(path: Path) -> bool:
    if path.stat().st_size > 1024:
        return False
    return path.read_bytes().startswith(b"version https://git-lfs")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
