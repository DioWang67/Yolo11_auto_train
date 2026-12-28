"""Pretrained backbone weights ship with the repository so stations train offline.

PatchCore on a pretrained resnet18 (layer2+layer3) reached AUROC 0.984 on
Cable1/A in the 2026-12-02 sandbox (split by image, so optimistic); a random
backbone separated nothing. timm
fetches those weights from the Hugging Face hub, which an offline station
cannot reach. The repository carries the hub's own files under
pre_trained/huggingface/hub, and training seeds the hub cache from them.
"""

import hashlib
from pathlib import Path

import pytest

from picture_tool.train import pretrained_weights as pw


def _vendor(root: Path, content: bytes = b"resnet18 weights") -> pw.VendoredWeights:
    weights = pw.VendoredWeights(
        hub_folder="models--timm--resnet18.a1_in1k",
        revision="491b427b45c94c7fb0e78b5474cc919aff584bbf",
        filename="model.safetensors",
        sha256=hashlib.sha256(content).hexdigest(),
    )
    target = root / weights.hub_folder / "snapshots" / weights.revision / weights.filename
    target.parent.mkdir(parents=True)
    target.write_bytes(content)
    return weights


@pytest.fixture
def vendored(tmp_path, monkeypatch):
    root = tmp_path / "pre_trained" / "huggingface" / "hub"
    weights = _vendor(root)
    monkeypatch.setitem(pw.VENDORED_BACKBONES, "resnet18", weights)
    return root, weights


def test_the_repository_pins_the_resnet18_the_sandbox_model_used():
    weights = pw.VENDORED_BACKBONES["resnet18"]
    assert weights.hub_folder == "models--timm--resnet18.a1_in1k"
    assert weights.revision == "491b427b45c94c7fb0e78b5474cc919aff584bbf"
    assert weights.sha256 == "80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612"


def test_seeding_puts_the_weights_where_the_hub_cache_looks(vendored, tmp_path):
    root, weights = vendored
    cache = tmp_path / "hf_cache"

    assert pw.seed_hub_cache("resnet18", source_root=root, cache_dir=cache) is True

    snapshot = cache / weights.hub_folder / "snapshots" / weights.revision / weights.filename
    assert snapshot.read_bytes() == b"resnet18 weights"
    assert (cache / weights.hub_folder / "refs" / "main").read_text() == weights.revision


def test_seeding_twice_is_harmless_and_repairs_a_corrupt_cache(vendored, tmp_path):
    root, weights = vendored
    cache = tmp_path / "hf_cache"
    pw.seed_hub_cache("resnet18", source_root=root, cache_dir=cache)
    snapshot = cache / weights.hub_folder / "snapshots" / weights.revision / weights.filename
    snapshot.write_bytes(b"truncated")

    pw.seed_hub_cache("resnet18", source_root=root, cache_dir=cache)

    assert snapshot.read_bytes() == b"resnet18 weights"


def test_a_backbone_without_vendored_weights_is_left_alone(vendored, tmp_path):
    root, _ = vendored
    assert pw.seed_hub_cache("wide_resnet50_2", source_root=root, cache_dir=tmp_path / "c") is False


def test_missing_vendored_weights_fail_with_the_fix(tmp_path, monkeypatch):
    monkeypatch.setitem(
        pw.VENDORED_BACKBONES, "resnet18", _vendor(tmp_path / "elsewhere")
    )
    with pytest.raises(pw.PretrainedWeightsError, match="git lfs pull"):
        pw.seed_hub_cache("resnet18", source_root=tmp_path / "empty", cache_dir=tmp_path / "c")


def test_a_git_lfs_pointer_is_not_mistaken_for_weights(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:80c4\nsize 46807446\n"
    weights = _vendor(root, content=pointer)
    monkeypatch.setitem(pw.VENDORED_BACKBONES, "resnet18", weights)
    with pytest.raises(pw.PretrainedWeightsError, match="git lfs pull"):
        pw.seed_hub_cache("resnet18", source_root=root, cache_dir=tmp_path / "c")


def test_weights_that_do_not_match_the_pin_are_refused(vendored, tmp_path):
    root, weights = vendored
    snapshot = root / weights.hub_folder / "snapshots" / weights.revision / weights.filename
    snapshot.write_bytes(b"someone else's weights")
    with pytest.raises(pw.PretrainedWeightsError, match="sha256"):
        pw.seed_hub_cache("resnet18", source_root=root, cache_dir=tmp_path / "c")


def test_the_checked_out_weights_are_the_pinned_file():
    """Locally (with Git LFS) the vendored file must match its pin; CI has a pointer."""
    weights = pw.VENDORED_BACKBONES["resnet18"]
    path = (
        pw.DEFAULT_SOURCE_ROOT / weights.hub_folder / "snapshots" / weights.revision / weights.filename
    )
    if not path.is_file() or pw._is_lfs_pointer(path):
        pytest.skip("Git LFS weights not pulled in this checkout")
    assert pw._sha256(path) == weights.sha256
