# Pretrained backbone weights for offline stations

The stations have no network access. Anomalib's PatchCore and PaDiM build their
backbone with `timm.create_model(..., pretrained=True)`, and timm fetches the
weights from the Hugging Face hub. This folder holds the hub's own files.
Before a model is built, `src/picture_tool/train/pretrained_weights.py`
copies them into the hub cache, so timm finds them as if it had downloaded
them, with or without a network.

| Backbone | Hub repository | Revision | File | SHA-256 |
|---|---|---|---|---|
| `resnet18` | [`timm/resnet18.a1_in1k`](https://huggingface.co/timm/resnet18.a1_in1k) | `491b427b45c94c7fb0e78b5474cc919aff584bbf` | `model.safetensors` (46,807,446 bytes) | `80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612` |

- **Layout**: `hub/` mirrors the hub cache (`models--<org>--<name>/refs/main`,
  `snapshots/<revision>/<file>`). Do not rename anything in it.
- **Storage**: the weights are stored with Git LFS. On a checkout without
  them, training stops and says to run `git lfs pull`. It never trains on a
  random backbone instead.
- **Pin**: `pretrained_weights.VENDORED_BACKBONES` pins the revision and
  SHA-256. A file that does not match is refused. To change the weights,
  change both together.

## Licence and attribution

`timm/resnet18.a1_in1k` is released under the Apache License 2.0; a copy is in
`LICENSE-APACHE-2.0.txt`. The model card describes it as a ResNet-18 trained
on ImageNet-1k in `timm` (PyTorch Image Models) with the "ResNet strikes
back" A1 recipe. The card also cites:
- "ResNet strikes back: An improved training procedure in timm" (arXiv:2110.00476);
- "Deep Residual Learning for Image Recognition" (arXiv:1512.03385);
- the PyTorch Image Models repository (doi:10.5281/zenodo.4414861).

The files are redistributed unmodified.
