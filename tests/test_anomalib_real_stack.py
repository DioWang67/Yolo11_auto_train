"""Train, package and reload a tiny real Anomalib model end to end.

Every other Anomalib test replaces training with a stub, and
test_color_integration swaps torch for a MagicMock for the rest of the
session. This one runs in a fresh interpreter so the real stack is exercised:
Folder datamodule, model pre-processor, Engine.fit, the compatibility stamp,
and a weights_only reload that reproduces the stamped probe score.
"""

import json
import os
import subprocess
import sys
import textwrap
from importlib.util import find_spec
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    find_spec("anomalib") is None, reason="anomalib is not installed"
)

SCRIPT = textwrap.dedent(
    """
    import json, sys, warnings
    from pathlib import Path
    warnings.filterwarnings("ignore")
    import cv2, numpy as np
    from picture_tool.train import anomalib_compat, anomalib_trainer

    root = Path(sys.argv[1])
    normal = root / "data" / "train" / "good"
    normal.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for index in range(10):
        image = np.full((64, 64, 3), 120, np.uint8)
        image += rng.integers(0, 12, image.shape, dtype=np.uint8)
        cv2.imwrite(str(normal / f"{index}.png"), image)

    trained = anomalib_trainer.train_anomalib_folder(
        root / "data", product="P", area="A", project=root / "runs",
        model="padim", image_size=64, batch_size=4, max_epochs=1,
        accelerator="cpu", devices=1, pre_trained=False, tmp_dir=root / "tmp",
    )
    # A stamp round trip, not a deployment: the run has no abnormal images.
    packaged = anomalib_trainer.package_anomalib_run(
        trained.run_dir, output_dir=root / "packages", product="P", area="A",
        allow_unvalidated=True,
    )
    stamp = json.loads(packaged.manifest_path.read_text(encoding="utf-8"))["compatibility"]
    model = anomalib_compat.load_model(stamp["class_path"], packaged.checkpoint_path)
    rescored = anomalib_compat.raw_score(model, anomalib_compat.probe_image(stamp["image_size"]))
    print(json.dumps({"stamp": stamp, "rescored": rescored}))
    """
)

# Two trainings of the same images in one interpreter: if the second run starts
# from whatever random state the first left behind, the models differ.
REPRODUCIBILITY_SCRIPT = textwrap.dedent(
    """
    import json, sys, warnings
    from pathlib import Path
    warnings.filterwarnings("ignore")
    import cv2, numpy as np, torch
    from picture_tool.train import anomalib_compat, anomalib_trainer

    root = Path(sys.argv[1])
    normal = root / "data" / "train" / "good"
    normal.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for index in range(10):
        image = np.full((64, 64, 3), 120, np.uint8)
        image += rng.integers(0, 12, image.shape, dtype=np.uint8)
        cv2.imwrite(str(normal / f"{index}.png"), image)

    states = []
    for attempt in ("first", "second"):
        trained = anomalib_trainer.train_anomalib_folder(
            root / "data", product="P", area="A", project=root / attempt,
            model="patchcore", image_size=64, batch_size=4, max_epochs=1,
            accelerator="cpu", devices=1, pre_trained=False, tmp_dir=root / f"tmp_{attempt}",
        )
        packaged = anomalib_trainer.package_anomalib_run(
            trained.run_dir, output_dir=root / "packages" / attempt, product="P", area="A",
            allow_unvalidated=True,
        )
        stamp = json.loads(packaged.manifest_path.read_text(encoding="utf-8"))["compatibility"]
        model = anomalib_compat.load_model(stamp["class_path"], packaged.checkpoint_path)
        states.append(model.state_dict())

    def same(a, b):
        # Without abnormal images the pixel threshold is NaN in both runs,
        # and NaN never equals NaN: compare where the NaNs are, then the rest.
        if a.is_floating_point():
            return a.shape == b.shape and torch.equal(a.isnan(), b.isnan()) and torch.equal(a.nan_to_num(), b.nan_to_num())
        return torch.equal(a, b)

    first, second = states
    bank = next(key for key in first if key.endswith("memory_bank"))
    print(json.dumps({
        "same_keys": sorted(first) == sorted(second),
        "differing": sorted(key for key in first if key in second and not same(first[key], second[key])),
        "memory_bank_rows": int(first[bank].shape[0]),
    }))
    """
)


def _run_in_fresh_interpreter(script, tmp_path):
    import picture_tool

    # CI puts src on PYTHONPATH as a relative path, which the child process
    # would resolve against tmp_path. Hand it the absolute source root.
    env = dict(os.environ)
    source_root = str(Path(picture_tool.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (source_root, env.get("PYTHONPATH", "")) if part
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        # The child's logs carry UTF-8; the locale codec (cp950 on a zh-TW
        # station) failed to decode them and left stderr as None.
        encoding="utf-8",
        errors="replace",
        timeout=900,
        cwd=tmp_path,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    return json.loads(completed.stdout.strip().splitlines()[-1])


# Two real trainings in one child; CI's 60 s per-test limit is sized for unit
# tests, and the child already has its own 900 s limit.
@pytest.mark.timeout(300)
def test_patchcore_trained_twice_on_the_same_images_is_the_same_model(tmp_path):
    # 2026-12-07: two trainings of Cable1/A on identical images moved every
    # score by about 0.14 and flipped 13 of 149 verdicts at the 0.5 threshold,
    # because PatchCore's coreset starts from an unseeded random point.
    result = _run_in_fresh_interpreter(REPRODUCIBILITY_SCRIPT, tmp_path)

    assert result["memory_bank_rows"] > 1  # a coreset was actually sampled
    assert result["same_keys"]
    assert result["differing"] == []


def test_padim_trains_packages_and_reloads_with_its_stamp(tmp_path):
    result = _run_in_fresh_interpreter(SCRIPT, tmp_path)
    stamp = result["stamp"]

    assert stamp["artifact_schema"] == 2
    assert stamp["class_path"] == "anomalib.models.Padim"
    assert stamp["image_size"] == 64
    assert stamp["runtime"]["anomalib"].startswith("2.")
    assert len(stamp["checkpoint_sha256"]) == 64
    # Trained on the picture the station feeds anomalib, and the stamp says so.
    assert stamp["input_transform"]["kind"] == "letterbox_jpeg"
    probe = stamp["probe"]
    assert probe["size"] != stamp["image_size"]  # the resize must actually run
    assert abs(result["rescored"] - probe["raw_pred_score"]) <= probe["abs_tolerance"]
