"""How many original photos each split holds, behind its augmented copies.

A new model's deploy judgement rests on the test split. Before 0.7.0 the report
counted files, so 10 photos with about 9 augmented copies each read as
"test=99" (TrialPCB sandbox run, 2026-12-21).
"""

from __future__ import annotations

import json
from pathlib import Path

from picture_tool.split.dataset_splitter import SourceCount, split_source_counts


def _provenance(dataset_dir: Path, rows: list[tuple[str, str]]) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    images = [
        {"split": split, "file_name": name, "source_path": "", "sha256": "", "sample_id": ""}
        for split, name in rows
    ]
    payload = {"schema_version": 1, "images": images}
    (dataset_dir / "training_provenance.json").write_text(json.dumps(payload), encoding="utf-8")


def test_augmented_copies_count_as_images_but_not_as_originals(tmp_path):
    _provenance(
        tmp_path,
        [
            ("test", "a.jpg"),
            ("test", "a_aug_1.png"),
            ("test", "a_aug_2.png"),
            ("test", "b.jpg"),
            ("test", "b_aug_1.png"),
            ("train", "c.jpg"),
            ("train", "c_aug_1.png"),
        ],
    )

    assert split_source_counts(tmp_path) == {
        "test": SourceCount(images=5, originals=2),
        "train": SourceCount(images=2, originals=1),
    }


def test_originals_are_the_families_the_split_keeps_together(tmp_path):
    """Copies whose original did not survive still come from one photo."""
    _provenance(tmp_path, [("val", "d_aug_3.png"), ("val", "d_aug_4.png")])

    assert split_source_counts(tmp_path) == {"val": SourceCount(images=2, originals=1)}


def test_without_a_readable_provenance_record_nothing_is_counted(tmp_path):
    assert split_source_counts(tmp_path) == {}

    (tmp_path / "training_provenance.json").write_text("not json", encoding="utf-8")
    assert split_source_counts(tmp_path) == {}
