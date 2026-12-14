from pathlib import Path

import pytest

from forgevision_ml.data.records import ImageRecord
from forgevision_ml.data.splits import find_leakage, stratified_group_split, write_split_csv

FRACTIONS = {"train": 0.6, "val": 0.2, "test": 0.2}


def _records(tmp_path: Path, labels: dict[str, int], group_size: int = 1) -> list[ImageRecord]:
    records = []
    for label, count in labels.items():
        for i in range(count):
            path = tmp_path / label / f"{i:04d}.png"
            group = f"{label}-group-{i // group_size}"
            records.append(ImageRecord(path=path, label=label, split="train", group=group))
    return records


def test_same_seed_gives_identical_split(tmp_path: Path) -> None:
    records = _records(tmp_path, {"a": 20, "b": 20})

    first = stratified_group_split(records, FRACTIONS, seed=7)
    second = stratified_group_split(records, FRACTIONS, seed=7)

    assert {k: [r.path for r in v] for k, v in first.items()} == {k: [r.path for r in v] for k, v in second.items()}


def test_different_seed_changes_split(tmp_path: Path) -> None:
    records = _records(tmp_path, {"a": 30, "b": 30})

    first = stratified_group_split(records, FRACTIONS, seed=1)
    second = stratified_group_split(records, FRACTIONS, seed=2)

    assert [r.path for r in first["train"]] != [r.path for r in second["train"]]


def test_every_record_is_assigned_exactly_once(tmp_path: Path) -> None:
    records = _records(tmp_path, {"a": 17, "b": 9, "c": 11})

    split_map = stratified_group_split(records, FRACTIONS, seed=3)

    assigned = [r.path for members in split_map.values() for r in members]
    assert sorted(assigned) == sorted(r.path for r in records)


def test_each_label_is_represented_in_every_split(tmp_path: Path) -> None:
    records = _records(tmp_path, {"a": 30, "b": 30})

    split_map = stratified_group_split(records, FRACTIONS, seed=5)

    for split in ("train", "val", "test"):
        labels = {r.label for r in split_map[split]}
        assert labels == {"a", "b"}, split


def test_groups_never_span_splits(tmp_path: Path) -> None:
    records = _records(tmp_path, {"a": 40, "b": 40}, group_size=4)

    split_map = stratified_group_split(records, FRACTIONS, seed=11)

    assert find_leakage(split_map) == []
    for split, members in split_map.items():
        groups_here = {r.group for r in members}
        for other, other_members in split_map.items():
            if other != split:
                assert groups_here.isdisjoint({r.group for r in other_members})


def test_fractions_must_sum_to_one(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        stratified_group_split(_records(tmp_path, {"a": 4, "b": 4}), {"train": 0.5, "val": 0.2, "test": 0.2}, seed=0)


def test_fractions_need_exact_keys(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly the keys"):
        stratified_group_split(_records(tmp_path, {"a": 4, "b": 4}), {"train": 1.0}, seed=0)


def test_find_leakage_detects_shared_path_and_group(tmp_path: Path) -> None:
    shared = ImageRecord(path=tmp_path / "x.png", label="a", split="train", group="g1")
    duplicate = ImageRecord(path=tmp_path / "x.png", label="a", split="test", group="g1")

    problems = find_leakage({"train": [shared], "test": [duplicate]})

    assert problems
    assert any("path:" in p for p in problems)
    assert any("group:g1" in p for p in problems)


def test_split_csv_hash_is_stable_and_relative(tmp_path: Path) -> None:
    root = tmp_path / "data"
    records = [
        ImageRecord(path=root / "train" / "a" / "1.png", label="a", split="train"),
        ImageRecord(path=root / "test" / "b" / "2.png", label="b", split="test"),
    ]
    split_map = {"train": [records[0]], "val": [], "test": [records[1]]}

    first = write_split_csv(split_map, tmp_path / "out" / "split.csv", root)
    second = write_split_csv(split_map, tmp_path / "out" / "split.csv", root)

    assert first == second
    content = (tmp_path / "out" / "split.csv").read_text(encoding="utf-8")
    assert "train/a/1.png" in content
    assert str(tmp_path) not in content  # paths are stored relative to the dataset root
