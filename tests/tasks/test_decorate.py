# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from rdkit import Chem

from synclaw.tasks.decorate import EDIT_SMARTS, decorate_smiles, decorate_targets

TARGETS = [
    "CC(=O)Nc1ccc(O)cc1",  # amide N-H, phenol O-H, aromatic C-H
    "Clc1ccccc1",  # aryl chloride
    "CCN(CC)CC",  # no N-H, no aromatic ring, but CH2 sites
    "C1CC1",  # ring CH2 only: none of the non-ring edits apply
]


def _canonical(smiles: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def test_decorated_smiles_is_valid_and_differs_from_parent() -> None:
    for parent in TARGETS[:3]:
        result = decorate_smiles(parent, random.Random(0))
        assert result is not None
        name, product = result
        assert name in EDIT_SMARTS
        assert Chem.MolFromSmiles(product) is not None
        assert product != _canonical(parent)


def test_no_applicable_edit_returns_none() -> None:
    assert decorate_smiles("C1CC1", random.Random(0)) is None


def test_decoration_is_deterministic_per_seed() -> None:
    first = decorate_smiles(TARGETS[0], random.Random(7))
    second = decorate_smiles(TARGETS[0], random.Random(7))
    assert first == second


def test_single_edit_only_changes_the_named_site() -> None:
    name, product = decorate_smiles("Clc1ccccc1", random.Random(0), edits=["Cl_to_F"]) or (
        None,
        None,
    )
    assert name == "Cl_to_F"
    assert product == _canonical("Fc1ccccc1")


def test_size_limits_and_avoid_are_respected() -> None:
    assert decorate_smiles(TARGETS[0], random.Random(0), max_num_atoms=5) is None
    assert decorate_smiles(TARGETS[0], random.Random(0), mw_max=10.0) is None
    only = decorate_smiles("Clc1ccccc1", random.Random(0), edits=["Cl_to_F"])
    assert only is not None
    assert (
        decorate_smiles("Clc1ccccc1", random.Random(0), edits=["Cl_to_F"], avoid={only[1]}) is None
    )


def test_decorate_targets_writes_targets_and_sidecar(tmp_path: Path) -> None:
    source = tmp_path / "targets.tsv"
    # A route column must be ignored: only the first column is read.
    source.write_text("\n".join(f"{smiles}\tsome;route" for smiles in TARGETS) + "\n")
    output = tmp_path / "out" / "decorated.tsv"
    summary = decorate_targets(source, output, seed=1)

    lines = output.read_text().splitlines()
    assert summary["input_targets"] == len(TARGETS)
    assert summary["decorated"] == len(lines) == 3  # the cyclopropane has no applicable edit
    assert summary["undecorated"] == 1
    assert len(set(lines)) == len(lines)
    assert not set(lines) & {_canonical(smiles) for smiles in TARGETS}

    rows = [row.split("\t") for row in Path(f"{output}.decorations.tsv").read_text().splitlines()]
    assert rows[0] == ["target", "parent", "edit", "tanimoto"]
    assert {row[0] for row in rows[1:]} == set(lines)
    assert all(0.0 < float(row[3]) < 1.0 for row in rows[1:])
    assert json.loads(Path(f"{output}.stats.json").read_text())["decorated"] == 3


def test_fraction_zero_and_keep_undecorated(tmp_path: Path) -> None:
    source = tmp_path / "targets.tsv"
    source.write_text("\n".join(TARGETS) + "\n")
    dropped = decorate_targets(source, tmp_path / "a.tsv", fraction=0.0)
    assert dropped["decorated"] == 0
    assert (tmp_path / "a.tsv").read_text() == ""
    kept = decorate_targets(source, tmp_path / "b.tsv", fraction=0.0, keep_undecorated=True)
    assert kept["decorated"] == 0
    assert (tmp_path / "b.tsv").read_text().splitlines() == TARGETS


def test_unknown_edit_and_bad_fraction_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "targets.tsv"
    source.write_text("CCO\n")
    with pytest.raises(ValueError, match="unknown edits"):
        decorate_targets(source, tmp_path / "o.tsv", edits=["nope"])
    with pytest.raises(ValueError, match="fraction"):
        decorate_targets(source, tmp_path / "o.tsv", fraction=1.5)


def test_header_and_unparseable_lines_are_skipped_not_written(tmp_path: Path) -> None:
    source = tmp_path / "targets.tsv"
    source.write_text("SMILES\n" + "\n".join(TARGETS) + "\nnot-a-molecule\n\n")
    output = tmp_path / "o.tsv"
    summary = decorate_targets(source, output, fraction=0.0, keep_undecorated=True)
    assert summary["input_targets"] == len(TARGETS)
    assert summary["unparseable_skipped"] == 1  # the header is not counted, the junk line is
    assert output.read_text().splitlines() == TARGETS
    headerless = tmp_path / "plain.tsv"
    headerless.write_text("\n".join(TARGETS) + "\n")
    assert decorate_targets(headerless, tmp_path / "p.tsv", seed=1)["decorated"] == 3
