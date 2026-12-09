# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decorate generated targets with one small edit that the reaction templates do not make.

`generate-targets` builds every target from a route the templates can replay, so a model that
finds any route reproduces the target exactly. That is a poor test of the fallback case, where
the best a model can do is submit a close analogue. `decorate-targets` takes an existing target
file and applies one random edit (an aromatic C-H to C-F, C-Cl or C-CH3, an N- or O-methylation,
a halogen swap, or an added methyl on a free CH2) to each target. The undecorated parent is
usually a close analogue and still reachable, while the decorated molecule normally is not.

This is a post-hoc step on a finished target file, not part of generation. It does not prove a
decorated target is unreachable: a template or building block may still produce it, so profile
a model's rollouts before relying on it.
"""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from synclaw.core.chem import unscoreable_reason

# Edit name -> reaction SMARTS. Each is a single-atom or single-group change.
EDIT_SMARTS: dict[str, str] = {
    "ar_F": "[c;H1:1]>>[c:1]F",
    "ar_Cl": "[c;H1:1]>>[c:1]Cl",
    "ar_Me": "[c;H1:1]>>[c:1]C",
    "N_Me": "[N;H1;X3;!$(N-[#6]=[#7,#8,#16]);!$(N=*);!$(N#*);!$(N-a):1]>>[N:1]C",
    "amide_NMe": "[N;H1;X3;$(N-C=O):1]>>[N:1]C",
    "O_Me": "[O;H1;X2;!$(O-C=O);!$(O-[#7,#15,#16]):1]>>[O:1]C",
    "Cl_to_F": "[c:1]Cl>>[c:1]F",
    "Cl_to_Br": "[c:1]Cl>>[c:1]Br",
    "F_to_Cl": "[c:1]F>>[c:1]Cl",
    "CH2_to_CHMe": "[C;H2;X4;!R:1]>>[C:1]C",
}
DEFAULT_MAX_NUM_ATOMS = 80
SIDECAR_HEADER = "target\tparent\tedit\ttanimoto\n"


def _progress(message: str) -> None:
    print(f"decorate-targets: {message}", file=sys.stderr, flush=True)


def decorate_smiles(
    smiles: str,
    rng: random.Random,
    *,
    edits: Sequence[str] = tuple(EDIT_SMARTS),
    max_num_atoms: int = DEFAULT_MAX_NUM_ATOMS,
    mw_max: float | None = None,
    avoid: frozenset[str] | set[str] = frozenset(),
) -> tuple[str, str] | None:
    """Return `(edit name, decorated canonical SMILES)`, or None if no listed edit applies.

    Edits are tried in a random order and sites in a random order, so the result is a function
    of `rng` alone. A product is skipped if it equals the parent, is in `avoid`, is
    unparseable, or breaks `max_num_atoms` or `mw_max`.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    parent = Chem.MolToSmiles(mol)
    names = list(edits)
    rng.shuffle(names)
    for name in names:
        reaction = AllChem.ReactionFromSmarts(EDIT_SMARTS[name])
        products: set[str] = set()
        for outcome in reaction.RunReactants((mol,)):
            try:
                Chem.SanitizeMol(outcome[0])
                products.add(Chem.MolToSmiles(outcome[0]))
            except Exception:  # noqa: BLE001 - an edit that does not sanitize is just not applicable
                continue
        candidates = sorted(products - {parent} - set(avoid))
        rng.shuffle(candidates)
        for candidate in candidates:
            product = Chem.MolFromSmiles(candidate)
            if product is None or product.GetNumAtoms() > max_num_atoms:
                continue
            if mw_max is not None and Descriptors.MolWt(product) > mw_max:
                continue
            return name, candidate
    return None


def tanimoto(first: str, second: str) -> float:
    """Morgan (radius 2, 2048 bit) Tanimoto similarity between two SMILES."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return DataStructs.TanimotoSimilarity(
        generator.GetFingerprint(Chem.MolFromSmiles(first)),
        generator.GetFingerprint(Chem.MolFromSmiles(second)),
    )


def decorate_targets(
    input_path: str | Path,
    output: str | Path,
    *,
    seed: int = 0,
    fraction: float = 1.0,
    edits: Sequence[str] = tuple(EDIT_SMARTS),
    max_num_atoms: int = DEFAULT_MAX_NUM_ATOMS,
    mw_max: float | None = None,
    require_scoreable: bool = True,
    keep_undecorated: bool = False,
    exclude: str | Path | None = None,
) -> dict[str, Any]:
    """Decorate the first column of a targets TSV into `output`, plus a `.decorations.tsv` sidecar.

    `output` has one target per line, so it can go straight to `make-taskset`. A row is
    decorated with probability `fraction`. A row that is not drawn, or has no applicable edit,
    is dropped unless `keep_undecorated` is set, in which case the parent is written as is. The
    sidecar lists `target`, `parent`, `edit` and `tanimoto` for each decorated row only. The input
    may start with a `SMILES` header line; it and any other unparseable line are skipped and
    counted as `unparseable_skipped`.
    """
    unknown = sorted(set(edits) - set(EDIT_SMARTS))
    if unknown:
        raise ValueError(f"unknown edits: {unknown}; choose from {sorted(EDIT_SMARTS)}")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1")

    avoid: set[str] = set()
    if exclude:
        with open(exclude) as handle:
            avoid = {line.split("\t", 1)[0].strip() for line in handle if line.strip()}
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    rows = [line.split("\t", 1)[0].strip() for line in Path(input_path).read_text().splitlines()]
    rows = [row for row in rows if row]
    if rows and rows[0].upper() == "SMILES":  # the optional header `read_smiles_file` also skips
        rows = rows[1:]
    # A line that is not a molecule is never written out, even with `keep_undecorated`: it could
    # only become a bogus task downstream.
    parents = [row for row in rows if Chem.MolFromSmiles(row) is not None]
    unparseable = len(rows) - len(parents)
    avoid |= set(parents)  # a decorated target must not collide with an undecorated one

    rng = random.Random(seed)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sidecar = Path(f"{output}.decorations.tsv")
    decorated = undecorated = unscoreable = 0
    by_edit: dict[str, int] = {}
    seen: set[str] = set()
    with open(output, "w") as out, open(sidecar, "w") as side:
        side.write(SIDECAR_HEADER)
        for parent in parents:
            drawn = rng.random() < fraction
            result = (
                decorate_smiles(
                    parent,
                    rng,
                    edits=edits,
                    max_num_atoms=max_num_atoms,
                    mw_max=mw_max,
                    avoid=avoid | seen,
                )
                if drawn
                else None
            )
            if result is not None and require_scoreable and unscoreable_reason(result[1]):
                unscoreable += 1
                result = None
            if result is None:
                undecorated += 1
                if keep_undecorated:
                    out.write(parent + "\n")
                continue
            name, product = result
            seen.add(product)
            out.write(product + "\n")
            side.write(f"{product}\t{parent}\t{name}\t{tanimoto(parent, product):.3f}\n")
            decorated += 1
            by_edit[name] = by_edit.get(name, 0) + 1

    summary = {
        "output": str(output),
        "sidecar": str(sidecar),
        "input_targets": len(parents),
        "unparseable_skipped": unparseable,
        "decorated": decorated,
        "undecorated": undecorated,
        "unscoreable_dropped": unscoreable,
        "by_edit": dict(sorted(by_edit.items())),
        "seed": seed,
        "fraction": fraction,
    }
    Path(f"{output}.stats.json").write_text(json.dumps(summary, indent=2) + "\n")
    _progress(f"decorated {decorated} of {len(parents)} targets into {output}")
    return summary
