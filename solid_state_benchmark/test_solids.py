import json
import gzip
import yaml
from pathlib import Path
from pymatgen.core import Composition, Structure
from typing import Literal
import numpy as np
from atomate2.forcefields import MLFF
from atomate2.forcefields.flows.eos import ForceFieldEosMaker
from atomate2.forcefields.jobs import ForceFieldRelaxMaker

from jobflow import JobStore, run_locally
from maggma.stores import MemoryStore


ref_data = yaml.safe_load(Path("solid_state_test.yaml").read_text())


def get_prototypes(
    formula: str, a0: float, space_group: Literal["F-43m", "Fd-3m", "Fm-3m", "Im-3m"]
):
    comp = Composition(formula)

    fac = 1
    if space_group in {"Fd-3m", "F-43m", "Fm-3m"}:
        cell = [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]
        if space_group in {
            "Fd-3m",
            "F-43m",
        }:
            basis = [
                [
                    0.0,
                ]
                * 3,
                [0.25] * 3,
            ]
            if len(comp.elements) == 1:
                fac = 2
        elif space_group == "Fm-3m":
            if len(comp.elements) == 1:
                basis = [[0.0] * 3]
            elif len(comp.elements) == 2:
                basis = [[0.0] * 3, [0.5] * 3]
            else:
                raise ValueError(
                    f"Cannot handle structures with {len(comp.elements)} elements"
                )

    elif space_group in {"Im-3m"}:
        cell = [[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]]
        basis = [[0.0] * 3]
    else:
        raise ValueError(f"Unknown space group {space_group}")

    return Structure(
        a0 * np.array(cell),
        comp.elements * fac,
        basis,
        coords_are_cartesian=False,
    )


def get_eos_flow(structure, force_field_name, calculator_kwargs: dict | None = None):

    eles = set(structure.composition.as_dict())

    max_strain = 0.1
    nframes = 15
    if eles == {"K"} or eles == {"Rb"}:
        max_strain = 0.25
        nframes = 25
    return ForceFieldEosMaker(
        eos_relax_maker=ForceFieldRelaxMaker(
            name=structure.formula,
            force_field_name=force_field_name,
            relax_cell=False,
            relax_kwargs={
                "fmax": 0.02,
            },
            calculator_kwargs=calculator_kwargs or {},
        ),
        initial_relax_maker=ForceFieldRelaxMaker(
            force_field_name=force_field_name,
            relax_cell=False,
            relax_kwargs={"fmax": 0.05},
            calculator_kwargs=calculator_kwargs or {},
        ),
        linear_strain=(-0.1, max_strain),
        number_of_frames=nframes,
    ).make(structure)


def job_store():
    return JobStore(MemoryStore(), additional_stores={"data": MemoryStore()})


def run_tests(force_field_name: str, calculator_kwargs: dict | None = None):
    stats = []
    for doc in ref_data:

        init_struct = get_prototypes(
            doc["formula"], 1.02 * doc["a0"], doc["spacegroup"]
        )
        flow = get_eos_flow(
            init_struct, force_field_name, calculator_kwargs=calculator_kwargs
        )
        resp = run_locally(flow, store=job_store())

        eos_output = [v for v in resp.values() if isinstance(v[1].output, dict)][0][
            1
        ].output["relax"]

        for eos_model_name in ("vinet", "birch_murnaghan", "murnaghan"):
            if eos := eos_output["EOS"][eos_model_name]:
                break
        if not eos.get("v0"):
            stats += [
                {
                    **{k: doc[k] for k in ("formula", "spacegroup")},
                    "a0_error": float("inf"),
                    "a0_pe": float("inf"),
                    "b0_error": float("inf"),
                    "b0_pe": float("inf"),
                    "eos_model": None,
                }
            ]
            continue

        final_struct = init_struct.scale_lattice(eos["v0"])
        a0 = final_struct.to_conventional().lattice.a
        stats += [
            {
                **{k: doc[k] for k in ("formula", "spacegroup")},
                "a0_error": a0 - doc["a0"],
                "a0_pe": 100 * (a0 / doc["a0"] - 1.0),
                "b0_error": eos["b0 GPa"] - doc["b0"],
                "b0_pe": 100 * (eos["b0 GPa"] / doc["b0"] - 1.0),
                "eos_model": eos_model_name,
            }
        ]

    return stats


if __name__ == "__main__":

    models = {
        "M3GNet-MatPES": "M3GNet-MatPES",
        "MACE-MP-ALOE-MatPES": "MP-ALOE-MatPES",
        "MACE-MPA-0": "MPA-0",
        "MACE-MP-ALOE": "MP-ALOE",
        "MACE-MatPES": "MatPES",
    }

    output_path = Path("mace_tests.json.gz")
    if output_path.exists():
        with gzip.open(output_path, "rt") as f:
            stats = json.load(f)
    else:
        stats = []

    have_run = set([doc["dataset"] for doc in stats])
    to_run = [k for k, v in models.items() if v not in have_run]
    print(have_run, to_run)

    for calc in to_run:

        kwargs = {}
        ff_name = MLFF("MACE-MPA-0")

        if calc == "MACE-MP-ALOE-MatPES":
            kwargs = {"model": Path("models/MPALOE_MatPES_combined.model").absolute()}
        elif calc == "MACE-MP-ALOE":
            kwargs = {"model": Path("models/MPALOE.model").absolute()}

        elif calc == "MACE-MatPES":
            kwargs = {"model": Path("models/MatPES.model").absolute()}

        elif calc == "M3GNet-MatPES":
            kwargs = {
                "architecture": "M3GNet",
            }
            ff_name = MLFF("MATPES_R2SCAN")

        new_stats = run_tests(ff_name, calculator_kwargs=kwargs)
        for i in range(len(new_stats)):
            new_stats[i]["dataset"] = models[calc]
        stats += new_stats

    with gzip.open(output_path, "wt") as f:
        json.dump(stats, f)
