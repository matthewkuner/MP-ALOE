from pathlib import Path
import pandas as pd
from monty.serialization import loadfn, dumpfn
from pymatgen.core import Composition, Element

from atomate2.forcefields.jobs import ForceFieldRelaxMaker
from jobflow import run_locally, JobStore
from maggma.stores import MemoryStore
from emmet.core.mpid import MPID

RESULTS_CACHE = Path(".transuranic_cache")
if not RESULTS_CACHE.exists():
    RESULTS_CACHE.mkdir(exist_ok=True, parents=True)

TRANSURANIC_FILE_NAME = RESULTS_CACHE / "mp_transuranic_benchmark.json.gz"


def fetch_test_data(file_path: str | Path = TRANSURANIC_FILE_NAME):

    if Path(file_path).exists():
        return loadfn(file_path)

    from matminer.datasets import load_dataset
    from mp_api.client import MPRester

    dset = load_dataset("expt_formation_enthalpy_kingsbury")

    target = {Element(ele) for ele in ["U", "Np", "Pu"]}

    contains_target = [
        row.likely_mpid is not None
        and set(Composition(row.formula).elements).intersection(target) > set()
        for _, row in dset.iterrows()
    ]

    subset = dset[contains_target]
    with MPRester() as mpr:
        materials = mpr.materials.summary.search(material_ids=list(subset.likely_mpid))

    ref_data = {"compound": {}}
    for doc in materials:
        mpid = doc.material_id.string
        if (
            doc.composition.reduced_formula
            == Composition(
                subset[subset.likely_mpid == mpid].formula.squeeze()
            ).reduced_formula
        ):
            ref_data["compound"][mpid] = {
                "structure": doc.structure,
                "formation_energy_per_atom": subset[
                    subset.likely_mpid == mpid
                ].expt_form_e.squeeze(),
            }

    required_elements = set()
    for doc in ref_data["compound"].values():
        required_elements.update({ele.name for ele in doc["structure"].composition})

    ref_data["elemental"] = {
        ele: {"energy_above_hull": float("inf"), "structure": None, "material_id": None}
        for ele in required_elements
    }
    with MPRester() as mpr:
        on_hull_docs = mpr.materials.summary.search(
            energy_above_hull=(0.0, 1e-6),
            num_elements=1,
        )
    for doc in on_hull_docs:
        eles = {ele.name for ele in doc.composition}
        ele = next(iter(eles))
        if (
            eles.intersection(required_elements)
            and doc.energy_above_hull < ref_data["elemental"][ele]["energy_above_hull"]
        ):
            ref_data["elemental"][ele]["energy_above_hull"] = doc.energy_above_hull
            ref_data["elemental"][ele]["structure"] = doc.structure
            ref_data["elemental"][ele]["material_id"] = doc.material_id.string

    dumpfn(ref_data, file_path)
    return ref_data


def job_store():
    return JobStore(MemoryStore(), additional_stores={"data": MemoryStore()})


def run_benchmark(**ff_kwargs):

    ref_data = fetch_test_data()

    elemental_energies_per_atom = {}
    elemental_docs = {}
    for ele, meta in ref_data["elemental"].items():
        job = ForceFieldRelaxMaker(**ff_kwargs).make(meta["structure"])
        resp = run_locally(job, store=job_store())
        elemental_docs[ele] = resp[job.uuid][1].output
        elemental_energies_per_atom[ele] = elemental_docs[ele].output.energy_per_atom

    solid_energies = {}
    solid_docs = {}
    for mpid, meta in ref_data["compound"].items():
        job = ForceFieldRelaxMaker(**ff_kwargs).make(meta["structure"])
        resp = run_locally(job, store=job_store())
        solid_docs[mpid] = resp[job.uuid][1].output
        solid_energies[mpid] = solid_docs[mpid].output.energy_per_atom

    formation_energies = {
        mpid: (
            solid_energies[mpid]
            - sum(
                coeff * elemental_energies_per_atom[ele]
                for ele, coeff in meta["structure"].composition.as_dict().items()
            )
            / meta["structure"].composition.num_atoms
        )
        for mpid, meta in ref_data["compound"].items()
    }
    return {
        "elemental_energies_per_atom": elemental_energies_per_atom,
        "compound_energies_per_atom": solid_energies,
        "formation_energies_per_atom": formation_energies,
        "formation_energies_per_atom_errors": {
            mpid: eform - ref_data["compound"][mpid]["formation_energy_per_atom"]
            for mpid, eform in formation_energies.items()
        },
    }


def benchmark(
    relax_kwargs={"fmax": 0.02},
    result_file_name: Path | None = Path("transuranic_benchmark.json.gz"),
    use_cached: bool = True,
) -> pd.DataFrame:

    refs = fetch_test_data()
    ordered_mpids = sorted(refs["compound"].keys(), key=lambda x: MPID(x))
    results = {
        "material_id": ordered_mpids,
        "experiment": [
            refs["compound"][mpid]["formation_energy_per_atom"]
            for mpid in ordered_mpids
        ],
    }

    for ff_name, ff_kwargs in [
        ("MACE-MP-0", {"force_field_name": "MACE-MP-0"}),
        ("MACE-MPA-0", {"force_field_name": "MACE-MPA-0"}),
        (
            "MACE-MatPES",
            {
                "force_field_name": "MACE-MP-0",
                "calculator_kwargs": {"model": "models/MatPES.model"},
            },
        ),
        (
            "MACE-MP-ALOE",
            {
                "force_field_name": "MACE-MP-0",
                "calculator_kwargs": {"model": "models/MPALOE.model"},
            },
        ),
        (
            "MACE-MP-ALOE-MatPES",
            {
                "force_field_name": "MACE-MP-0",
                "calculator_kwargs": {"model": "models/MPALOE_MatPES_combined.model"},
            },
        ),
    ]:

        res = {}
        if use_cached:
            cache_file = RESULTS_CACHE / f"{ff_name}.json.gz"
            if cache_file.exists():
                print(ff_name)
                res = loadfn(cache_file)

        if not res:
            res = run_benchmark(
                **ff_kwargs,
                relax_kwargs=relax_kwargs,
            )

        results[f"{ff_name}_errors"] = [
            res["formation_energies_per_atom_errors"][mpid] for mpid in ordered_mpids
        ]

        if use_cached:
            dumpfn(res, cache_file)

    df = pd.DataFrame(results)
    if result_file_name:
        df.to_json(result_file_name)
    return df


if __name__ == "__main__":
    results = benchmark()
