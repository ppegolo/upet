import re

import numpy as np
import pytest
from _utils import non_conservative_error_message, supports_non_conservative
from ase.build import bulk
from metatomic_ase import MetatomicCalculator
from scipy.spatial.transform import Rotation

from upet import get_upet, save_upet
from upet._models import get_versions_for_model
from upet._version import UPET_AVAILABLE_MODELS
from upet.ase import UPETCalculator


ROTATIONAL_AVERAGE = {"max_angular_momentum_grid": 3, "batch_size": 8}


def _rattled(symbol, a):
    atoms = bulk(symbol, cubic=True, a=a, crystalstructure="diamond")
    atoms.rattle(0.05)
    return atoms


@pytest.mark.parametrize("model_name", UPET_AVAILABLE_MODELS)
def test_calc_rot_averaging(model_name):
    if "-xl" in model_name or "-l" in model_name:
        pytest.skip("Skipping XL models and L models due to large size.")
    atoms = _rattled("C", 3.57)
    atoms.calc = UPETCalculator(model=model_name)

    target_energy = atoms.get_potential_energy()
    target_forces = atoms.get_forces()
    target_stress = atoms.get_stress()

    atoms.calc = UPETCalculator(model=model_name, rotational_average=ROTATIONAL_AVERAGE)
    averaged_energy = atoms.get_potential_energy()
    averaged_forces = atoms.get_forces()
    averaged_stress = atoms.get_stress()
    np.testing.assert_allclose(averaged_energy, target_energy, atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(averaged_forces, target_forces, atol=1e-1, rtol=1e-1)
    np.testing.assert_allclose(averaged_stress, target_stress, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("model_name", UPET_AVAILABLE_MODELS)
def test_calc_rot_averaging_non_conservative(model_name):
    non_conservative = "forces"
    if "-xl" in model_name or "-l" in model_name:
        pytest.skip("Skipping XL models and L models due to large size.")
    version = max(get_versions_for_model(*model_name.rsplit("-", 1)))
    if not supports_non_conservative(model_name, version):
        message = non_conservative_error_message(model_name, version, non_conservative)
        with pytest.raises(NotImplementedError, match=re.escape(message)):
            _ = UPETCalculator(model=model_name, non_conservative=non_conservative)
    else:
        atoms = _rattled("Si", 5.43)
        atoms.calc = UPETCalculator(model=model_name, non_conservative=non_conservative)

        target_energy = atoms.get_potential_energy()
        target_forces = atoms.get_forces()
        target_stress = atoms.get_stress()

        atoms.calc = UPETCalculator(
            model=model_name,
            non_conservative=non_conservative,
            rotational_average=ROTATIONAL_AVERAGE,
        )
        averaged_energy = atoms.get_potential_energy()
        averaged_forces = atoms.get_forces()
        averaged_stress = atoms.get_stress()
        assert "energy_rot_std" in atoms.calc.results
        np.testing.assert_allclose(averaged_energy, target_energy, atol=5e-2)
        np.testing.assert_allclose(averaged_forces, target_forces, atol=1e-1)
        np.testing.assert_allclose(averaged_stress, target_stress, atol=5e-2)


def test_calc_rot_averaging_per_atom_energies():
    atoms = _rattled("Si", 5.43)
    calc = UPETCalculator(
        model="pet-mad-xs", version="1.6.0", rotational_average=ROTATIONAL_AVERAGE
    )
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    energy_rot_std = calc.results["energy_rot_std"]

    calc.reset()
    energies = atoms.get_potential_energies()
    np.testing.assert_allclose(energies.sum(), energy, atol=1e-5)
    np.testing.assert_allclose(
        calc.results["energy_rot_std"], energy_rot_std, rtol=1e-2
    )
    assert calc.results["energies_rot_std"].shape == (len(atoms),)


def test_batched_calc_rot_averaging():
    atoms = _rattled("Si", 5.43)
    calc = UPETCalculator(model="pet-mad-s", rotational_average=ROTATIONAL_AVERAGE)
    batched_calc = UPETCalculator(
        model="pet-mad-s",
        rotational_average={**ROTATIONAL_AVERAGE, "batch_size": 5},
    )
    atoms.calc = calc
    target_energy = atoms.get_potential_energy()
    target_forces = atoms.get_forces()
    target_stress = atoms.get_stress()

    atoms.calc = batched_calc
    batched_energy = atoms.get_potential_energy()
    batched_forces = atoms.get_forces()
    batched_stress = atoms.get_stress()

    np.testing.assert_allclose(batched_energy, target_energy, atol=1e-6)
    np.testing.assert_allclose(batched_forces, target_forces, atol=1e-6)
    np.testing.assert_allclose(batched_stress, target_stress, atol=1e-6)


@pytest.mark.parametrize(
    "model, version, symbol, a",
    [
        ("pet-mad-xs", "1.6.0", "Si", 5.43),
        # no non-conservative outputs
        ("pet-mols-s", "1.1.0", "C", 3.57),
    ],
)
def test_energy_rot_std(model, version, symbol, a):
    """The rotational standard deviation of the energy of a cubic crystal must match
    the one over random rotations: the rotations of a too coarse grid are symmetries
    of the crystal, and give a standard deviation of zero."""
    atoms = bulk(symbol, cubic=True, a=a, crystalstructure="diamond")
    calc = UPETCalculator(model=model, version=version)
    energies = []
    for rotation in Rotation.random(100, random_state=0).as_matrix():
        rotated = atoms.copy()
        rotated.set_cell(atoms.cell.array @ rotation.T, scale_atoms=True)
        rotated.calc = calc
        energies.append(rotated.get_potential_energy())

    atoms.calc = UPETCalculator(model=model, version=version, rotational_average=True)
    atoms.get_potential_energy()
    np.testing.assert_allclose(
        atoms.calc.results["energy_rot_std"], np.std(energies), rtol=0.25
    )


@pytest.mark.parametrize("non_conservative", [False, True])
def test_rot_averaging_variant(non_conservative):
    """The ``nsp`` target of PET-MAD-2 only has another energy reference: everything
    else must be the same as for the default one, averaged or not."""
    atoms = _rattled("Si", 5.43)
    outputs = []
    for variants in (None, {"energy": "nsp"}):
        calc = UPETCalculator(
            model="pet-mad-xs",
            version="2.0.0",
            variants=variants,
            non_conservative=non_conservative,
            rotational_average=ROTATIONAL_AVERAGE,
        )
        atoms.calc = calc
        energy = atoms.get_potential_energy()
        outputs.append(
            {
                "energy": energy,
                "forces": atoms.get_forces(),
                "stress": atoms.get_stress(),
                "energy_uncertainty": calc.get_energy_uncertainty(),
                "energy_ensemble": calc.get_energy_ensemble() - energy,
                "forces_uncertainty": calc.get_forces_uncertainty(),
                "stress_uncertainty": calc.get_stress_uncertainty(),
                "energy_rot_std": calc.results["energy_rot_std"],
            }
        )

    default, nsp = outputs
    assert abs(default.pop("energy") - nsp.pop("energy")) > 1.0
    for name in default:
        np.testing.assert_allclose(nsp[name], default[name], atol=1e-4, err_msg=name)


def test_deprecated_rot_averaging_options():
    atoms = _rattled("Si", 5.43)
    atoms.calc = UPETCalculator(
        model="pet-mad-s",
        version="1.6.0",
        # the same grid as `rotational_average_order=3`
        rotational_average={"max_angular_momentum_grid": 6, "batch_size": 8},
    )
    target_energy = atoms.get_potential_energy()

    with pytest.warns(DeprecationWarning, match="rotational_average_order"):
        calc = UPETCalculator(
            model="pet-mad-s",
            version="1.6.0",
            rotational_average_order=3,
            rotational_average_batch_size=8,
        )
    atoms.calc = calc
    np.testing.assert_allclose(atoms.get_potential_energy(), target_energy, atol=1e-6)

    with pytest.warns(DeprecationWarning, match="rotational_average_order"):
        message = (
            "`rotational_average` can not be combined with the deprecated "
            "`rotational_average_order` and `rotational_average_batch_size`"
        )
        with pytest.raises(ValueError, match=message):
            UPETCalculator(
                model="pet-mad-s",
                version="1.6.0",
                rotational_average_order=3,
                rotational_average=ROTATIONAL_AVERAGE,
            )


@pytest.mark.filterwarnings("ignore:SymmetrizedModel is running in float32")
def test_saved_rot_averaged_model(tmp_path):
    atoms = _rattled("Si", 5.43)
    atoms.calc = UPETCalculator(
        model="pet-mad-s", version="1.6.0", rotational_average=ROTATIONAL_AVERAGE
    )
    target_energy = atoms.get_potential_energy()
    target_forces = atoms.get_forces()

    model = get_upet(
        model="pet-mad",
        size="s",
        version="1.6.0",
        rotational_average=ROTATIONAL_AVERAGE,
    )
    outputs = model.capabilities().outputs
    assert "o3::variance::energy" in outputs
    assert "energy/unsymmetrized" in outputs

    # a saved averaged model can be used by any engine, here directly by metatomic
    path = tmp_path / "averaged.pt"
    save_upet(
        model="pet-mad",
        size="s",
        version="1.6.0",
        output=path,
        rotational_average=ROTATIONAL_AVERAGE,
    )
    atoms.calc = MetatomicCalculator(str(path), uncertainty_threshold=None)
    np.testing.assert_allclose(atoms.get_potential_energy(), target_energy, atol=1e-6)
    np.testing.assert_allclose(atoms.get_forces(), target_forces, atol=1e-6)
