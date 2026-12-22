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
BATCH_SIZES = [1, 2, 4, 8]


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

    # the rotational spread is only available for the energy: the conservative
    # forces and stress are its derivatives
    assert atoms.calc.results["energy_rot_std"] >= 0.0
    assert "forces_rot_std" not in atoms.calc.results
    assert "stress_rot_std" not in atoms.calc.results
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

        results = atoms.calc.results
        assert results["energy_rot_std"] >= 0.0
        # one value per atom, averaged over the Cartesian components
        assert results["forces_rot_std"].shape == (len(atoms),)
        assert np.all(results["forces_rot_std"] >= 0.0)
        # the stress is conservative here
        assert "stress_rot_std" not in results
        np.testing.assert_allclose(averaged_energy, target_energy, atol=5e-2)
        np.testing.assert_allclose(averaged_forces, target_forces, atol=1e-1)
        np.testing.assert_allclose(averaged_stress, target_stress, atol=5e-2)


def test_calc_rot_averaging_per_atom_energies():
    atoms = _rattled("Si", 5.43)
    atoms.calc = UPETCalculator(
        model="pet-mad-s", version="1.6.0", rotational_average=ROTATIONAL_AVERAGE
    )
    energy = atoms.get_potential_energy()
    energies = atoms.get_potential_energies()

    np.testing.assert_allclose(energies.sum(), energy, atol=1e-5)
    assert atoms.calc.results["energies_rot_std"].shape == (len(atoms),)
    assert np.all(atoms.calc.results["energies_rot_std"] >= 0.0)


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
def test_batched_calc_rot_averaging(batch_size):
    atoms = _rattled("Si", 5.43)
    calc = UPETCalculator(model="pet-mad-s", rotational_average=ROTATIONAL_AVERAGE)
    batched_calc = UPETCalculator(
        model="pet-mad-s",
        rotational_average={**ROTATIONAL_AVERAGE, "batch_size": batch_size},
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


def test_energy_rot_std():
    """The rotational standard deviation of the energy of a cubic crystal must match
    the one over random rotations: the rotations of a too coarse grid are symmetries
    of the crystal, and give a standard deviation of zero."""
    atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
    calc = UPETCalculator(model="pet-mad-xs", version="1.6.0")
    energies = []
    for rotation in Rotation.random(100, random_state=0).as_matrix():
        rotated = atoms.copy()
        rotated.set_cell(atoms.cell.array @ rotation.T, scale_atoms=True)
        rotated.calc = calc
        energies.append(rotated.get_potential_energy())

    atoms.calc = UPETCalculator(
        model="pet-mad-xs", version="1.6.0", rotational_average=True
    )
    atoms.get_potential_energy()
    np.testing.assert_allclose(
        atoms.calc.results["energy_rot_std"], np.std(energies), rtol=0.25
    )


@pytest.mark.parametrize("variants", [None, {"energy": "nsp"}])
def test_non_conservative_rot_std(variants):
    """The rotational standard deviations of the non-conservative forces and stress
    must match the ones over random rotations. The stress one is not given directly by
    the model, but separately for each irreducible part of the stress."""
    atoms = _rattled("Si", 5.43)
    options = {
        "model": "pet-mad-xs",
        "version": "2.0.0",
        "variants": variants,
        "non_conservative": True,
    }
    calc = UPETCalculator(**options)
    forces, stresses = [], []
    for rotation in Rotation.random(100, random_state=0).as_matrix():
        rotated = atoms.copy()
        rotated.set_cell(atoms.cell.array @ rotation.T, scale_atoms=True)
        rotated.calc = calc
        forces.append(rotated.get_forces() @ rotation)
        stresses.append(rotation.T @ rotated.get_stress(voigt=False) @ rotation)

    atoms.calc = UPETCalculator(**options, rotational_average=True)
    atoms.get_potential_energy()
    results = atoms.calc.results
    forces_std = np.sqrt(np.var(forces, axis=0).mean(axis=-1))
    stress_std = np.sqrt(np.var(stresses, axis=0).mean())
    assert results["forces_rot_std"].shape == (len(atoms),)
    np.testing.assert_allclose(
        results["forces_rot_std"].mean(), forces_std.mean(), rtol=0.25
    )
    np.testing.assert_allclose(results["stress_rot_std"], stress_std, rtol=0.25)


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
                **{k: v for k, v in calc.results.items() if k.endswith("_rot_std")},
            }
        )

    default, nsp = outputs
    assert default.keys() == nsp.keys()
    assert ("stress_rot_std" in nsp) == non_conservative
    assert abs(default.pop("energy") - nsp.pop("energy")) > 1.0
    for name in default:
        np.testing.assert_allclose(nsp[name], default[name], atol=1e-4, err_msg=name)


def test_deprecated_rot_averaging_options():
    atoms = _rattled("Si", 5.43)
    atoms.calc = UPETCalculator(
        model="pet-mad-s",
        version="1.6.0",
        # twice the order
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
        with pytest.raises(ValueError, match="can not be combined"):
            UPETCalculator(
                model="pet-mad-s",
                version="1.6.0",
                rotational_average_order=3,
                rotational_average=ROTATIONAL_AVERAGE,
            )


def test_rot_averaging_invalid_option():
    with pytest.raises(TypeError, match="`rotational_average` must be"):
        get_upet(model="pet-mad", size="s", version="1.6.0", rotational_average=3)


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
