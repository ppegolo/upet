"""Running the uncertainty outputs of a model.

The functions here take the calculator wrapping the model, and an already
resolved :py:class:`ase.Atoms`. Whether the model provides these outputs at all
is decided by the caller, which is the only one able to say so.
"""

import contextlib
import warnings
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from ase import Atoms
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import ModelOutput, System
from metatomic_ase import MetatomicCalculator


UQ_ERROR_MSG = (
    "{key} is not available for the selected model. "
    "The documentation lists the models providing uncertainty estimates."
)

UQ_GRAD_ERROR_MSG = (
    "{key} is required for calculating the gradient ensemble uncertainty "
    "(forces, stress), but is not available for the selected model. "
    "The documentation lists the models providing uncertainty estimates."
)

UQ_NC_ERROR_MSG = (
    "Non-conservative {key} uncertainty/ensemble is not available for the selected "
    "model. Consider switching-off `non-conservative` mode. "
    "The documentation lists the models providing uncertainty estimates "
    "for non-conservative outputs."
)

UQ_NC_UNCALIBRATED_ERROR_MSG = (
    "Non-conservative uncertainties/ensembles of PET-MAD v1.6.0 are not supported, "
    "since they are not calibrated. Use the conservative ones, or PET-MAD v2.0.0."
)


@contextlib.contextmanager
def ignore_float32_averaging_warning() -> Iterator[None]:
    """Silence the warning of rotationally averaged float32 models.

    UPET models run in float32, and ``SymmetrizedModel`` warns about the accuracy
    of float32 averages on every evaluation. The documentation suggests
    ``dtype=torch.float64`` for more accurate averages instead.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="SymmetrizedModel is running in float32",
            category=UserWarning,
        )
        yield


class _NetForceRemover(torch.nn.Module):
    """Remove the net force on each system from the non-conservative forces.

    :py:class:`metatomic_ase.MetatomicCalculator` does the same, but only after the
    model is evaluated. Doing it before averaging over rotations keeps the net force
    out of the rotational variance of the forces. This needs all the atoms at once,
    so it can not be part of the models used by other engines.

    :param module: The module of an exported model.
    """

    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels] = None,
    ) -> Dict[str, TensorMap]:
        if selected_atoms is not None:
            raise ValueError("can not remove the net force on a selection of atoms")

        results: Dict[str, TensorMap] = self.module(systems, outputs, selected_atoms)
        for name in list(results.keys()):
            # also matches the variants, but not the uncertainties and ensembles
            quantity = name.split("/")[0]
            if quantity not in ("non_conservative_force", "non_conservative_forces"):
                continue
            if name.endswith("_uncertainty") or name.endswith("_ensemble"):
                continue
            block = results[name].block()
            values = block.values
            index = block.samples.column("system").to(torch.long)
            shape = [len(systems)] + list(values.shape[1:])
            net = torch.zeros(shape, dtype=values.dtype, device=values.device)
            net.index_add_(0, index, values)
            count = torch.bincount(index, minlength=len(systems)).clamp(min=1)
            values = values - (net / count.reshape(-1, 1, 1))[index]
            results[name] = TensorMap(
                keys=results[name].keys,
                blocks=[
                    TensorBlock(
                        values=values,
                        samples=block.samples,
                        components=block.components,
                        properties=block.properties,
                    )
                ],
            )
        return results


def stress_ensemble_to_voigt(stress_ensemble: np.ndarray) -> np.ndarray:
    """Convert a [3, 3, n_ensemble] stress ensemble to Voigt [6, n_ensemble].

    ASE's public ``full_3x3_to_voigt_6_stress`` averages each off-diagonal
    component with itself instead of with its transpose, so the symmetrized
    conversion is written out here.
    """
    s = stress_ensemble
    return np.stack(
        [
            s[0, 0],
            s[1, 1],
            s[2, 2],
            (s[1, 2] + s[2, 1]) / 2,
            (s[0, 2] + s[2, 0]) / 2,
            (s[0, 1] + s[1, 0]) / 2,
        ]
    )


def run_direct_uq(
    calculator: MetatomicCalculator,
    atoms: Atoms,
    key: str,
    per_atom: bool = False,
) -> np.ndarray:
    if "force" in key:
        unit = "eV/A"
        per_atom = True
    elif "stress" in key:
        unit = "eV/A^3"
        per_atom = False
    else:
        unit = "eV"
    with ignore_float32_averaging_warning():
        outputs = calculator.run_model(
            atoms,
            outputs={
                key: ModelOutput(
                    unit=unit, sample_kind="atom" if per_atom else "system"
                )
            },
        )

    return outputs[key].block().values.detach().cpu().numpy().squeeze()


def run_gradient_ensemble_uq(
    calculator: MetatomicCalculator,
    atoms: Atoms,
    key: str,
    gradients: Tuple[str, ...] = ("positions", "strain"),
):
    with ignore_float32_averaging_warning():
        output = calculator.run_model(
            atoms,
            outputs={
                key: ModelOutput(
                    unit="eV", sample_kind="system", explicit_gradients=list(gradients)
                )
            },
        )[key].block()

    results = {}
    for gradient in gradients:
        gradient_ensemble = (
            output.gradient(gradient).values.detach().cpu().double().numpy()
        )
        if gradient == "positions":
            gradient_ensemble *= -1.0
            gradient_ensemble -= np.mean(gradient_ensemble, axis=0, keepdims=True)
        elif gradient == "strain":
            gradient_ensemble = gradient_ensemble[0] / atoms.cell.volume
        results[gradient] = gradient_ensemble

    return results
