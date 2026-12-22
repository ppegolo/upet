.. _usage_ase:

ASE
===

UPET ships an ASE-compatible calculator,
:py:class:`~upet.ase.UPETCalculator`, that wraps any UPET model and
exposes the standard ASE ``get_potential_energy`` / ``get_forces`` /
``get_stress`` API. This page covers the full surface of ASE-driven
workflows: basic evaluation, loading from a local checkpoint,
non-conservative forces and stresses, uncertainty quantification,
rotational averaging, empirical dispersion corrections, electronic DOS
prediction and dataset visualization.

.. seealso::

   For runnable end-to-end ASE workflows — single-point evaluation,
   geometry optimization and MD in the NVE / NVT / NPT ensembles — see
   the :doc:`example gallery
   </generated_examples/1-ase/index>`.


Basic usage
-----------

To perform a single-structure evaluation, build an ASE ``Atoms`` object
and attach a :py:class:`~upet.ase.UPETCalculator`. The model name
is formed by combining the model family and the size, e.g. ``pet-mad-s``,
``pet-omat-l``. See :ref:`models` for the full list.

.. code-block:: python

   from upet.ase import UPETCalculator
   from ase.build import bulk

   atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
   calculator = UPETCalculator(model="pet-mad-s", version="2.0.0", device="cpu")
   atoms.calc = calculator

   energy = atoms.get_potential_energy()
   forces = atoms.get_forces()

These ASE methods are ideal for single-structure evaluations, but
inefficient when you need to run a pre-defined dataset through the model.
For efficient batched evaluation, see :ref:`usage_metatrain` and the
`README_BATCHED.md
<https://github.com/lab-cosmo/upet/blob/main/docs/README_BATCHED.md>`_
reference.

If the ``version`` argument is not specified, the latest available
version of the model is downloaded and used by default:

.. code-block:: python

   from upet.ase import UPETCalculator

   # uses the latest version of the PET-MAD-S model by default
   calculator = UPETCalculator(model="pet-mad-s", device="cpu")

You can list the available versions for any model with
:py:func:`upet.list_upet`:

.. code-block:: python

   from upet import list_upet

   list_upet(model="pet-mad", size="s")  # PET-MAD of size S
   list_upet(model="pet-mad")             # all PET-MAD sizes
   list_upet()                            # all available UPET models


Loading from a local checkpoint
-------------------------------

You can download a checkpoint from the `HuggingFace repository
<https://huggingface.co/lab-cosmo/upet>`_ directly:

.. code-block:: bash

   wget https://huggingface.co/lab-cosmo/upet/resolve/main/models/pet-mad-s-v2.0.0.ckpt

and then load the calculator from that local file (useful for fine-tuned
checkpoints or reproducibility):

.. code-block:: python

   from upet.ase import UPETCalculator

   calculator = UPETCalculator(checkpoint_path="pet-mad-s-v2.0.0.ckpt", device="cpu")


.. _ase-non-conservative:

Non-conservative (direct) forces and stresses
---------------------------------------------

By default, UPET models compute conservative forces and stresses as
derivatives of the energy via automatic differentiation. UPET models also
support the direct prediction of forces and stresses as separate targets,
which typically gives a 2–3x speedup. However, as discussed in `this
preprint <https://arxiv.org/abs/2412.11569>`_, non-conservative forces and
stresses require additional care to avoid undesired effects during
molecular dynamics.

To use non-conservative forces and stresses, set ``non_conservative=True``
when constructing the calculator:

.. code-block:: python

   from upet.ase import UPETCalculator
   from ase.build import bulk

   atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
   calculator = UPETCalculator(
       model="pet-mad-s", version="2.0.0", device="cpu", non_conservative=True
   )
   atoms.calc = calculator

   energy = atoms.get_potential_energy()   # computed as usual
   forces = atoms.get_forces()             # predicted as a separate target
   stresses = atoms.get_stress()           # predicted as a separate target

More details on making direct-force MD simulations reliable are in the
`Atomistic Cookbook
<https://atomistic-cookbook.org/examples/pet-mad-nc/pet-mad-nc.html>`_.


.. _ase-uncertainty:

Uncertainty quantification
--------------------------

UPET models can also estimate the uncertainty of the predictions through
the last-layer prediction rigidity
(`LLPR <https://doi.org/10.1088/2632-2153/ad805f>`_) method, and propagate
it to derived observables through `shallow-ensemble
<https://doi.org/10.1088/2632-2153/ad594a>`_ method.
This is important when probing the model on data that may be substantially
different from its training distribution, or when propagating uncertainty
to derived observables (phase transition temperatures, diffusion
coefficients, and so on).

.. note::

   Uncertainty quantification is only available for a subset of
   models. See :ref:`models` for the full list of models with
   uncertainty quantification enabled.

Energy uncertainty and ensemble can be obtained using the corresponding
``get_energy_uncertainty`` and ``get_energy_ensemble`` methods of the
:py:class:`~upet.ase.UPETCalculator`:

.. code-block:: python

   from upet.ase import UPETCalculator
   from ase.build import bulk

   atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
   calculator = UPETCalculator(model="pet-mad-s", version="2.0.0", device="cpu")
   atoms.calc = calculator

   energy = atoms.get_potential_energy()
   energy_uncertainty = calculator.get_energy_uncertainty(atoms, per_atom=False)
   energy_ensemble = calculator.get_energy_ensemble(atoms, per_atom=False)

Both methods accept a ``per_atom`` flag, which controls whether the
quantity is reported per atom or for the whole system.

Forces and stresses carry the same estimates, obtained by differentiating
the energy ensemble (and additionally calculating the standard deviation
over the ensemble for getting the uncertainty):

.. code-block:: python

   forces_uncertainty = calculator.get_forces_uncertainty(atoms)
   forces_ensemble = calculator.get_forces_ensemble(atoms)
   stress_uncertainty = calculator.get_stress_uncertainty(atoms)
   stress_ensemble = calculator.get_stress_ensemble(atoms)

Models trained with non-conservative forces / stress heads also
expose their own forces / stress ensemble, which are much cheaper to evaluate,
yet can be less accurate. Non-conservative regime can be enabled by passing the
``non_conservative=True`` to the corresponding methods:
``get_forces_uncertainty(atoms, non_conservative=True)``. In this case the
uncertainty is always computed as a standard deviation over the corresponding
non-conservative ensemble. Non-conservative uncertainties and ensembles are available
for both conservative and non-conservative calculator regimes, i.e. one can combine
the conservative forces / stress evaluations with the non-conservative forces / stress
uncertainty quantification, but not vice versa.


.. _ase-rotational-averaging:

Rotational averaging
--------------------

By design, UPET models are not exactly equivariant with respect to
rotations and inversions. The equivariance error is typically much smaller
than the overall model error, but in some cases (geometry optimization or
phonon calculations of highly symmetric structures) it can be beneficial
to enforce additional rotational averaging.

Pass ``rotational_average`` to the calculator:

.. code-block:: python

   from upet.ase import UPETCalculator
   from ase.build import bulk

   atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
   calculator = UPETCalculator(
       model="pet-mad-s",
       version="2.0.0",
       device="cpu",
       rotational_average=True,
   )
   atoms.calc = calculator
   energy = atoms.get_potential_energy()
   forces = atoms.get_forces()
   stresses = atoms.get_stress()

The model is wrapped with :py:class:`metatomic.torch.o3.SymmetrizedModel`,
which averages its predictions over a quadrature of the O(3) group: rotated
and inverted copies of the structure are evaluated, and the predictions are
rotated back before averaging. ``rotational_average`` is either ``True``, for
the default settings of
:py:meth:`SymmetrizedModel.wrap <metatomic.torch.o3.SymmetrizedModel.wrap>`,
or a dictionary of its keyword arguments, for example
``{"max_angular_momentum_grid": 6, "batch_size": 8}``. The main ones are:

- ``max_angular_momentum_grid``: the degree of the quadrature, i.e. the
  highest angular momentum averaged out exactly. Higher degrees are more
  accurate but costlier. Avoid degrees below 5 (the default for energy models):
  with a degree of 3, all the rotations are symmetries of a cubic cell, so the
  average has no effect and ``energy_rot_std`` is zero for cubic crystals.
- ``batch_size``: the number of transformed structures evaluated at once
  (32 by default). Reduce it to lower the memory usage for large systems.
- ``include_inversion``: average over the proper rotations only (SO(3))
  when ``False``.
- ``random_transformation``: evaluate the average in a new random frame at
  every call, e.g. for random frame averaging in molecular dynamics.

The averages are accumulated in the dtype of the model, i.e. float32 for the
UPET models. Pass ``dtype=torch.float64`` to the calculator for more accurate
averages, at a higher cost.

The forces and stress are computed from the averaged energy, and every other
output of the model is averaged as well: the energy uncertainty and ensemble
(and the uncertainty warning, see :ref:`ase-uncertainty`) are rotational
averages too. The only exception are the forces and stress uncertainties and
ensembles, which the calculator computes without averaging. Differentiating
every member of the energy ensemble for every rotation would be much slower, and
the members of the non-conservative ensembles are not equivariant, so averaging
them would remove most of their spread.

After the evaluation, the standard deviation of the predictions over the
rotations is available in the calculator's ``results`` dictionary:

.. code-block:: python

   energy_rot_std = calculator.results["energy_rot_std"]

``energies_rot_std`` holds the per-atom values when the per-atom energies
are computed. With ``non_conservative`` forces or stress, ``forces_rot_std``
(per atom, averaged over the Cartesian components) and ``stress_rot_std``
(averaged over the components) are also available. The conservative forces
and stress are derivatives of the energy, and have no such value. The net force
on the structure is removed before computing ``forces_rot_std``, as for the
forces themselves. This is not the case of the ``o3::variance`` outputs of the
models from ``get_upet`` and ``save_upet``.

The same option is available in :py:func:`upet.get_upet` and
:py:func:`upet.save_upet`, so that a rotationally averaged model can be saved
and used by any simulation engine (LAMMPS, i-PI, ...):

.. code-block:: python

   from upet import save_upet

   save_upet(
       model="pet-mad",
       size="s",
       version="2.0.0",
       output="pet-mad-s-averaged.pt",
       rotational_average=True,
   )

.. note::

   The ``rotational_average_order`` and ``rotational_average_batch_size``
   options of previous versions are deprecated. They correspond to
   ``rotational_average={"max_angular_momentum_grid": 2 * order,
   "batch_size": batch_size}``. This is a finer grid than in previous versions,
   which underestimated ``energy_rot_std`` for cubic crystals.


.. _ase-num-neighbors:

Setting the number of neighbors of the adaptive cutoff
------------------------------------------

UPET models with an adaptive cutoff choose a cutoff radius for each atom
so that it sees a target number of neighbors. Models trained with a
*variable* number of neighbors (the ``variable_num_neighbors_adaptive``
hyper-parameter of ``metatrain``) were trained over a whole range of
targets, and the target can be chosen at evaluation time with
``num_neighbors``:

.. code-block:: python

   from upet.ase import UPETCalculator

   calculator = UPETCalculator(
       model="pet-mad-s", version="2.0.0", device="cpu", num_neighbors=16
   )

This is the case of the PET-MAD v2.0.0 models, with the following ranges:
8 to 32 neighbors for XS (16 by default), 16 to 64 for S (24 by default) and
24 to 72 for M (32 by default).

Fewer neighbors make the model faster, more neighbors let each atom see
further. The value must be within the range the model was trained with,
otherwise a ``ValueError`` reports that range. Models trained with a fixed
number of neighbors only accept their own default, and leaving
``num_neighbors`` unset always uses the default of the model.

The value is fixed when the model is loaded, and it is stored in the
exported model: :py:func:`upet.get_upet` and :py:func:`upet.save_upet`
accept the same ``num_neighbors`` argument, to use it in the other engines
(LAMMPS, i-PI, ...).

.. note::

   The uncertainties of the models that support them (see
   :ref:`ase-uncertainty`) are calibrated at the default number of
   neighbors, and may be less reliable for other values.


Empirical dispersion corrections (D3)
-------------------------------------

You can combine the UPET calculator with the torch-based D3 dispersion
correction of `pfnet-research <https://github.com/pfnet-research/torch-dftd>`_,
``torch-dftd``. Install it inside your UPET environment:

.. code-block:: bash

   pip install torch-dftd

Then combine both calculators with ``ase.calculators.mixing.SumCalculator``:

.. code-block:: python

   import torch
   from ase.calculators.mixing import SumCalculator
   from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
   from upet.ase import UPETCalculator

   device = "cuda" if torch.cuda.is_available() else "cpu"

   calc_upet = UPETCalculator(model="pet-mad-s", version="2.0.0", device=device)
   dft_d3 = TorchDFTD3Calculator(device=device, xc="r2scan", damping="bj")

   combined_calc = SumCalculator([calc_upet, dft_d3])
   atoms.calc = combined_calc


.. _ase-pet-mad-dos:

DOS, Fermi levels and bandgaps (PET-MAD-DOS)
--------------------------------------------

The UPET package also exposes the **PET-MAD-DOS** model for predicting
electronic density of states of materials, their Fermi levels and
bandgaps, via :py:class:`~upet.ase.dos.PETMADDOSCalculator`:

.. code-block:: python

   from ase.build import bulk
   from upet.ase.dos import PETMADDOSCalculator

   atoms = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
   pet_mad_dos_calculator = PETMADDOSCalculator(version="latest", device="cpu")

   results = pet_mad_dos_calculator.calculate(atoms)
   print (f"The keys in results is: {results.keys()}")

Per-atom DOS and batched evaluation on a list of structures are also
supported:

.. code-block:: python

   # per-atom DOS
   results = pet_mad_dos_calculator.calculate(
      atoms,
      properties=["dos_raw_per_atom"]
   )

   # multiple structures
   atoms_1 = bulk("Si", cubic=True, a=5.43, crystalstructure="diamond")
   atoms_2 = bulk("C", cubic=True, a=3.55, crystalstructure="diamond")
   results = pet_mad_dos_calculator.calculate([atoms_1, atoms_2])

Additionally, a denoising algorithm is available to mitigate unphysical oscillations
in the raw predicted DOS. The denoised DOS is non-negative and smoother compared to the
raw DOS. As the denoising algorithm is applied on the DOS of the system, the per atom
DOS is not supported when denoising is turned on.:

.. code-block:: python

   denoised_dos = results['dos_denoised']


Bandgap and Fermi level predictions are available via a dedicated CNN model
to predict these quantities directly from the predicted DOS.

.. code-block:: python

   bandgap = results['bandgap']
   fermi_level = results['efermi']


Dataset visualization with the PET-MAD featurizer
-------------------------------------------------

You can use the last-layer features of the PET-MAD model, together with a
pre-trained sketch-map dimensionality reduction, to obtain 2D and 3D
representations of a dataset (e.g. to identify structural or chemical
motifs). It can be used as a stand-alone feature builder or combined with
the `chemiscope viewer <https://chemiscope.org>`_ for interactive
visualization.

.. code-block:: python

   import ase.io
   import chemiscope
   from upet.ase.explore import PETMADFeaturizer

   featurizer = PETMADFeaturizer(version="latest")

   # Load structures
   frames = ase.io.read("dataset.xyz", ":")

   # Compute features only
   features = featurizer(frames, None)

   # Or create an interactive Jupyter visualization
   chemiscope.explore(frames, featurize=featurizer)
