"""Core calculations for the AIMNet2 Calculator plugin.

Qt-free and RDKit-light so it can be unit tested headlessly: everything
takes plain lists / numpy arrays and returns plain dictionaries.

The backend-specific part of this module is small and sits at the top
(``MODELS``, ``load_model``, ``make_calculator``, ``check_model``).  The
rest -- molecule extraction, single point, optimisation and frequencies
-- only talks to an ASE calculator, so the OrbMol Calculator plugin keeps
it line for line.  Fix a bug below the backend section in one plugin and
the same fix applies to the other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Backend: AIMNet2 (https://github.com/isayevlab/aimnetcentral, MIT)
# ---------------------------------------------------------------------------

BACKEND_NAME = "AIMNet2"
INSTALL_HINT = 'pip install "aimnet[ase]"'

# H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I
_STANDARD_ELEMENTS = frozenset({1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53})
# The Pd model trades As for Pd.
_PD_ELEMENTS = (_STANDARD_ELEMENTS - {33}) | {46}
# The reaction model was trained on H, C, N and O only.
_RXN_ELEMENTS = frozenset({1, 6, 7, 8})


@dataclass(frozen=True)
class ModelSpec:
    """One selectable model."""

    key: str            # identifier passed to the backend loader
    label: str          # what the user sees
    elements: frozenset  # supported atomic numbers
    charged: bool       # accepts a non-zero total charge
    open_shell: bool    # accepts multiplicity > 1
    note: str


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        "aimnet2", "AIMNet2 (wB97M-D3)", _STANDARD_ELEMENTS, True, False,
        "General organic chemistry, closed shell. Recommended default.",
    ),
    ModelSpec(
        "aimnet2-nse", "AIMNet2-NSE (wB97M, open shell)", _STANDARD_ELEMENTS,
        True, True,
        "Radicals, triplets and other open-shell species (multiplicity > 1).",
    ),
    ModelSpec(
        "aimnet2-2025", "AIMNet2-2025 (B97-3c)", _STANDARD_ELEMENTS, True, False,
        "Improved B97-3c reference; recommended B97-3c model, closed shell.",
    ),
    ModelSpec(
        "aimnet2-b973c", "AIMNet2-B97-3c (legacy)", _STANDARD_ELEMENTS, True, False,
        "Original B97-3c model, superseded by AIMNet2-2025. Closed shell.",
    ),
    ModelSpec(
        "aimnet2-rxn", "AIMNet2-rxn (reactions)", _RXN_ELEMENTS, False, False,
        "Bond breaking / transition-state regions. H, C, N, O only; neutral "
        "closed shell only.",
    ),
    ModelSpec(
        "aimnet2-pd", "AIMNet2-Pd (B97-3c, THF)", _PD_ELEMENTS, True, False,
        "Palladium chemistry; implicit THF solvation is built in. No As.",
    ),
)
MODELS_BY_KEY = {m.key: m for m in MODELS}
DEFAULT_MODEL = "aimnet2"
# A closed-shell run that turns out to be open shell switches to this model.
# Both were trained on wB97M-D3 data, but they are separate networks (aimnet
# lists them as different families), so their energies must not be combined.
OPEN_SHELL_FALLBACK = {"aimnet2": "aimnet2-nse"}
ENERGY_SCALE_ADVICE = (
    "For reaction, bond, ionization or attachment energies compute the "
    "closed-shell species with AIMNet2-NSE too."
)

DEVICES = ("auto", "cpu", "cuda")

# Every AIMNet2 model ships four independently trained ensemble members.
# "ensemble" averages all four (energy and forces), at four times the cost.
ENSEMBLE_MEMBERS = (0, 1, 2, 3)
ENSEMBLE_CHOICES = (*ENSEMBLE_MEMBERS, "ensemble")

# The registry alias (e.g. "aimnet2") always loads member 0, and
# AIMNet2Calculator's ensemble_member argument applies to Hugging Face
# repositories only, so each member is loaded by its full registry name.
_REGISTRY_PREFIX = {
    "aimnet2": "aimnet2-wb97m-d3",
    "aimnet2-nse": "aimnet2-nse",
    "aimnet2-2025": "aimnet2-b973c-2025-d3",
    "aimnet2-b973c": "aimnet2-b973c-d3",
    "aimnet2-rxn": "aimnet2-rxn",
    "aimnet2-pd": "aimnet2-pd",
}


def registry_name(key: str, member: int) -> str:
    """Full AIMNet2 registry name of one ensemble member."""
    if member not in ENSEMBLE_MEMBERS:
        raise ValueError(f"Unknown ensemble member: {member!r}")
    return f"{_REGISTRY_PREFIX[key]}_{member}"


# Extra backend settings the dialog shows as combo boxes:
# (keyword for make_calculator, label, [(text, value), ...], tooltip).
BACKEND_OPTIONS = (
    ("member", "Ensemble member:",
     [(f"Member {m}", m) for m in ENSEMBLE_MEMBERS]
     + [("Average of all 4 (slower)", "ensemble")],
     "Each AIMNet2 model has four independently trained members. Member 0 "
     "is the default; the average is more robust and costs four times as much."),
)

_base_cache: dict = {}


def _resolve_device(device: str) -> str:
    if device in (None, "", "auto"):
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def load_model(key: str, device: str = "auto", member: int = 0):
    """Load (and cache) the heavy part of a model.

    The first call for a model downloads its weights (about 9 MB) to the
    AIMNet cache directory; later runs reuse both the file and this
    in-process object, so the second calculation starts immediately.
    """
    name = registry_name(key, member)
    device = _resolve_device(device)
    cache_key = (name, device)
    if cache_key not in _base_cache:
        from aimnet.calculators import AIMNet2Calculator

        _base_cache[cache_key] = AIMNet2Calculator(name, device=device)
    return _base_cache[cache_key]


def make_calculator(key: str, *, charge: int, multiplicity: int,
                    device: str = "auto", member=0):
    """Return a fresh ASE calculator for one run.

    ``member`` is an ensemble member index (0-3) or ``"ensemble"`` for the
    average of all four.
    """
    from aimnet.calculators import AIMNet2ASE

    if member == "ensemble":
        from ase.calculators.mixing import AverageCalculator

        return AverageCalculator([
            AIMNet2ASE(load_model(key, device, m), charge=charge, mult=multiplicity)
            for m in ENSEMBLE_MEMBERS
        ])
    return AIMNet2ASE(load_model(key, device, int(member)), charge=charge,
                      mult=multiplicity)


def check_model(key: str, numbers, charge: int, multiplicity: int) -> tuple[str, list[str]]:
    """Validate a run before any model is loaded.

    Returns ``(model_key_to_use, notes)``; raises ``ValueError`` with a
    user-facing message when the run cannot be done with this model.
    Non-NSE AIMNet2 models silently ignore the multiplicity, so an
    open-shell molecule there would be computed as closed shell and look
    fine -- that is refused here rather than left to the user to notice.
    """
    spec = MODELS_BY_KEY.get(key)
    if spec is None:
        raise ValueError(f"Unknown model: {key!r}")
    notes: list[str] = []

    if multiplicity > 1 and not spec.open_shell:
        fallback = OPEN_SHELL_FALLBACK.get(key)
        if fallback is None:
            raise ValueError(
                f"{spec.label} handles closed-shell molecules only, but the "
                f"multiplicity is {multiplicity}. Use AIMNet2-NSE instead."
            )
        notes.append(
            f"Multiplicity {multiplicity}: switched from {spec.label} to "
            f"{MODELS_BY_KEY[fallback].label}. {ENERGY_SCALE_ADVICE}"
        )
        spec = MODELS_BY_KEY[fallback]

    if charge != 0 and not spec.charged:
        raise ValueError(f"{spec.label} handles neutral molecules only (charge {charge:+d}).")

    unsupported = sorted({int(z) for z in numbers} - spec.elements)
    if unsupported:
        raise ValueError(
            f"{spec.label} does not support: {', '.join(element_symbol(z) for z in unsupported)}.\n"
            f"Supported: {', '.join(element_symbol(z) for z in sorted(spec.elements))}."
        )
    check_spin_state(numbers, charge, multiplicity)
    return spec.key, notes


# ---------------------------------------------------------------------------
# Backend-independent part (kept identical in the OrbMol Calculator)
# ---------------------------------------------------------------------------

HARTREE_TO_EV = 27.211386245988
EV_TO_KCAL_MOL = 23.060547830619
DEBYE_PER_E_ANGSTROM = 4.80320471
# |d(mu)/dQ|^2 in e^2/amu -> IR intensity in km/mol
KM_MOL_PER_E2_AMU = 974.88

OPTIMIZERS = ("LBFGS", "BFGS", "FIRE")


class CalculationCancelled(RuntimeError):
    """Raised from inside a run when the user pressed Cancel."""


def element_symbol(z: int) -> str:
    from ase.data import chemical_symbols

    return chemical_symbols[z] if 0 < z < len(chemical_symbols) else str(z)


def check_spin_state(numbers, charge: int, multiplicity: int) -> None:
    """Refuse a charge / multiplicity pair no molecule can have.

    A manually entered pair is otherwise handed to the model as it is,
    and the model returns an energy for it without complaint.  Same check
    as the Tblite Calculator plugin.
    """
    n_electrons = sum(int(z) for z in numbers) - int(charge)
    unpaired = int(multiplicity) - 1
    if multiplicity < 1 or unpaired > n_electrons or (n_electrons - unpaired) % 2:
        raise ValueError(
            f"Charge {charge:+d} with multiplicity {multiplicity} is impossible "
            f"for this molecule ({n_electrons} electrons). Adjust the charge "
            "or the multiplicity."
        )


def is_unchecked_xyz(mol) -> bool:
    """True for a molecule MoleditPy loaded from XYZ without RDKit chemistry.

    MoleditPy does this for d- and f-block metals and on request. Bonds come
    from distances, there are no formal charges, and RDKit has not worked out
    the hydrogen counts: asking for them raises an error. Every atom,
    hydrogens included, came from the file, so no hydrogen is missing.
    """
    return bool(mol.HasProp("_xyz_skip_checks"))


def derive_charge_and_multiplicity(mol) -> tuple[int, int]:
    """Total charge and spin multiplicity from an RDKit molecule.

    Multiplicity comes from the explicit radical electrons, reconciled
    with the electron count (implicit hydrogens included) so the model is
    never handed an impossible combination.  Same logic as the Tblite
    Calculator plugin.
    """
    from rdkit import Chem

    charge = Chem.GetFormalCharge(mol)
    unpaired = sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
    n_electrons = sum(atom.GetAtomicNum() for atom in mol.GetAtoms()) - charge
    if not is_unchecked_xyz(mol):
        n_electrons += sum(atom.GetTotalNumHs() for atom in mol.GetAtoms())
    if (n_electrons - unpaired) % 2 != 0:
        unpaired = unpaired + 1 if unpaired == 0 else unpaired - 1
    return charge, unpaired + 1


def extract_numbers_positions(mol) -> tuple[list[int], list[list[float]]]:
    """Atomic numbers and Angstrom coordinates of an RDKit molecule.

    Raises ``ValueError`` with a user-facing message for the cases the
    xTB Optimizer plugin learned to guard against: no 3D coordinates,
    hydrogens with no coordinates (they would silently drop out of the
    calculation), and dummy atoms.
    """
    if mol is None:
        raise ValueError("No molecule loaded.")
    if mol.GetNumConformers() == 0:
        raise ValueError(
            "The molecule has no 3D coordinates.\n"
            "Use '3D Edit > Generate 3D Coordinates' first."
        )
    missing_h = 0
    if not is_unchecked_xyz(mol):
        missing_h = sum(atom.GetTotalNumHs() for atom in mol.GetAtoms())
    if missing_h:
        raise ValueError(
            f"The molecule has {missing_h} hydrogen(s) with no 3D coordinates, "
            "which would be left out of the calculation.\n\n"
            "Add explicit hydrogens first."
        )
    conf = mol.GetConformer()
    numbers, positions = [], []
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z == 0:
            raise ValueError("Molecule contains dummy atoms (*). Remove them first.")
        p = conf.GetAtomPosition(atom.GetIdx())
        numbers.append(z)
        positions.append([float(p.x), float(p.y), float(p.z)])
    return numbers, positions


def build_atoms(numbers, positions, charge: int = 0, multiplicity: int = 1):
    """ASE Atoms carrying charge and multiplicity in ``info``.

    Both spellings are set: AIMNet2 reads ``mult``, OrbMol / fairchem read
    ``spin`` (both mean 2S+1).
    """
    from ase import Atoms

    atoms = Atoms(numbers=list(numbers), positions=np.asarray(positions, dtype=float))
    atoms.info.update({"charge": int(charge), "spin": int(multiplicity),
                       "mult": int(multiplicity)})
    return atoms


def _masses(atoms) -> np.ndarray:
    return np.asarray(atoms.get_masses(), dtype=float)


def summarise(atoms) -> dict:
    """Energy, forces and (when the model gives them) charges and dipole."""
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=float)
    norms = np.sqrt((forces ** 2).sum(axis=1))
    result = {
        "energy_ev": energy,
        "energy_hartree": energy / HARTREE_TO_EV,
        "energy_kcal_mol": energy * EV_TO_KCAL_MOL,
        "forces_ev_per_angstrom": forces.tolist(),
        "max_force_ev_per_angstrom": float(norms.max()) if len(norms) else 0.0,
        "rms_force_ev_per_angstrom": float(np.sqrt((norms ** 2).mean())) if len(norms) else 0.0,
        "charges": None,
        "dipole_debye": None,
        "dipole_magnitude_debye": None,
    }
    charges = (atoms.calc.results or {}).get("charges") if atoms.calc else None
    if charges is not None:
        q = np.asarray(charges, dtype=float).reshape(-1)
        if q.shape[0] == len(atoms):
            result["charges"] = q.tolist()
            # Point-charge dipole about the centre of mass: for an ion the
            # dipole depends on the origin, and the editor's origin is
            # arbitrary.
            m = _masses(atoms)
            com = (atoms.positions * m[:, None]).sum(axis=0) / m.sum()
            mu = (q[:, None] * (atoms.positions - com)).sum(axis=0) * DEBYE_PER_E_ANGSTROM
            result["dipole_debye"] = mu.tolist()
            result["dipole_magnitude_debye"] = float(np.linalg.norm(mu))
    return result


def run_singlepoint(numbers, positions, calc, *, charge=0, multiplicity=1) -> dict:
    atoms = build_atoms(numbers, positions, charge, multiplicity)
    atoms.calc = calc
    result = summarise(atoms)
    result.update({"mode": "singlepoint", "charge": charge,
                   "multiplicity": multiplicity,
                   "positions": atoms.get_positions().tolist()})
    return result


def run_optimization(numbers, positions, calc, *, charge=0, multiplicity=1,
                     fmax=0.05, max_steps=500, optimizer="LBFGS",
                     on_step=None, should_stop=None) -> dict:
    """Relax the geometry with an ASE optimizer.

    ``on_step(step, energy_ev, fmax)`` is called after every step;
    ``should_stop()`` returning True cancels the run with
    :class:`CalculationCancelled`.
    """
    from ase import optimize

    if optimizer not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer: {optimizer!r}")
    atoms = build_atoms(numbers, positions, charge, multiplicity)
    atoms.calc = calc
    trajectory: list[float] = []
    trajectory_fmax: list[float] = []

    def observer():
        if should_stop is not None and should_stop():
            raise CalculationCancelled("Optimization cancelled by user.")
        e = float(atoms.get_potential_energy())
        f = atoms.get_forces()
        fm = float(np.sqrt((f ** 2).sum(axis=1).max())) if len(atoms) else 0.0
        trajectory.append(e)
        trajectory_fmax.append(fm)
        if on_step is not None:
            on_step(len(trajectory) - 1, e, fm)

    opt = getattr(optimize, optimizer)(atoms, logfile=None)
    opt.attach(observer, interval=1)
    converged = bool(opt.run(fmax=fmax, steps=max_steps))

    new_positions = atoms.get_positions()
    if not np.isfinite(new_positions).all():
        raise RuntimeError("The optimizer produced non-finite coordinates.")
    result = summarise(atoms)
    result.update({
        "mode": "optimization",
        "charge": charge,
        "multiplicity": multiplicity,
        "converged": converged,
        "steps": max(len(trajectory) - 1, 0),
        "energies_ev": trajectory,
        "fmaxes": trajectory_fmax,
        "positions": new_positions.tolist(),
        "optimizer": optimizer,
        "fmax_threshold": fmax,
    })
    return result


def _numerical_hessian(atoms, delta, should_stop=None) -> np.ndarray:
    """Central-difference Hessian (eV/A^2) from forces."""
    n = len(atoms)
    hessian = np.zeros((3 * n, 3 * n))
    ref = atoms.get_positions().copy()
    try:
        for i in range(n):
            for k in range(3):
                if should_stop is not None and should_stop():
                    raise CalculationCancelled("Frequency calculation cancelled by user.")
                pos = ref.copy()
                pos[i, k] += delta
                atoms.set_positions(pos)
                f_plus = atoms.get_forces().reshape(-1).copy()
                pos[i, k] -= 2 * delta
                atoms.set_positions(pos)
                f_minus = atoms.get_forces().reshape(-1).copy()
                hessian[3 * i + k] = -(f_plus - f_minus) / (2 * delta)
    finally:
        atoms.set_positions(ref)
    return 0.5 * (hessian + hessian.T)


# An atom farther than this from the molecular axis makes the molecule
# non-linear.  An absolute distance, not a ratio of singular values: an
# optimizer leaves a linear molecule slightly bent (a soft one such as
# diacetylene by about 0.02 angstrom at a force of 0.01 eV/angstrom), and
# such a molecule must still get 3N-5 modes.
LINEAR_TOLERANCE_ANGSTROM = 0.05


def _is_linear(positions, tol=LINEAR_TOLERANCE_ANGSTROM) -> bool:
    """True when every atom lies within ``tol`` angstrom of one line."""
    pos = np.asarray(positions, dtype=float)
    if len(pos) < 3:
        return True
    centred = pos - pos.mean(axis=0)
    axis = np.linalg.svd(centred)[2][0]
    off_axis = centred - np.outer(centred @ axis, axis)
    return float(np.sqrt((off_axis ** 2).sum(axis=1)).max()) <= tol


def _translation_rotation_basis(positions, masses) -> np.ndarray:
    """Orthonormal mass-weighted basis of rigid-body motions (3N x k).

    k is 3 for one atom, 5 for a linear molecule and 6 otherwise.  For a
    (nearly) linear molecule the rotation about the molecular axis is left
    out: its vector is tiny and points along a bending mode, so keeping it
    would remove a real vibration.
    """
    pos = np.asarray(positions, dtype=float)
    sqm = np.sqrt(masses)
    com = (pos * masses[:, None]).sum(axis=0) / masses.sum()
    r = pos - com
    vecs = []
    for k in range(3):
        v = np.zeros_like(pos)
        v[:, k] = sqm
        vecs.append(v.reshape(-1))
    if len(pos) > 1:
        if _is_linear(pos):
            line = np.linalg.svd(r)[2][0]
            axes = np.linalg.svd(np.eye(3) - np.outer(line, line))[0][:, :2].T
        else:
            axes = np.eye(3)
        for axis in axes:
            vecs.append((np.cross(axis, r) * sqm[:, None]).reshape(-1))
    mat = np.array(vecs).T
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    return u[:, s > 1e-6 * s.max()]


def harmonic_frequencies(hessian, positions, masses) -> dict:
    """Wavenumbers (cm^-1) with rigid-body motions projected out.

    Imaginary frequencies are returned as negative numbers.
    """
    from ase import units

    masses = np.asarray(masses, dtype=float)
    n = len(masses)
    inv_sqm = np.repeat(1.0 / np.sqrt(masses), 3)
    hmw = np.asarray(hessian, dtype=float) * np.outer(inv_sqm, inv_sqm)
    basis = _translation_rotation_basis(positions, masses)
    # Diagonalise in the space orthogonal to the rigid-body motions, so
    # exactly 3N-6 (3N-5) vibrations come out and none is dropped by size.
    internal = np.linalg.svd(basis, full_matrices=True)[0][:, basis.shape[1]:]
    if internal.shape[1]:
        h_int = internal.T @ hmw @ internal
        evals, vecs = np.linalg.eigh(0.5 * (h_int + h_int.T))
        evecs = internal @ vecs
    else:
        evals, evecs = np.zeros(0), np.zeros((3 * n, 0))
    keep = np.arange(len(evals))
    # eigenvalue eV/(A^2 amu) -> hbar*omega in eV -> cm^-1 (as ase.vibrations)
    s = units._hbar * 1e10 / math.sqrt(units._e * units._amu)
    freqs = []
    for ev in evals[keep]:
        energy = s * math.sqrt(abs(ev))
        freqs.append((energy if ev >= 0 else -energy) / units.invcm)
    modes = (evecs[:, keep] * inv_sqm[:, None]).T.reshape(len(keep), n, 3)
    norms = np.linalg.norm(modes.reshape(len(keep), 3 * n), axis=1)
    modes = modes / np.where(norms > 0, norms, 1.0)[:, None, None]
    real = [f for f in freqs if f > 0]
    zpe_ev = 0.5 * sum(f * units.invcm for f in real)
    return {
        "frequencies_cm1": freqs,
        "normal_modes": modes.tolist(),
        "n_imaginary": sum(1 for f in freqs if f < 0),
        "zpe_ev": zpe_ev,
        "zpe_kcal_mol": zpe_ev * EV_TO_KCAL_MOL,
    }


def _dipole_e_angstrom(atoms, origin):
    """Point-charge dipole (e*A) from the model's atomic charges, or None."""
    atoms.get_potential_energy()
    charges = (atoms.calc.results or {}).get("charges") if atoms.calc else None
    if charges is None:
        return None
    q = np.asarray(charges, dtype=float).reshape(-1)
    if q.shape[0] != len(atoms):
        return None
    return (q[:, None] * (atoms.positions - origin)).sum(axis=0)


def ir_intensities(atoms, modes, step=0.01, should_stop=None):
    """Approximate IR intensities (km/mol) from charge-model dipoles.

    For each normal mode the point-charge dipole is evaluated at +/- ``step``
    A along the (unit, Cartesian) mode; its derivative with respect to the
    mass-weighted normal coordinate gives the intensity in the double
    harmonic approximation.  Returns None when the model gives no charges.
    """
    masses = _masses(atoms)
    rest = atoms.get_positions().copy()
    origin = (rest * masses[:, None]).sum(axis=0) / masses.sum()
    out = []
    try:
        for mode in np.asarray(modes, dtype=float):
            if should_stop is not None and should_stop():
                raise CalculationCancelled()
            reduced_mass = float((masses[:, None] * mode ** 2).sum())
            dip = []
            for sign in (1.0, -1.0):
                atoms.set_positions(rest + sign * step * mode)
                mu = _dipole_e_angstrom(atoms, origin)
                if mu is None:
                    return None
                dip.append(mu)
            dmu_dq = (dip[0] - dip[1]) / (2 * step) / math.sqrt(reduced_mass)
            out.append(float(KM_MOL_PER_E2_AMU * (dmu_dq ** 2).sum()))
    finally:
        atoms.set_positions(rest)
    return out


def run_frequencies(numbers, positions, calc, *, charge=0, multiplicity=1,
                    delta=0.005, should_stop=None, prefer_analytic=True) -> dict:
    """Harmonic frequencies at the given geometry.

    Uses the model's analytic Hessian when the calculator offers
    ``get_hessian`` (AIMNet2 does), otherwise central differences of the
    forces (6N force calls).
    """
    atoms = build_atoms(numbers, positions, charge, multiplicity)
    atoms.calc = calc
    result = summarise(atoms)
    hessian = None
    method = "numerical"
    if prefer_analytic and hasattr(calc, "get_hessian"):
        try:
            hessian = np.asarray(calc.get_hessian(atoms), dtype=float)
            method = "analytic"
        except Exception:  # noqa: BLE001 - fall back to finite differences
            hessian = None
    if hessian is None:
        hessian = _numerical_hessian(atoms, delta, should_stop)
    result.update(harmonic_frequencies(hessian, atoms.get_positions(), _masses(atoms)))
    result["ir_intensities_km_mol"] = None
    if result["charges"] is not None and result["normal_modes"]:
        result["ir_intensities_km_mol"] = ir_intensities(
            atoms, result["normal_modes"], should_stop=should_stop)
    result.update({
        "mode": "frequencies",
        "charge": charge,
        "multiplicity": multiplicity,
        "hessian_method": method,
        "positions": atoms.get_positions().tolist(),
        # Frequencies away from a stationary point are not meaningful.
        "stationary": result["max_force_ev_per_angstrom"] < 0.05,
    })
    return result
