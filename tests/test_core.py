"""Headless tests for core.py.

Backend-independent logic runs against ASE's EMT calculator (always
available with ASE). Tests marked ``real_model`` use the actual AIMNet2
weights and are skipped when ``aimnet`` is not installed or the weights
cannot be downloaded.
"""

import math

import numpy as np
import pytest
from ase.calculators.emt import EMT
from rdkit import Chem
from rdkit.Chem import AllChem

from aimnet2_calculator import core

H2O = ([8, 1, 1], [[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]])


def _embedded(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    return mol


# --------------------------------------------------------------------------
# Charge / multiplicity and molecule extraction
# --------------------------------------------------------------------------

@pytest.mark.parametrize("smiles, expected", [
    ("CCO", (0, 1)),
    ("[NH4+]", (1, 1)),
    ("C[O-]", (-1, 1)),
    ("[CH3]", (0, 2)),
    ("[CH2]", (0, 3)),
])
def test_derive_charge_and_multiplicity(smiles, expected):
    assert core.derive_charge_and_multiplicity(Chem.MolFromSmiles(smiles)) == expected


def test_parity_is_reconciled():
    # A radical count RDKit does not see: odd electrons must not be a singlet.
    mol = Chem.MolFromSmiles("[CH3]")
    for atom in mol.GetAtoms():
        atom.SetNumRadicalElectrons(0)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(3)
    assert core.derive_charge_and_multiplicity(mol) == (0, 2)


def test_extract_numbers_positions_ok():
    numbers, positions = core.extract_numbers_positions(_embedded("O"))
    assert numbers == [8, 1, 1]
    assert len(positions) == 3 and all(len(p) == 3 for p in positions)


def test_extract_rejects_missing_inputs():
    with pytest.raises(ValueError, match="No molecule"):
        core.extract_numbers_positions(None)
    with pytest.raises(ValueError, match="no 3D"):
        core.extract_numbers_positions(Chem.MolFromSmiles("CCO"))


def test_extract_rejects_implicit_hydrogens():
    mol = Chem.MolFromSmiles("CO")
    AllChem.EmbedMolecule(mol, randomSeed=1)
    with pytest.raises(ValueError, match="hydrogen"):
        core.extract_numbers_positions(mol)


def test_extract_rejects_bracket_hydrogens():
    # [OH2]: the Hs are written into the atom, not implicit.
    mol = Chem.MolFromSmiles("[OH2]")
    AllChem.EmbedMolecule(mol, randomSeed=1)
    with pytest.raises(ValueError, match="hydrogen"):
        core.extract_numbers_positions(mol)


def _unchecked_xyz(rows, bonds):
    """A molecule as MoleditPy builds it from an XYZ file without RDKit chemistry."""
    rw = Chem.RWMol()
    conf = Chem.Conformer(len(rows))
    for i, (symbol, *xyz) in enumerate(rows):
        rw.AddAtom(Chem.Atom(symbol))
        conf.SetAtomPosition(i, [float(v) for v in xyz])
    rw.AddConformer(conf)
    for i, j in bonds:
        rw.AddBond(i, j, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    mol.SetIntProp("_xyz_skip_checks", 1)
    return mol


def _iron_dicarbonyl():
    return _unchecked_xyz(
        [("C", 1.8, 0, 0), ("O", 2.95, 0, 0), ("Fe", 0, 0, 0),
         ("C", -1.8, 0, 0), ("O", -2.95, 0, 0)],
        [(0, 1), (0, 2), (2, 3), (3, 4)])


@pytest.mark.parametrize("cached", [False, True])
def test_metal_complex_from_xyz_is_read(cached):
    mol = _iron_dicarbonyl()
    if cached:  # a host action may have filled in hydrogens on the CO carbons
        mol.UpdatePropertyCache(strict=False)
    numbers, positions = core.extract_numbers_positions(mol)
    assert numbers == [6, 8, 26, 6, 8] and positions[0] == [1.8, 0.0, 0.0]
    assert core.derive_charge_and_multiplicity(mol) == (0, 1)


def test_odd_electron_xyz_is_a_doublet():
    mol = _unchecked_xyz([("Cu", 0, 0, 0), ("O", 1.8, 0, 0), ("H", 2.1, 0.9, 0),
                          ("H", 2.1, -0.9, 0)], [(0, 1), (1, 2), (1, 3)])
    assert core.derive_charge_and_multiplicity(mol) == (0, 2)


def test_extract_rejects_dummy_atoms():
    mol = Chem.MolFromSmiles("*C")
    mol = Chem.AddHs(mol)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(i), 0.0, 0.0))
    mol.AddConformer(conf)
    with pytest.raises(ValueError, match="dummy"):
        core.extract_numbers_positions(mol)


# --------------------------------------------------------------------------
# Model checks (backend section)
# --------------------------------------------------------------------------

def test_check_model_default_closed_shell():
    assert core.check_model("aimnet2", [6, 1, 1, 1, 1], 0, 1) == ("aimnet2", [])


def test_check_model_switches_to_nse_for_open_shell():
    key, notes = core.check_model("aimnet2", [6, 1, 1, 1], 0, 2)
    assert key == "aimnet2-nse"
    assert notes and "NSE" in notes[0]


def test_check_model_refuses_open_shell_without_fallback():
    with pytest.raises(ValueError, match="closed-shell"):
        core.check_model("aimnet2-2025", [6, 1, 1, 1], 0, 2)


def test_check_model_rxn_is_neutral_only():
    with pytest.raises(ValueError, match="neutral"):
        core.check_model("aimnet2-rxn", [7, 1, 1, 1, 1], 1, 1)


def test_check_model_rxn_supports_hcno_only():
    assert core.check_model("aimnet2-rxn", [6, 7, 8, 1, 1, 1], 0, 1)[0] == "aimnet2-rxn"
    with pytest.raises(ValueError, match="does not support: S"):
        core.check_model("aimnet2-rxn", [16, 1, 1], 0, 1)


def test_check_model_unsupported_element():
    with pytest.raises(ValueError, match="Fe"):
        core.check_model("aimnet2", [26, 6, 8], 0, 1)
    # Pd only in the Pd model, which drops As.
    assert core.check_model("aimnet2-pd", [46, 6, 1, 1], 0, 1)[0] == "aimnet2-pd"
    with pytest.raises(ValueError, match="As"):
        core.check_model("aimnet2-pd", [33, 1, 1, 1], 0, 1)


def test_check_model_unknown():
    with pytest.raises(ValueError, match="Unknown model"):
        core.check_model("nope", [1, 1], 0, 1)


def test_models_table_is_consistent():
    assert core.DEFAULT_MODEL in core.MODELS_BY_KEY
    for src, dst in core.OPEN_SHELL_FALLBACK.items():
        assert core.MODELS_BY_KEY[dst].open_shell
        assert not core.MODELS_BY_KEY[src].open_shell


def test_make_calculator_wires_backend(monkeypatch):
    created = {}

    class FakeBase:
        def __init__(self, model, device=None):
            created["base"] = (model, device)

    class FakeASE:
        def __init__(self, base, charge=0, mult=1):
            created["ase"] = (base, charge, mult)

    import aimnet.calculators as ac

    monkeypatch.setattr(ac, "AIMNet2Calculator", FakeBase)
    monkeypatch.setattr(ac, "AIMNet2ASE", FakeASE)
    monkeypatch.setattr(core, "_base_cache", {})
    core.make_calculator("aimnet2-nse", charge=-1, multiplicity=2, device="cpu")
    core.make_calculator("aimnet2-nse", charge=0, multiplicity=2, device="cpu")
    assert created["base"] == ("aimnet2-nse_0", "cpu")
    assert created["ase"][1:] == (0, 2)
    assert len(core._base_cache) == 1  # model loaded once, reused


def test_make_calculator_members_and_ensemble(monkeypatch):
    from ase.calculators.mixing import AverageCalculator

    import aimnet.calculators as ac

    members = []

    class FakeBase:
        def __init__(self, model, device=None):
            members.append(int(model.rsplit("_", 1)[1]))

    monkeypatch.setattr(ac, "AIMNet2Calculator", FakeBase)
    monkeypatch.setattr(ac, "AIMNet2ASE", lambda base, charge=0, mult=1: EMT())
    monkeypatch.setattr(core, "_base_cache", {})
    core.make_calculator("aimnet2", charge=0, multiplicity=1, device="cpu", member=2)
    assert members == [2]
    calc = core.make_calculator("aimnet2", charge=0, multiplicity=1, device="cpu",
                                member="ensemble")
    assert isinstance(calc, AverageCalculator)
    assert sorted(members) == [0, 1, 2, 3]  # member 2 reused from the cache
    with pytest.raises(ValueError, match="member"):
        core.make_calculator("aimnet2", charge=0, multiplicity=1, device="cpu", member=7)


def test_every_model_and_member_has_a_registry_name():
    for spec in core.MODELS:
        for m in core.ENSEMBLE_MEMBERS:
            assert core.registry_name(spec.key, m).endswith(f"_{m}")


def test_registry_names_exist_in_aimnet():
    pytest.importorskip("aimnet")
    from aimnet.calculators import model_registry

    known = model_registry.load_model_registry()["models"]
    for spec in core.MODELS:
        for m in core.ENSEMBLE_MEMBERS:
            assert core.registry_name(spec.key, m) in known


def test_backend_options_match_make_calculator():
    import inspect

    params = inspect.signature(core.make_calculator).parameters
    for name, _label, choices, _tip in core.BACKEND_OPTIONS:
        assert name in params
        assert choices


# --------------------------------------------------------------------------
# Backend-independent calculations (EMT stand-in)
# --------------------------------------------------------------------------

def test_build_atoms_carries_charge_and_spin():
    atoms = core.build_atoms(*H2O, charge=-1, multiplicity=2)
    assert atoms.info == {"charge": -1, "spin": 2, "mult": 2}


def test_singlepoint_summary_units():
    r = core.run_singlepoint(*H2O, EMT())
    assert math.isclose(r["energy_kcal_mol"], r["energy_ev"] * core.EV_TO_KCAL_MOL)
    assert math.isclose(r["energy_hartree"] * core.HARTREE_TO_EV, r["energy_ev"])
    assert len(r["forces_ev_per_angstrom"]) == 3
    assert r["max_force_ev_per_angstrom"] >= r["rms_force_ev_per_angstrom"] > 0
    assert r["charges"] is None  # EMT has no charges


def test_summary_dipole_from_charges_about_com():
    atoms = core.build_atoms([1, 1], [[0, 0, 0], [0, 0, 1.0]])
    atoms.calc = EMT()
    atoms.get_potential_energy()
    atoms.calc.results["charges"] = np.array([0.5, -0.5])
    r = core.summarise(atoms)
    assert r["charges"] == [0.5, -0.5]
    assert math.isclose(r["dipole_magnitude_debye"], 0.5 * core.DEBYE_PER_E_ANGSTROM, rel_tol=1e-6)


@pytest.mark.parametrize("optimizer", core.OPTIMIZERS)
def test_optimization_lowers_energy(optimizer):
    steps = []
    start = core.run_singlepoint(*H2O, EMT())["energy_ev"]
    r = core.run_optimization(*H2O, EMT(), fmax=0.05, max_steps=300,
                              optimizer=optimizer, on_step=lambda *a: steps.append(a))
    assert r["converged"]
    assert r["energy_ev"] < start
    assert r["max_force_ev_per_angstrom"] < 0.05
    assert steps and steps[0][0] == 0
    assert r["steps"] == len(steps) - 1
    assert r["energies_ev"][-1] == pytest.approx(r["energy_ev"])


def test_optimization_not_converged_when_steps_run_out():
    r = core.run_optimization(*H2O, EMT(), fmax=1e-6, max_steps=2)
    assert not r["converged"]


def test_optimization_cancel():
    calls = []

    def should_stop():
        calls.append(1)
        return len(calls) > 2

    with pytest.raises(core.CalculationCancelled):
        core.run_optimization(*H2O, EMT(), fmax=1e-6, max_steps=100,
                              should_stop=should_stop)


def test_optimization_unknown_optimizer():
    with pytest.raises(ValueError, match="optimizer"):
        core.run_optimization(*H2O, EMT(), optimizer="MDMin")


def test_numerical_frequencies_water_emt():
    opt = core.run_optimization(*H2O, EMT(), fmax=1e-4, max_steps=500)
    r = core.run_frequencies(H2O[0], opt["positions"], EMT())
    assert r["hessian_method"] == "numerical"
    assert len(r["frequencies_cm1"]) == 3  # 3N - 6
    assert r["n_imaginary"] == 0
    assert r["stationary"]
    assert r["zpe_ev"] > 0
    assert np.array(r["normal_modes"]).shape == (3, 3, 3)


def test_harmonic_frequencies_linear_and_atom():
    # Harmonic diatomic: k = 1 eV/A^2, mu = 0.5 amu -> known wavenumber.
    from ase import units

    k = 1.0
    h = np.zeros((6, 6))
    h[2, 2] = h[5, 5] = k
    h[2, 5] = h[5, 2] = -k
    r = core.harmonic_frequencies(h, [[0, 0, 0], [0, 0, 0.74]], [1.0, 1.0])
    assert len(r["frequencies_cm1"]) == 1
    s = units._hbar * 1e10 / math.sqrt(units._e * units._amu)
    expected = s * math.sqrt(k / 0.5) / units.invcm
    assert r["frequencies_cm1"][0] == pytest.approx(expected, rel=1e-6)
    one = core.harmonic_frequencies(np.zeros((3, 3)), [[0, 0, 0]], [1.0])
    assert one["frequencies_cm1"] == []


def _linear_co2_hessian(masses):
    """A Cartesian Hessian with four known vibrations of exactly linear CO2."""
    pos = np.array([[0.0, 0.0, 0.0], [1.16, 0.0, 0.0], [-1.16, 0.0, 0.0]])
    basis = core._translation_rotation_basis(pos, masses)
    assert basis.shape[1] == 5
    internal = np.linalg.svd(basis, full_matrices=True)[0][:, 5:]
    hmw = internal @ np.diag([2.0, 3.0, 5.0, 7.0]) @ internal.T
    sqm = np.repeat(np.sqrt(masses), 3)
    return hmw * np.outer(sqm, sqm)


@pytest.mark.parametrize("bend", [0.0, 1e-5, 1e-3, 3e-3])
def test_nearly_linear_molecule_keeps_all_bending_modes(bend):
    # An optimizer leaves CO2 bent by a few thousandths of an angstrom.
    # It must still get 3N-5 = 4 modes, with no bend lost or set to zero.
    masses = np.array([12.0, 16.0, 16.0])
    hessian = _linear_co2_hessian(masses)
    pos = [[0.0, 0.0, 0.0], [1.16, bend, 0.0], [-1.16, bend, 0.0]]
    r = core.harmonic_frequencies(hessian, pos, masses)
    exact = core.harmonic_frequencies(hessian, [[0, 0, 0], [1.16, 0, 0], [-1.16, 0, 0]], masses)
    assert len(r["frequencies_cm1"]) == 4
    assert r["n_imaginary"] == 0
    assert r["frequencies_cm1"] == pytest.approx(exact["frequencies_cm1"], rel=1e-3)
    assert min(r["frequencies_cm1"]) > 100


def test_long_linear_molecule_keeps_a_soft_bend():
    # Diacetylene with a leftover bend of about 0.02 angstrom off the axis.
    x = np.array([-2.95, -1.89, -0.69, 0.69, 1.89, 2.95])
    masses = np.array([1.0, 12.0, 12.0, 12.0, 12.0, 1.0])
    straight = np.column_stack([x, np.zeros(6), np.zeros(6)])
    basis = core._translation_rotation_basis(straight, masses)
    internal = np.linalg.svd(basis, full_matrices=True)[0][:, basis.shape[1]:]
    hmw = internal @ np.diag(np.linspace(0.05, 5.0, 13)) @ internal.T
    sqm = np.repeat(np.sqrt(masses), 3)
    hessian = hmw * np.outer(sqm, sqm)
    exact = core.harmonic_frequencies(hessian, straight, masses)
    bent = straight.copy()
    bent[:, 1] = 0.006 * x ** 2
    r = core.harmonic_frequencies(hessian, bent, masses)
    assert len(r["frequencies_cm1"]) == 13 and r["n_imaginary"] == 0
    assert r["zpe_kcal_mol"] == pytest.approx(exact["zpe_kcal_mol"], rel=0.01)


def test_bent_molecule_has_three_n_minus_six_modes():
    assert core._is_linear([[0, 0, 0], [1.16, 0.0, 0], [-1.16, 0.003, 0]])
    assert not core._is_linear([[0, 0, 0], [1.16, 0.3, 0], [-1.16, 0.3, 0]])
    masses = np.array([12.0, 16.0, 16.0])
    bent = [[0.0, 0.0, 0.0], [1.16, 0.3, 0.0], [-1.16, 0.3, 0.0]]
    assert core._translation_rotation_basis(np.array(bent), masses).shape[1] == 6
    r = core.harmonic_frequencies(np.eye(9), bent, masses)
    assert len(r["frequencies_cm1"]) == 3


def test_imaginary_frequency_is_negative():
    h = np.zeros((6, 6))
    h[2, 2] = h[5, 5] = -1.0
    h[2, 5] = h[5, 2] = 1.0
    r = core.harmonic_frequencies(h, [[0, 0, 0], [0, 0, 1.0]], [1.0, 1.0])
    assert r["n_imaginary"] == 1 and r["frequencies_cm1"][0] < 0
    assert r["zpe_ev"] == 0


def test_frequencies_use_analytic_hessian_when_offered():
    calc = EMT()
    ref = core.run_frequencies(*H2O, EMT())
    calc.get_hessian = lambda atoms: core._numerical_hessian(atoms, 0.005)
    r = core.run_frequencies(*H2O, calc)
    assert r["hessian_method"] == "analytic"
    assert r["frequencies_cm1"] == pytest.approx(ref["frequencies_cm1"], rel=1e-6)


def test_frequencies_fall_back_when_analytic_fails():
    calc = EMT()

    def broken(atoms):
        raise RuntimeError("no hessian")

    calc.get_hessian = broken
    assert core.run_frequencies(*H2O, calc)["hessian_method"] == "numerical"


def test_frequency_cancel():
    with pytest.raises(core.CalculationCancelled):
        core.run_frequencies(*H2O, EMT(), prefer_analytic=False, should_stop=lambda: True)


class FixedChargeEMT(EMT):
    """EMT that also reports fixed atomic charges, like a charge model."""

    implemented_properties = list(EMT.implemented_properties) + ["charges"]

    def __init__(self, charges):
        super().__init__()
        self.fixed = np.asarray(charges, dtype=float)

    def calculate(self, *args, **kwargs):
        super().calculate(*args, **kwargs)
        self.results["charges"] = self.fixed.copy()


def test_ir_intensities_match_fixed_charges():
    q = np.array([-0.8, 0.4, 0.4])
    r = core.run_frequencies(*H2O, FixedChargeEMT(q))
    ints = r["ir_intensities_km_mol"]
    assert ints is not None and len(ints) == len(r["frequencies_cm1"])
    masses = core._masses(core.build_atoms(*H2O))
    for mode, value in zip(np.asarray(r["normal_modes"]), ints):
        # Fixed charges: the dipole is linear in the displacement.
        dmu = (q[:, None] * mode).sum(axis=0)
        mu = float((masses[:, None] * mode ** 2).sum())
        assert value == pytest.approx(core.KM_MOL_PER_E2_AMU * dmu @ dmu / mu, rel=1e-4)


def test_ir_intensities_need_charges():
    r = core.run_frequencies(*H2O, EMT())
    assert r["ir_intensities_km_mol"] is None
    atoms = core.build_atoms(*H2O)
    atoms.calc = FixedChargeEMT([0.1, -0.1])  # wrong length: ignored
    assert core.ir_intensities(atoms, np.eye(9)[:1].reshape(1, 3, 3)) is None


def test_ir_intensities_cancel_and_restore_positions():
    atoms = core.build_atoms(*H2O)
    atoms.calc = FixedChargeEMT([-0.8, 0.4, 0.4])
    before = atoms.get_positions().copy()
    with pytest.raises(core.CalculationCancelled):
        core.ir_intensities(atoms, np.ones((1, 3, 3)), should_stop=lambda: True)
    assert np.allclose(atoms.get_positions(), before)


def test_element_symbol():
    assert core.element_symbol(6) == "C"
    assert core.element_symbol(0) == "0"


# --------------------------------------------------------------------------
# Real AIMNet2 (skipped without the package or network)
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def aimnet_calc():
    pytest.importorskip("aimnet")
    try:
        return lambda charge=0, mult=1, key="aimnet2": core.make_calculator(
            key, charge=charge, multiplicity=mult, device="cpu")
    except Exception as exc:  # pragma: no cover - network
        pytest.skip(f"AIMNet2 unavailable: {exc}")


def _try(fn):
    try:
        return fn()
    except (OSError, ConnectionError) as exc:  # pragma: no cover - network
        pytest.skip(f"model download failed: {exc}")


@pytest.mark.real_model
def test_real_water_opt_and_frequencies(aimnet_calc):
    r = _try(lambda: core.run_optimization(*H2O, aimnet_calc(), fmax=1e-3, max_steps=200))
    assert r["converged"]
    assert r["charges"] is not None and r["charges"][0] < 0  # O is negative
    assert sum(r["charges"]) == pytest.approx(0.0, abs=1e-3)
    f = core.run_frequencies(H2O[0], r["positions"], aimnet_calc())
    assert f["hessian_method"] == "analytic"
    assert f["n_imaginary"] == 0
    freqs = sorted(f["frequencies_cm1"])
    # wB97M water: bend ~1600, stretches ~3800-3950 cm-1
    assert 1450 < freqs[0] < 1750
    assert 3600 < freqs[1] < 4100 and 3600 < freqs[2] < 4100
    num = core.run_frequencies(H2O[0], r["positions"], aimnet_calc(), prefer_analytic=False)
    assert num["frequencies_cm1"] == pytest.approx(f["frequencies_cm1"], rel=0.02)


@pytest.mark.real_model
def test_real_charge_and_open_shell(aimnet_calc):
    numbers, positions = core.extract_numbers_positions(_embedded("C[O-]"))
    r = _try(lambda: core.run_singlepoint(numbers, positions, aimnet_calc(charge=-1), charge=-1))
    assert sum(r["charges"]) == pytest.approx(-1.0, abs=1e-3)

    rad = Chem.AddHs(Chem.MolFromSmiles("[CH3]"))
    AllChem.EmbedMolecule(rad, randomSeed=3)
    numbers, positions = core.extract_numbers_positions(rad)
    key, _ = core.check_model("aimnet2", numbers, 0, 2)
    r = _try(lambda: core.run_optimization(numbers, positions,
                                           aimnet_calc(mult=2, key=key),
                                           multiplicity=2, fmax=0.01))
    assert r["converged"]



@pytest.mark.parametrize("charge, mult", [(0, 2), (1, 1), (0, 12), (0, 0)])
def test_check_model_refuses_impossible_charge_and_multiplicity(charge, mult):
    """Regression: a manually entered pair that no molecule can have (water,
    10 electrons, as a doublet) was handed to the model unchecked."""
    with pytest.raises(ValueError, match="impossible"):
        core.check_model("aimnet2", [8, 1, 1], charge, mult)


def test_check_model_accepts_possible_open_shell_pairs():
    assert core.check_model("aimnet2", [8, 1, 1], 1, 2)[0]
    assert core.check_model("aimnet2", [8, 1, 1], 0, 3)[0]
