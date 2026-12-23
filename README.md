# AIMNet2 Calculator

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25275658.svg)](https://doi.org/10.5281/zenodo.25275658)

A MoleditPy plugin for machine-learning potential calculations with
[AIMNet2](https://github.com/isayevlab/aimnetcentral) through its ASE
calculator: near-DFT (ωB97M-D3 / B97-3c) energies and forces for organic
molecules, fast enough to run on a laptop CPU.

The OrbMol Calculator plugin has the same layout with OrbMol as the backend.

![AIMNet2 Calculator after an optimization](docs/screenshot.png)

## Features

- **Tasks:** single point, geometry optimization, harmonic frequencies, and
  optimization followed by frequencies
- **Models:** every released AIMNet2 model
  - AIMNet2 (ωB97M-D3) — general organic chemistry, closed shell (default)
  - AIMNet2-NSE (ωB97M) — radicals, triplets and other open-shell species
  - AIMNet2-2025 (B97-3c) — the recommended B97-3c model
  - AIMNet2-B97-3c — the original B97-3c model (legacy)
  - AIMNet2-rxn — bond breaking and transition-state regions (H, C, N and O
    only, neutral only)
  - AIMNet2-Pd (B97-3c, implicit THF) — palladium chemistry
- **Ensemble:** pick one of the four ensemble members of each model, or
  average all four
- **Properties:** total energy (eV, Hartree, kcal/mol), forces (max / RMS),
  atomic partial charges and the dipole from them, frequencies with
  imaginary modes marked and the zero-point energy
- **Optimization:** LBFGS, BFGS or FIRE (ASE), with a live graph of the
  energy and the largest force per step, a step table, and Cancel;
  optimized coordinates go back to the editor with an undo checkpoint
- **Frequencies:** analytic Hessian from AIMNet2, with translations and
  rotations projected out
- **Vibrations:** pick a mode to see its displacement arrows in the 3D view,
  or press Play to animate a copy; the molecule in the editor does not move.
  The modes are also drawn as a stick spectrum with approximate IR
  intensities from AIMNet2's atomic charges (point-charge dipole
  derivatives), a qualitative guide rather than a DFT IR spectrum
- **Charge / spin:** read from the molecule (RDKit formal charge and radical
  electrons) or set by hand. An open-shell molecule run with the default
  model switches to AIMNet2-NSE automatically; the other closed-shell models
  refuse it rather than silently computing it as closed shell
- **Device:** CPU, CUDA, or automatic
- **Summary:** the energy on top and the other results in a labelled grid,
  with warnings highlighted and a Copy button for plain text
- **Saving:** Save plot (optimisation graph / IR spectrum as PNG, SVG or
  CSV), Save GIF (the selected mode's animation, with an arrow scale
  setting), and Save / Load results (a text report plus the run as plain
  JSON, molecule included, shown again on load)
- Calculations run on a background thread; the dialog stays responsive

![Vibrations tab](docs/frequencies.png)

## Supported elements

H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I. AIMNet2-Pd swaps As for Pd;
AIMNet2-rxn supports H, C, N and O only.
No other metals: for metal complexes use the OrbMol Calculator.

## Requirements

- MoleditPy >= 5.0.0, < 6.0.0
- Python >= 3.11
- `aimnet` with its ASE extra (pulls in PyTorch)

```bash
pip install "aimnet[ase]"
```

On a machine without an NVIDIA GPU, installing the CPU build of PyTorch
first avoids several GB of CUDA libraries:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "aimnet[ase]"
```

The first calculation with each model downloads its weights (about 9 MB) to
the AIMNet cache directory; later runs work offline.

`aimnet` and orb-models 0.7.0 require different versions of
`nvalchemi-toolkit-ops`, so the AIMNet2 and OrbMol Calculators cannot share
one Python environment with these releases.

## Notes

- Energies from different model families (ωB97M-D3, NSE, B97-3c, B97-3c
  2025, rxn, Pd) must not be combined: compare energies only within one model.
  For a radical or ion computed with AIMNet2-NSE, compute the closed-shell
  species with AIMNet2-NSE too.
- Frequencies are meaningful only at a stationary point. The summary warns
  when the largest force is above 0.05 eV/Å; use "Optimization +
  frequencies" in that case.
- The ensemble average combines energies and forces; it reports no partial
  charges and uses a numerical Hessian, so it is about four times slower
  (frequencies more than that).

## License

The plugin is LGPL-3.0-or-later. AIMNet2 and its model weights are MIT
licensed by their authors.

## Citation

If you use AIMNet2 results, please cite the AIMNet2 paper (Anstine,
Zubatyuk and Isayev, *Chem. Sci.* 2025, doi:10.1039/D4SC08572H) along with
this plugin: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25275658.svg)](https://doi.org/10.5281/zenodo.25275658)
