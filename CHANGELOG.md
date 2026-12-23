# Changelog

## 0.2.1 — 2026-12-23

### Wrong results

- An open-shell molecule run with the default model switches to AIMNet2-NSE,
  a separately trained network, and only the log said so. The summary and
  the report now say that energies of the two models must not be combined.
  Recompute bond, ionization and attachment energies that mixed them, with
  AIMNet2-NSE for the closed-shell species too.
- A project, XYZ or input file saved while a vibration was playing contained
  the displaced geometry (by up to the amplitude, 0.3 A by default). Play and
  Save GIF now draw a copy. Save again any file written during Play.
- Opening the molecule of a loaded run changed only the 3D structure: the 2D
  drawing and the file name of the open project stayed, so the next save
  wrote both structures into that project. It now opens as a new document,
  after the usual question about unsaved changes. Check projects saved right
  after loading a run of another molecule.
- Load results took an isomer with the same element order (o- and m-xylene)
  for the saved molecule and could put the coordinates on the wrong bonds.
- A long linear molecule that was slightly bent (diacetylene) lost a bending
  mode, which made the ZPE too low. Atoms up to 0.05 A off the axis (was
  0.01) now count as linear. Repeat frequencies of linear molecules that
  list 3N-6 instead of 3N-5 modes.

### Fixed

- Molecules loaded from XYZ without chemistry checks (any with palladium)
  can be calculated; Run stopped with "Failed to read molecule". Such a file
  gives no charge or spin, so Run shows the values and asks first.
- AIMNet2-rxn is offered for H, C, N and O only, the elements it supports.
- Loading results while a mode was playing put the old geometry back.
- Save results asks before it replaces an existing `<name>.json`.

## 0.2.0 — 2026-12-18

- Dialog layout follows the Tblite Calculator: settings in a scrolling
  left column (the wheel scrolls it instead of changing the field under
  the mouse), summary and tabs on the right; long summary values wrap.
- Save plot: the optimisation graph and the IR spectrum as PNG, SVG or
  CSV. Save GIF: the selected mode's animation, with FPS / transparent
  background / high-quality options; arrow scale setting.
- Save results writes a text report (`.txt`) and the run as JSON
  (`.json`, no custom extension); Load results shows a saved run again,
  molecule included. Optimisation records Fmax per step.

## 0.1.3 — 2026-12-16

- Fixed frequencies of nearly linear molecules losing a bending mode.
- Impossible charge / multiplicity pairs are refused before the
  calculation starts.
- Cancel during model loading now stops the run.
- Citation section asks for the AIMNet2 paper along with this
  plugin's DOI.

## 0.1.2 — 2026-12-16

- Metadata release: added the Zenodo DOI badge to the README. No code or
  behaviour changes.

## 0.1.1 — 2026-12-16

- Metadata release: re-released so Zenodo archives the plugin and issues a
  DOI. No code or behaviour changes.

## 0.1.0 — 2026-12-16

- New results view, the same in the AIMNet2, OrbMol and Tblite Calculators:
  a summary panel with the energy on top, the other values in a labelled
  grid, warnings highlighted, and a Copy button.
- Optimization tab: a live graph of the energy (relative to the latest
  step) and the largest force (log scale, with the threshold) per step,
  above the step table.
- Vibrations tab (was Frequencies): selecting a mode shows its displacement
  arrows in the 3D view, and Play animates it; the editor's coordinates are
  put back when it stops, when a new run starts and when the dialog closes.
  Modes are animated only on the molecule and geometry they were computed
  for.
- Stick spectrum of the modes with approximate IR intensities from AIMNet2's atomic charges (point-charge dipole derivatives; a qualitative guide). Click a stick to select its mode.

## 0.0.1 — 2026-12-16

- First release: AIMNet2 machine-learning potential calculations for the
  molecule in the editor, through AIMNet2's ASE calculator.
- Single point, geometry optimization (LBFGS / BFGS / FIRE), harmonic
  frequencies with the analytic Hessian, and optimization followed by
  frequencies.
- All released AIMNet2 models (ωB97M-D3, NSE, 2025, B97-3c, rxn, Pd), any of
  the four ensemble members or their average, on CPU or CUDA.
- Charge and multiplicity from the molecule or set by hand; open-shell runs
  move to AIMNet2-NSE automatically, and models that cannot handle the
  charge, spin or elements refuse the run before it starts.
