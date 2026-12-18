# Changelog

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
