# Changelog

## 0.1.0 — 2026-12-16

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
