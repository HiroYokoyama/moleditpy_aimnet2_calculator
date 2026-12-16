"""Dialog for the AIMNet2 Calculator plugin.

Layout follows the Tblite Calculator (settings / results / status) and
the optimisation flow follows the xTB Optimizer (live step table, Cancel,
coordinates written back with an undo checkpoint).  Everything that does
not name the backend is shared line for line with the OrbMol Calculator.
"""

from __future__ import annotations

import logging
import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
)

from . import core
from .plots import ConvergencePlot
from .summary import SummaryPanel, SummaryRow
from .vibrations import VibrationPanel
from .worker import CalculationWorker

logger = logging.getLogger(__name__)

PLUGIN_NAME = "AIMNet2 Calculator"

MODE_LABELS = (
    ("singlepoint", "Single point (energy, forces, charges)"),
    ("optimization", "Geometry optimization"),
    ("frequencies", "Frequencies (at current geometry)"),
    ("opt_freq", "Optimization + frequencies"),
)


class CalculatorDialog(QDialog):
    """Settings + results dialog."""

    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.setWindowTitle(PLUGIN_NAME)
        self.setMinimumSize(600, 720)
        self.resize(720, 900)
        self._worker: CalculationWorker | None = None
        self._symbols: list[str] = []
        self._run_mol = None
        self._build_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(8)

        grp = QGroupBox("Settings")
        form = QFormLayout(grp)

        self.combo_mode = QComboBox()
        for key, label in MODE_LABELS:
            self.combo_mode.addItem(label, key)
        self.combo_mode.currentIndexChanged.connect(self._update_enabled)
        form.addRow("Task:", self.combo_mode)

        self.combo_model = QComboBox()
        for spec in core.MODELS:
            self.combo_model.addItem(spec.label, spec.key)
            self.combo_model.setItemData(
                self.combo_model.count() - 1, spec.note, Qt.ItemDataRole.ToolTipRole
            )
        self.combo_model.setCurrentIndex(
            max(0, self.combo_model.findData(core.DEFAULT_MODEL))
        )
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
        form.addRow("Model:", self.combo_model)
        self.lbl_model_note = QLabel()
        self.lbl_model_note.setWordWrap(True)
        form.addRow("", self.lbl_model_note)

        # Backend-specific choices (declared in core.BACKEND_OPTIONS).
        self.backend_combos: dict[str, QComboBox] = {}
        for name, label, choices, tip in core.BACKEND_OPTIONS:
            combo = QComboBox()
            for text, value in choices:
                combo.addItem(text, value)
            combo.setToolTip(tip)
            self.backend_combos[name] = combo
            form.addRow(label, combo)

        self.combo_device = QComboBox()
        self.combo_device.addItems(list(core.DEVICES))
        self.combo_device.setToolTip("auto = CUDA when available, otherwise CPU.")
        form.addRow("Device:", self.combo_device)

        self.chk_auto_charge = QCheckBox("Read charge and spin from the molecule")
        self.chk_auto_charge.setChecked(True)
        self.chk_auto_charge.setToolTip(
            "Uses the RDKit formal charge and radical electrons. Uncheck to "
            "set them by hand, e.g. for a triplet."
        )
        self.chk_auto_charge.toggled.connect(self._update_enabled)
        form.addRow("", self.chk_auto_charge)

        self.spin_charge = QSpinBox()
        self.spin_charge.setRange(-20, 20)
        form.addRow("Charge:", self.spin_charge)

        self.spin_multiplicity = QSpinBox()
        self.spin_multiplicity.setRange(1, 21)
        self.spin_multiplicity.setValue(1)
        self.spin_multiplicity.setToolTip(
            "Spin multiplicity 2S+1. 1 = closed shell, 2 = doublet, 3 = triplet."
        )
        form.addRow("Spin multiplicity:", self.spin_multiplicity)
        root.addWidget(grp)

        grp_opt = QGroupBox("Optimization")
        opt = QFormLayout(grp_opt)
        self.combo_optimizer = QComboBox()
        self.combo_optimizer.addItems(list(core.OPTIMIZERS))
        opt.addRow("Optimizer:", self.combo_optimizer)
        self.spin_fmax = QDoubleSpinBox()
        self.spin_fmax.setRange(1e-4, 10.0)
        self.spin_fmax.setDecimals(4)
        self.spin_fmax.setSingleStep(0.01)
        self.spin_fmax.setValue(0.01)
        self.spin_fmax.setToolTip("Convergence threshold on the largest atomic force (eV/A).")
        opt.addRow("Force threshold (eV/A):", self.spin_fmax)
        self.spin_maxsteps = QSpinBox()
        self.spin_maxsteps.setRange(1, 10000)
        self.spin_maxsteps.setValue(500)
        opt.addRow("Max steps:", self.spin_maxsteps)
        self.grp_opt = grp_opt
        root.addWidget(grp_opt)

        self.summary = SummaryPanel()
        root.addWidget(self.summary)

        self.tabs = QTabWidget()
        self.conv_plot = ConvergencePlot()
        self.tbl_steps = self._make_table(["Step", "Energy (eV)", "Fmax (eV/A)"])
        self.opt_tab = QSplitter(Qt.Orientation.Vertical)
        self.opt_tab.addWidget(self.conv_plot)
        self.opt_tab.addWidget(self.tbl_steps)
        self.opt_tab.setStretchFactor(0, 3)
        self.opt_tab.setStretchFactor(1, 1)
        self.tabs.addTab(self.opt_tab, "Optimization")
        self.tbl_atoms = self._make_table(["#", "Element", "Charge (e)", "|F| (eV/A)"])
        self.tabs.addTab(self.tbl_atoms, "Atoms")
        self.vibrations = VibrationPanel(self.context)
        self.tabs.addTab(self.vibrations, "Vibrations")
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumBlockCount(5000)
        self.tabs.addTab(self.log_text, "Log")
        root.addWidget(self.tabs)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        root.addWidget(self.progress_bar)

        self.lbl_status = QLabel("Ready.")
        root.addWidget(self.lbl_status)

        btn_row = QHBoxLayout()
        self.btn_run = QPushButton("Run")
        self.btn_run.setDefault(True)
        self.btn_run.clicked.connect(self._on_run)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_run)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addStretch()
        btn_row.addWidget(self.btn_close)
        root.addLayout(btn_row)

        self._on_model_changed()
        self._update_enabled()

    @staticmethod
    def _make_table(headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setStretchLastSection(True)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        return table

    # ------------------------------------------------------------------
    # Widget state
    # ------------------------------------------------------------------

    def _mode(self) -> str:
        return self.combo_mode.currentData()

    def _on_model_changed(self):
        spec = core.MODELS_BY_KEY.get(self.combo_model.currentData())
        self.lbl_model_note.setText(spec.note if spec else "")

    def _update_enabled(self):
        running = self._worker is not None
        manual = not self.chk_auto_charge.isChecked()
        for w in (self.combo_mode, self.combo_model, self.combo_device,
                  self.chk_auto_charge, *self.backend_combos.values()):
            w.setEnabled(not running)
        self.spin_charge.setEnabled(not running and manual)
        self.spin_multiplicity.setEnabled(not running and manual)
        self.grp_opt.setEnabled(
            not running and self._mode() in ("optimization", "opt_freq")
        )
        self.btn_run.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        self.progress_bar.setVisible(running)

    def _append_log(self, text: str):
        self.log_text.appendPlainText(text)

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------

    def collect_settings(self, mol) -> dict:
        """Charge / multiplicity / model checks; raises ValueError."""
        if self.chk_auto_charge.isChecked():
            try:
                charge, mult = core.derive_charge_and_multiplicity(mol)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not derive charge/multiplicity: %s", exc)
                charge, mult = 0, 1
            # Show what is used, so a wrong perception is visible.
            self.spin_charge.setValue(charge)
            self.spin_multiplicity.setValue(mult)
        else:
            charge = self.spin_charge.value()
            mult = self.spin_multiplicity.value()
        return {
            "mode": self._mode(),
            "model": self.combo_model.currentData(),
            "device": self.combo_device.currentText(),
            "charge": int(charge),
            "multiplicity": int(mult),
            "optimizer": self.combo_optimizer.currentText(),
            "fmax": float(self.spin_fmax.value()),
            "max_steps": int(self.spin_maxsteps.value()),
            "backend_options": {
                name: combo.currentData() for name, combo in self.backend_combos.items()
            },
        }

    def _on_run(self):
        if self._worker is not None:
            return
        # Put the editor's coordinates back before reading them.
        self.vibrations.stop()
        mol = self.context.current_mol
        try:
            numbers, positions = core.extract_numbers_positions(mol)
            settings = self.collect_settings(mol)
            model, notes = core.check_model(
                settings["model"], numbers, settings["charge"], settings["multiplicity"]
            )
        except ValueError as exc:
            QMessageBox.warning(self, PLUGIN_NAME, str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - a corrupt molecule must not crash the slot
            QMessageBox.critical(self, PLUGIN_NAME, f"Failed to read molecule: {exc}")
            return
        settings["model"] = model

        self._symbols = [core.element_symbol(z) for z in numbers]
        self._run_mol = mol
        for table in (self.tbl_steps, self.tbl_atoms):
            table.setRowCount(0)
        self.vibrations.clear()
        self.conv_plot.reset(settings["fmax"])
        self.summary.clear("Running...")
        self.log_text.clear()
        for note in notes:
            self._append_log(note)

        self._worker = CalculationWorker(numbers, positions, settings, parent=self)
        self._worker.log_message.connect(self._append_log)
        self._worker.step_update.connect(self._on_step_update)
        self._worker.result_ready.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._worker_stopped)
        self._update_enabled()
        self.lbl_status.setText("Running...")
        if settings["mode"] in ("optimization", "opt_freq"):
            self.tabs.setCurrentWidget(self.opt_tab)
        self._worker.start()

    def _on_cancel(self):
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self.lbl_status.setText("Cancelling...")
            self.btn_cancel.setEnabled(False)

    def _on_step_update(self, step: int, energy: float, fmax: float):
        row = self.tbl_steps.rowCount()
        self.tbl_steps.insertRow(row)
        self.tbl_steps.setItem(row, 0, QTableWidgetItem(str(step)))
        self.tbl_steps.setItem(row, 1, QTableWidgetItem(f"{energy:.6f}"))
        self.tbl_steps.setItem(row, 2, QTableWidgetItem(f"{fmax:.4f}"))
        self.tbl_steps.scrollToBottom()
        self.conv_plot.add_point(step, energy, fmax)
        self.lbl_status.setText(f"Step {step}  |  E = {energy:.6f} eV  |  Fmax = {fmax:.4f} eV/A")

    def _worker_stopped(self):
        self._worker = None
        self._update_enabled()

    def _on_failed(self, message: str):
        first = message.splitlines()[0] if message else ""
        self.lbl_status.setText(f"Stopped: {first}")
        self.summary.clear(f"Stopped: {first}" if first else "Stopped.",
                           "warn" if message == "Cancelled by user." else "bad")
        self._append_log(message)
        if message != "Cancelled by user.":
            QMessageBox.warning(self, PLUGIN_NAME, message)

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    @staticmethod
    def summary_rows(r: dict):
        """The headline and rows shown in the summary panel."""
        headline = SummaryRow(
            "Energy", f"{r['energy_ev']:.6f} eV",
            f"{r['energy_hartree']:.8f} Eh, {r['energy_kcal_mol']:.3f} kcal/mol")
        options = ", ".join(f"{k} {v}" for k, v in (r.get("backend_options") or {}).items())
        rows = [
            SummaryRow("Model", str(r.get("model")), options),
            SummaryRow("Charge / mult.", f"{r.get('charge', 0):+d} / {r.get('multiplicity', 1)}"),
            SummaryRow("Max force", f"{r['max_force_ev_per_angstrom']:.4f} eV/A"),
            SummaryRow("RMS force", f"{r['rms_force_ev_per_angstrom']:.4f} eV/A"),
        ]
        if r.get("dipole_magnitude_debye") is not None:
            rows.append(SummaryRow("Dipole", f"{r['dipole_magnitude_debye']:.3f} D",
                                   "from charges"))
        if "converged" in r:
            rows.append(SummaryRow(
                "Optimization",
                f"{'converged' if r['converged'] else 'NOT converged'} in {r['steps']} steps",
                str(r.get("optimizer") or ""), "good" if r["converged"] else "warn"))
        if "frequencies_cm1" in r:
            n_imag = r["n_imaginary"]
            rows.append(SummaryRow(
                "Frequencies", f"{len(r['frequencies_cm1'])} modes, {n_imag} imaginary",
                f"{r.get('hessian_method')} Hessian", "warn" if n_imag else "good"))
            rows.append(SummaryRow("ZPE", f"{r['zpe_kcal_mol']:.3f} kcal/mol"))
            if not r.get("stationary", True):
                rows.append(SummaryRow(
                    "Warning", "not a stationary point",
                    "forces > 0.05 eV/A; optimize first for meaningful frequencies", "bad"))
        return headline, rows

    def format_summary(self, r: dict) -> str:
        headline, rows = self.summary_rows(r)
        return "\n".join([headline.text()] + [row.text() for row in rows])

    def _on_result(self, r: dict):
        self.summary.set_result(*self.summary_rows(r))
        self._fill_atoms(r)
        applied = True
        if "converged" in r:
            applied = self._apply_positions(r["positions"])
        if "frequencies_cm1" in r:
            self.vibrations.set_modes(
                r["frequencies_cm1"], r.get("normal_modes") or [], r.get("positions"),
                self._run_mol, r.get("ir_intensities_km_mol"))
            self.tabs.setCurrentWidget(self.vibrations)
        if not applied:
            return
        if "converged" in r:
            msg = (f"Optimization {'converged' if r['converged'] else 'stopped (not converged)'}"
                   f" in {r['steps']} steps. Coordinates updated.")
            self.lbl_status.setText(msg)
            self.context.show_status_message(f"{PLUGIN_NAME}: {msg}", 5000)
        else:
            self.lbl_status.setText("Done.")

    def _fill_atoms(self, r: dict):
        forces = r.get("forces_ev_per_angstrom") or []
        charges = r.get("charges")
        self.tbl_atoms.setRowCount(len(forces))
        for i, f in enumerate(forces):
            sym = self._symbols[i] if i < len(self._symbols) else "?"
            q = f"{charges[i]:+.4f}" if charges else "-"
            self.tbl_atoms.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            self.tbl_atoms.setItem(i, 1, QTableWidgetItem(sym))
            self.tbl_atoms.setItem(i, 2, QTableWidgetItem(q))
            self.tbl_atoms.setItem(i, 3, QTableWidgetItem(f"{math.sqrt(sum(c * c for c in f)):.4f}"))

    def _apply_positions(self, new_positions) -> bool:
        """Write optimized coordinates back, as the xTB Optimizer does."""
        mol = self.context.current_mol
        # The run is asynchronous: if another molecule was loaded meanwhile,
        # SetAtomPosition would silently overwrite the wrong structure.
        if mol is None or mol is not self._run_mol or mol.GetNumAtoms() != len(new_positions):
            msg = ("The molecule changed while the calculation was running, so "
                   "the optimized coordinates were discarded.")
            self.lbl_status.setText(msg)
            self._append_log(msg)
            QMessageBox.warning(self, PLUGIN_NAME, msg)
            return False
        try:
            if any(len(p) != 3 or not all(math.isfinite(float(v)) for v in p)
                   for p in new_positions):
                raise ValueError("Optimizer returned invalid coordinates.")
            conf = mol.GetConformer()
            for i, (x, y, z) in enumerate(new_positions):
                conf.SetAtomPosition(i, (float(x), float(y), float(z)))
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            logger.exception("Failed to apply optimized coordinates")
            self.lbl_status.setText(f"Error applying coordinates: {exc}")
            return False
        self.context.current_mol = mol
        self.context.refresh_3d_view()
        self.context.push_undo_checkpoint()
        return True

    # ------------------------------------------------------------------
    # Lifecycle (same contract as the xTB Optimizer)
    # ------------------------------------------------------------------

    def _may_close(self) -> bool:
        if not (self._worker and self._worker.isRunning()):
            return True
        reply = QMessageBox.question(
            self, PLUGIN_NAME, "A calculation is still running. Cancel and close?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return False
        self._on_cancel()
        if not self._worker.wait(5000):
            self.lbl_status.setText("Cancelling; close again when the calculation stops.")
            return False
        return True

    def done(self, result: int):
        """Every close route (Close, Esc, window X) arrives here."""
        if not self._may_close():
            return
        self.vibrations.shutdown()
        self.context.register_window("main_panel", None)
        super().done(result)
