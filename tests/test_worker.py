"""Worker logic, run synchronously (QThread.run in the test thread) so the
branches are visible to coverage."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from ase.calculators.emt import EMT

from aimnet2_calculator import core
from aimnet2_calculator.worker import CalculationWorker

H2O = ([8, 1, 1], [[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]])


def _settings(**kw):
    s = dict(mode="singlepoint", model="aimnet2", device="cpu", charge=0,
             multiplicity=1, optimizer="LBFGS", fmax=0.05, max_steps=200,
             backend_options={"member": 1})
    s.update(kw)
    return s


def _run(settings, qapp, monkeypatch, calc_factory=EMT):
    seen = {}

    def fake(key, **kw):
        seen.update(key=key, **kw)
        return calc_factory()

    monkeypatch.setattr(core, "make_calculator", fake)
    w = CalculationWorker(*H2O, settings)
    out = {"results": [], "failed": [], "steps": [], "log": []}
    w.result_ready.connect(out["results"].append)
    w.failed.connect(out["failed"].append)
    w.step_update.connect(lambda *a: out["steps"].append(a))
    w.log_message.connect(out["log"].append)
    w.run()
    out["seen"] = seen
    out["worker"] = w
    return out


@pytest.mark.parametrize("mode", ["singlepoint", "optimization", "frequencies", "opt_freq"])
def test_modes(qapp, monkeypatch, mode):
    out = _run(_settings(mode=mode), qapp, monkeypatch)
    assert not out["failed"], out["failed"]
    r = out["results"][0]
    assert r["model"] == "aimnet2" and r["backend_options"] == {"member": 1}
    assert out["seen"]["member"] == 1
    if mode in ("optimization", "opt_freq"):
        assert out["steps"] and "converged" in r
    if mode in ("frequencies", "opt_freq"):
        assert len(r["frequencies_cm1"]) == 3
        assert r["mode"] == mode


def test_unknown_mode(qapp, monkeypatch):
    out = _run(_settings(mode="md"), qapp, monkeypatch)
    assert "Unknown mode" in out["failed"][0]


def test_import_error_gives_install_hint(qapp, monkeypatch):
    def missing():
        raise ImportError("No module named 'torch'")

    out = _run(_settings(), qapp, monkeypatch, missing)
    assert core.INSTALL_HINT in out["failed"][0]


def test_cancel_before_frequencies(qapp, monkeypatch):
    holder = {}

    class CancelAfterOpt(EMT):
        pass

    def on_result_cancel():
        calc = CancelAfterOpt()
        return calc

    monkeypatch.setattr(core, "run_optimization",
                        lambda *a, **k: (holder["w"].cancel(), {
                            "converged": True, "steps": 1, "energies_ev": [0.0],
                            "optimizer": "LBFGS", "fmax_threshold": 0.05,
                            "positions": H2O[1]})[1])
    monkeypatch.setattr(core, "make_calculator", lambda key, **kw: on_result_cancel())
    w = CalculationWorker(*H2O, _settings(mode="opt_freq"))
    holder["w"] = w
    failed = []
    w.failed.connect(failed.append)
    w.run()
    assert failed == ["Cancelled by user."]


def test_unexpected_error_is_reported(qapp, monkeypatch):
    def boom():
        raise RuntimeError("model exploded")

    out = _run(_settings(), qapp, monkeypatch, boom)
    assert out["failed"] == ["model exploded"]


@pytest.mark.parametrize("mode", ["singlepoint", "optimization", "frequencies", "opt_freq"])
def test_cancel_during_model_load_is_honoured(qapp, monkeypatch, mode):
    """Regression: Cancel pressed while the model was loading (or
    downloading) was ignored, and a single point still reported a result."""
    holder = {}

    def loading_then_cancelled():
        holder["worker"].cancel()
        return EMT()

    def fake(key, **kw):
        return loading_then_cancelled()

    monkeypatch.setattr(core, "make_calculator", fake)
    w = CalculationWorker(*H2O, _settings(mode=mode))
    holder["worker"] = w
    results, failed = [], []
    w.result_ready.connect(results.append)
    w.failed.connect(failed.append)
    w.run()
    assert results == []
    assert failed == ["Cancelled by user."]
