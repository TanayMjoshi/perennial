"""Tests of the toolkit itself. Standard library and NumPy only."""
import json
import os
import pickle
import random

import pytest

np = pytest.importorskip("numpy")

import perennial as rt
from perennial import CheckpointedTrainer, run_sweep, save_atomic


class Killed(BaseException):
    """Stands in for the machine disappearing in the middle of an epoch."""


def noisy_epoch(crash_at=None):
    """An epoch that uses both random generators, so a wrong restore shows."""
    def one_epoch(epoch, state):
        if crash_at is not None and epoch == crash_at:
            raise Killed()
        state["w"] = state["w"] + np.random.standard_normal(4) * 0.1 + random.random()
        state["history"].append(float(state["w"].sum()))
        return {"sum": state["history"][-1]}
    return one_epoch


def fresh_state():
    return {"w": np.zeros(4), "history": []}


def seed_all(seed=0):
    random.seed(seed)
    np.random.seed(seed)


def trainer(work_dir, **kw):
    kw.setdefault("max_epochs", 10)
    kw.setdefault("verbose", False)
    return CheckpointedTrainer(work_dir=work_dir, **kw)


# ------------------------------------------------------------------ resume
@pytest.mark.parametrize("crash_at", [1, 4, 9])
def test_killed_run_resumes_to_the_identical_state(tmp_path, crash_at):
    seed_all()
    ref = fresh_state()
    ref_results = trainer(tmp_path / "a").fit(ref, noisy_epoch())

    seed_all()
    with pytest.raises(Killed):
        trainer(tmp_path / "b").fit(fresh_state(), noisy_epoch(crash_at))
    assert not (tmp_path / "b" / "results.json").exists()

    seed_all(999)                      # a new process would not share the generators
    state = fresh_state()
    results = trainer(tmp_path / "b").fit(state, noisy_epoch())

    assert np.array_equal(state["w"], ref["w"])
    assert state["history"] == ref["history"]
    assert results == ref_results
    assert ((tmp_path / "b" / "results.json").read_bytes()
            == (tmp_path / "a" / "results.json").read_bytes())


def test_finished_run_is_skipped(tmp_path):
    calls = []
    t = trainer(tmp_path, max_epochs=3)
    first = t.fit({}, lambda e, s: calls.append(e) or {"e": e})
    again = trainer(tmp_path, max_epochs=3).fit({}, lambda e, s: calls.append(e))
    assert calls == [0, 1, 2]
    assert again == first == {"epochs": 3, "metrics": {"e": 2}, "stopped_early": False}
    assert t.is_complete()


def test_old_checkpoint_without_new_keys_still_resumes(tmp_path):
    # a checkpoint as version 0.1 wrote it: no "stopped" key
    seed_all()
    payload = {"epochs_done": 2, "state": {"n": 2}, "metrics": {"n": 2},
               "rng": rt.capture_rng()}
    save_atomic(tmp_path / "checkpoint.pt", payload)
    state = {}

    def one_epoch(epoch, state):
        state["n"] += 1
        return {"n": state["n"]}

    results = trainer(tmp_path, max_epochs=5).fit(state, one_epoch)
    assert state["n"] == 5 and results["epochs"] == 5


# ------------------------------------------------------------------ atomic write
def test_failed_write_keeps_the_previous_file(tmp_path):
    path = tmp_path / "checkpoint.pt"
    save_atomic(path, {"good": 1})

    def broken(obj, fh):
        fh.write(b"half a file")
        raise Killed()

    with pytest.raises(Killed):
        save_atomic(path, {"good": 2}, save_fn=broken)
    with open(path, "rb") as fh:
        assert pickle.load(fh) == {"good": 1}


# ------------------------------------------------------------------ on_resume
def test_on_resume_runs_once_after_a_load_and_never_on_a_fresh_run(tmp_path):
    seen = []
    seed_all()
    with pytest.raises(Killed):
        trainer(tmp_path).fit(fresh_state(), noisy_epoch(3),
                              on_resume=lambda s: seen.append("fresh run"))
    assert seen == []

    state = fresh_state()
    trainer(tmp_path).fit(state, noisy_epoch(),
                          on_resume=lambda s: seen.append(len(s["history"])))
    assert seen == [3]                 # called once, with the saved state


def test_on_resume_cannot_disturb_the_random_generators(tmp_path):
    seed_all()
    ref = fresh_state()
    trainer(tmp_path / "a").fit(ref, noisy_epoch())

    seed_all()
    with pytest.raises(Killed):
        trainer(tmp_path / "b").fit(fresh_state(), noisy_epoch(5))
    state = fresh_state()
    trainer(tmp_path / "b").fit(
        state, noisy_epoch(),
        on_resume=lambda s: (np.random.standard_normal(100), random.random()))
    assert np.array_equal(state["w"], ref["w"])


# ------------------------------------------------------------------ on_finish
def test_on_finish_runs_before_the_done_marker_and_adds_to_the_metrics(tmp_path):
    seen = {}

    def on_finish(state):
        seen["marker_existed"] = (tmp_path / "results.json").exists()
        seen["checkpoint_existed"] = (tmp_path / "checkpoint.pt").exists()
        save_atomic(tmp_path / "final.pkl", state["w"])
        return {"final_sum": float(state["w"].sum())}

    seed_all()
    state = fresh_state()
    results = trainer(tmp_path).fit(state, noisy_epoch(), on_finish=on_finish)
    assert seen == {"marker_existed": False, "checkpoint_existed": True}
    assert results["metrics"]["final_sum"] == float(state["w"].sum())
    assert "sum" in results["metrics"]                     # epoch metrics are kept
    assert json.loads((tmp_path / "results.json").read_text()) == results


def test_kill_inside_on_finish_repeats_only_on_finish(tmp_path):
    epochs = []

    def one_epoch(epoch, state):
        epochs.append(epoch)
        state["n"] = epoch + 1
        return {"n": state["n"]}

    def dies(state):
        raise Killed()

    with pytest.raises(Killed):
        trainer(tmp_path, max_epochs=4).fit({}, one_epoch, on_finish=dies)
    assert not (tmp_path / "results.json").exists()

    order = []
    state = {}
    results = trainer(tmp_path, max_epochs=4).fit(
        state, one_epoch,
        on_resume=lambda s: order.append("resume"),
        on_finish=lambda s: order.append("finish") or {"n_final": s["n"]})
    assert epochs == [0, 1, 2, 3]      # no epoch ran twice
    assert order == ["resume", "finish"]
    assert results == {"epochs": 4, "metrics": {"n": 4, "n_final": 4},
                       "stopped_early": False}


# ------------------------------------------------------------------ early stopping
def test_request_stop_ends_the_run_after_the_current_epoch(tmp_path):
    t = trainer(tmp_path, max_epochs=50)
    epochs = []

    def one_epoch(epoch, state):
        epochs.append(epoch)
        if epoch == 6:
            t.request_stop()
        return {"epoch": epoch}

    results = t.fit({}, one_epoch)
    assert epochs == list(range(7))
    assert results == {"epochs": 7, "metrics": {"epoch": 6}, "stopped_early": True}
    assert t.is_complete()


def test_stopped_run_killed_before_the_marker_does_not_train_again(tmp_path):
    t = trainer(tmp_path, max_epochs=50, save_every=10)   # stop falls between saves
    epochs = []

    def one_epoch(epoch, state):
        epochs.append(epoch)
        state["n"] = epoch + 1
        if epoch == 6:
            t.request_stop()
        return {"n": state["n"]}

    def dies(state):
        raise Killed()

    with pytest.raises(Killed):
        t.fit({}, one_epoch, on_finish=dies)

    state = {}
    results = trainer(tmp_path, max_epochs=50, save_every=10).fit(state, one_epoch)
    assert epochs == list(range(7))    # nothing ran after the restart
    assert state == {"n": 7}
    assert results == {"epochs": 7, "metrics": {"n": 7}, "stopped_early": True}


# ------------------------------------------------------------------ cadence
def saved_epochs(tmp_path, monkeypatch, minutes_per_epoch=None, **kw):
    """Run 10 epochs and report after which epochs a checkpoint was written."""
    now = [0.0]
    monkeypatch.setattr(rt, "_clock", lambda: now[0])
    saves = []
    real = rt.save_atomic

    def spy(path, obj, save_fn=None):
        if os.path.basename(str(path)) == "checkpoint.pt":
            saves.append(obj["epochs_done"])
        return real(path, obj, save_fn)

    monkeypatch.setattr(rt, "save_atomic", spy)

    def one_epoch(epoch, state):
        if minutes_per_epoch:
            now[0] += minutes_per_epoch * 60.0
        return {}

    trainer(tmp_path, **kw).fit({}, one_epoch)
    return saves


def test_default_cadence_saves_every_epoch(tmp_path, monkeypatch):
    assert saved_epochs(tmp_path, monkeypatch) == list(range(1, 11))


def test_epoch_cadence_also_saves_the_last_epoch(tmp_path, monkeypatch):
    assert saved_epochs(tmp_path, monkeypatch, save_every=4) == [4, 8, 10]


def test_time_cadence_saves_by_the_clock_and_at_the_end(tmp_path, monkeypatch):
    # 2 minutes per epoch, a checkpoint at most every 5 minutes
    saves = saved_epochs(tmp_path, monkeypatch, minutes_per_epoch=2,
                         save_every_minutes=5)
    assert saves == [3, 6, 9, 10]


def test_time_cadence_with_long_epochs_saves_every_epoch(tmp_path, monkeypatch):
    saves = saved_epochs(tmp_path, monkeypatch, minutes_per_epoch=30,
                         save_every_minutes=10)
    assert saves == list(range(1, 11))


def test_time_cadence_resumes_to_the_identical_state(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(rt, "_clock", lambda: now[0])

    def timed(inner):
        def one_epoch(epoch, state):
            now[0] += 120.0
            return inner(epoch, state)
        return one_epoch

    seed_all()
    ref = fresh_state()
    trainer(tmp_path / "a", save_every_minutes=5).fit(ref, timed(noisy_epoch()))

    seed_all()
    with pytest.raises(Killed):       # last checkpoint is after epoch 6, the kill is in epoch 8
        trainer(tmp_path / "b", save_every_minutes=5).fit(fresh_state(),
                                                          timed(noisy_epoch(7)))
    seed_all(999)
    state = fresh_state()
    trainer(tmp_path / "b", save_every_minutes=5).fit(state, timed(noisy_epoch()))
    assert np.array_equal(state["w"], ref["w"])
    assert state["history"] == ref["history"]


def test_both_cadences_together_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        trainer(tmp_path, save_every=5, save_every_minutes=10)
    with pytest.raises(ValueError):
        trainer(tmp_path, save_every_minutes=0)


# ------------------------------------------------------------------ sweep
def test_sweep_skips_finished_runs_and_resumes_the_interrupted_one(tmp_path):
    trained = []

    def run_fn(crash):
        def run(run_dir, cfg):
            def one_epoch(epoch, state):
                if crash and cfg["lr"] == 0.2 and epoch == 2:
                    raise Killed()
                trained.append((cfg["lr"], epoch))
                return {"lr": cfg["lr"]}
            return trainer(run_dir, max_epochs=3).fit({}, one_epoch)
        return run

    runs = {"a": {"lr": 0.1}, "b": {"lr": 0.2}, "c": {"lr": 0.3}}
    with pytest.raises(Killed):
        run_sweep(runs, run_fn(crash=True), root=tmp_path)
    out = run_sweep(runs, run_fn(crash=False), root=tmp_path)

    assert sorted(out) == ["a", "b", "c"]
    assert len(trained) == len(set(trained)) == 9      # every epoch of every run once


# ------------------------------------------------------------------ the old import name
def test_old_import_name_still_works(tmp_path, monkeypatch):
    """Code and articles written before 0.3.0 import ``resumable_trainer``."""
    import resumable_trainer
    from resumable_trainer import CheckpointedTrainer as OldTrainer
    from resumable_trainer import capture_rng, load_json, restore_rng  # noqa: F401
    from resumable_trainer import run_sweep as old_sweep, save_atomic as old_save

    assert resumable_trainer is rt, "one module under two names, not a copy"
    assert OldTrainer is CheckpointedTrainer and old_sweep is run_sweep and old_save is save_atomic
    assert resumable_trainer.__version__ == rt.__version__

    # what a test replaces under the old name is seen by the code, and the other way round
    monkeypatch.setattr(resumable_trainer, "_clock", lambda: 123.0)
    assert rt._clock() == 123.0

    state = fresh_state()
    OldTrainer(tmp_path, max_epochs=3).fit(state, noisy_epoch())
    assert len(state["history"]) == 3 and (tmp_path / "results.json").exists()


def test_old_import_name_works_in_a_new_process(tmp_path):
    """The way an old script meets it: nothing imported before, old name first."""
    import subprocess
    import sys
    code = ("from resumable_trainer import CheckpointedTrainer\n"
            "import resumable_trainer, perennial\n"
            "assert resumable_trainer is perennial\n"
            "CheckpointedTrainer(%r, max_epochs=2).fit({}, lambda epoch, state: {'e': epoch})\n" % str(tmp_path))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "results.json").exists()
