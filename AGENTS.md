# Long jobs on machines that can vanish

Instructions for AI coding assistants. Copy this file (or this section) into
the instructions file of your own project: `AGENTS.md`, `CLAUDE.md`,
`.cursorrules`, `.github/copilot-instructions.md` or the system prompt.

Apply these rules whenever you write or change a training loop, a sweep or a
long inference job that will run on Google Colab, Kaggle, a spot or
preemptible instance, or a cluster with a time limit.

**Goal:** kill the job at any moment, run the same command again, and the
final result is the same as if nothing had happened.

## Toolkit

One Python file, standard library only:

```bash
pip install "git+https://github.com/TanayMjoshi/perennial"
```

or copy `src/perennial.py` from that repository next to the job script.

```python
from perennial import CheckpointedTrainer, run_sweep, save_atomic

trainer = CheckpointedTrainer(work_dir=out, max_epochs=100,
                              save_fn=torch.save,
                              load_fn=lambda fh: torch.load(fh, weights_only=False))

def one_epoch(epoch, state):          # one unit of work, changes `state` in place
    ...
    state["model"] = model.state_dict()
    state["optimizer"] = optimizer.state_dict()
    return {"loss": loss}

def on_resume(state):                 # only after a checkpoint was loaded
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])

def on_finish(state):                 # after the last epoch, before results.json
    save_atomic(out / "best_model.pt", state["best_model"], torch.save)

trainer.fit(state, one_epoch, on_resume=on_resume, on_finish=on_finish)
```

Also available: `trainer.request_stop()` inside the epoch function for early
stopping, `save_every_minutes=10` for checkpoints by the clock, and
`run_sweep(runs, run_fn, root)` for many runs. A complete PyTorch job is in
`skills/resumable-training/assets/train_template.py`.

## Checklist

1. **Whole state.** One plain dict `state` holds everything the next epoch
   needs: weights, optimiser, learning-rate schedule, best weights (cloned),
   early-stopping counter, loss history. The toolkit adds the epoch counter
   and the random generators.
2. **Atomic writes.** Every file on the durable folder is written with
   `save_atomic` (temporary file, then rename). No plain `torch.save(obj, path)`.
3. **Done marker last.** `results.json` is written only when the run is
   complete. Final outputs are written in `on_finish`, before the marker.
4. **Durable storage.** The output folder comes from the command line and
   points at storage that outlives the machine:
   - Colab: `/content/drive/MyDrive/<project>/<run>` (not `/content`);
   - Kaggle: `/kaggle/working/<run>` with Persistence set to "Files only", or
     the output of a saved version attached to the next session;
   - spot instance: a persistent volume or network file system (not the boot
     disk; not a bucket mounted as a folder, because its rename is not atomic);
   - cluster: the shared file system (not local scratch).
5. **Resume means continue.** The same command continues from the last
   checkpoint. No `--resume` flag and no manual step.

## Before you call the job done: the crash test

The job script reads `CRASH_AT` and dies without clean-up:

```python
CRASH_AT = int(os.environ.get("CRASH_AT", "0"))
...
    if CRASH_AT and epoch == CRASH_AT:
        os._exit(1)
```

Run with small settings on a local folder and the CPU:

```bash
python skills/resumable-training/scripts/crash_test.py --crash-at 3 -- python train.py --epochs 6 --out {out}
```

`PASS` means the killed and restarted run gives the same files as an
uninterrupted run. If you cannot run it, say so and give the user the command.
Do not report the job as resumable without a pass.

## Google Drive caveat (tell the user)

Every checkpoint replaces the previous one, and Drive may keep the replaced
files in its bin, which counts towards the storage quota. Keep checkpoints
small, use `save_every_minutes`, and empty the bin if Drive reports that it is
full. End a Colab notebook with `drive.flush_and_unmount()`.
