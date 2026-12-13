---
name: resumable-training
description: Makes long training or inference jobs survive a machine that can vanish (Google Colab, Kaggle, spot or preemptible instances, clusters with time limits). Use when writing, reviewing or debugging a training loop, a hyperparameter sweep or a long batch inference job that will run on such a machine, or when the user mentions Colab disconnects, lost runs, checkpoints, resuming or reclaimed instances. Applies five rules (whole-state checkpoint, atomic writes, done marker written last, state on durable storage, resume means continue) with a small Python toolkit that has no dependencies, and requires a kill-and-resume test before the job is called done.
license: MIT
compatibility: Python 3.9 or newer. The toolkit uses the standard library only. The PyTorch template needs torch.
metadata:
  author: Tanay Joshi
  version: "0.3.0"
---

# Resumable training on machines that can vanish

A Colab disconnect, a Kaggle time limit or a reclaimed spot instance must cost
seconds, not hours. The job is correct when this holds: **kill it at any
moment, run the same command again, and the final result is the same as if
nothing had happened.**

Use this skill for any job that runs longer than a few minutes on a machine
the user does not control: training, sweeps over many configurations, long
inference or scoring. Do not use it for jobs of a minute or two; starting
those again is cheaper.

## Files in this skill

| File | Holds | Write its code block to |
|---|---|---|
| `references/toolkit.md` | The toolkit (Perennial). One file, standard library only. | `perennial.py` |
| `references/crash-test.md` | Kills the job, restarts it, compares with an uninterrupted run. | `crash_test.py` |
| `references/train-template.md` | A complete PyTorch job built on the toolkit. Start from this. | `train.py` |
| `references/colab-notebook.md` | The cells of a Colab notebook: mount Drive, crash test, long run. | notebook cells |

All paths in this file are relative to the folder of this skill. This edition
of the skill holds its code as text: each reference file has one code block
(the notebook file has one per cell). Write the block, complete and unchanged,
to a file in the project of the user (toolkit and crash test next to the job
script), so that the user can run everything again without the skill.

## Steps

1. **Get the toolkit into the job.** Write the code block of
   `references/toolkit.md` to `perennial.py` next to the job script
   (works without network, fixed version).
   Then `from perennial import CheckpointedTrainer, run_sweep, save_atomic`.
2. **Write the job from `references/train-template.md`.** Keep its structure and
   replace the parts marked REPLACE. The output folder comes from the command
   line (`--out`), never from a constant in the code.
3. **Go through the checklist below**, line by line, against the code.
4. **Point `--out` at durable storage** for the platform (table below).
5. **Run the crash test** and show the user its last line. Without a pass the
   job is not done.
6. **Tell the user what to do after a disconnect:** run the same command (or
   all notebook cells) again. Nothing else. Also tell them the Google Drive
   caveat if state is on Drive.

## Checklist: the five ideas

- [ ] **1. The whole state is checkpointed, not only the weights.** `state` is
  one plain dict that holds everything the next epoch needs: model weights,
  optimiser state, learning-rate schedule, best weights so far, early-stopping
  counter, loss history, accumulated run time. The toolkit adds the epoch
  counter and the random generators (Python, NumPy, PyTorch CPU and GPU). At
  the end of every epoch the live objects are written back into `state`
  (`state["model"] = model.state_dict()` and so on).
- [ ] **2. Every write is atomic.** The checkpoint is written by the toolkit
  (temporary file, then `os.replace`). Every other output file of the job goes
  through `save_atomic(path, obj, save_fn)` too. No plain `torch.save(obj, path)`
  or `open(path, "w")` on the durable folder.
- [ ] **3. The done marker is written last.** `results.json` appears only when
  the run is complete, and a run that has it is skipped. Final outputs (scores,
  best weights, plots) are written in `on_finish`, which runs before the marker.
  So `results.json` exists only if everything else exists.
- [ ] **4. State lives where it outlives the machine.** `work_dir` is on
  durable storage (table below). Data sets and caches may stay on the fast
  local disk, because they can be fetched again.
- [ ] **5. Resume means continue.** The same command continues from the last
  checkpoint. `on_resume` loads `state` back into model, optimiser and
  scheduler. There is no `--resume` flag, no manual step, and nothing restarts
  from epoch 1.

## The toolkit in one screen

```python
trainer = CheckpointedTrainer(
    work_dir=out,                 # durable folder of this run
    max_epochs=100,
    save_every=1,                 # checkpoint every N epochs, or instead:
    # save_every_minutes=10,      # checkpoint by the clock (large files, Drive)
    save_fn=torch.save,           # optional, default is pickle
    load_fn=lambda fh: torch.load(fh, map_location=device, weights_only=False),
)

def one_epoch(epoch, state):      # one unit of work, changes `state` in place
    ...
    if no_improvement_for_too_long:
        trainer.request_stop()    # early stopping: this epoch is the last one
    return {"loss": loss}         # small dict of metrics

def on_resume(state):             # only after a checkpoint was loaded
    model.load_state_dict(state["model"])

def on_finish(state):             # after the last epoch, before results.json
    save_atomic(out / "scores.npz", arrays, save_npz)
    return {"best_val": state["best_val"]}      # merged into the final metrics

results = trainer.fit(state, one_epoch, on_resume=on_resume, on_finish=on_finish)
# results == {"epochs": <epochs run>, "metrics": {...}, "stopped_early": bool}
```

- **Sweeps:** `run_sweep({name: config, ...}, run_fn, root)` calls
  `run_fn(root / name, config)` for every run without a `results.json`.
  Finished runs are skipped, the interrupted one resumes. Put the runs that
  give a usable partial result first. There is no lock: never let two machines
  work on the same folder at the same time.
- **Inference and scoring jobs:** one "epoch" is one chunk of the input.
  `max_epochs` is the number of chunks, and `state` holds the results so far.
- **Long epochs:** a checkpoint can only be written between two calls of the
  epoch function. If one call takes longer than the user can afford to lose,
  make the unit smaller (one call = N steps) and keep the position in `state`.
- **`weights_only=False`** is needed in `torch.load` because the checkpoint
  holds random-generator state. Only load checkpoints that the job itself wrote.

## Where state goes on each platform

| Platform | Lost when the machine goes | Durable place for `work_dir` |
|---|---|---|
| Google Colab | `/content` | `/content/drive/MyDrive/<project>/<run>` after `drive.mount("/content/drive")` |
| Kaggle | everything, unless saved | `/kaggle/working/<run>` with the session option Persistence set to "Files only" before the session ends; or save a version and attach its output as input to the next session, then copy the run folder from the read-only `/kaggle/input/...` to `/kaggle/working` before starting |
| Spot or preemptible instance | the boot disk and local SSD, if they are deleted with the instance | a persistent volume that is kept on termination, or a network file system |
| Cluster with a time limit | local scratch on the node | the project or shared file system; submit the same command again |

- **Object storage (S3, GCS, Azure Blob) mounted as a folder** has no atomic
  rename. Keep `work_dir` on a real disk and copy finished files to the bucket
  under their final name (an upload replaces an object in one step). On start,
  copy the run folder from the bucket first.
- **Kaggle persistence is best effort.** For runs that matter, also copy the
  run folder to a Kaggle data set or a bucket from time to time.

### Google Drive caveats (tell the user)

- **The bin fills up.** Every checkpoint replaces the previous one, and Drive
  may keep the replaced files in its bin for up to 30 days. Files in the bin
  count towards the storage quota. With large checkpoints, Drive can report
  that it is full although the folder is small. Remedy: empty the bin in
  Google Drive on the web. Prevention: keep the checkpoint small (no data, no
  per-sample outputs that can be recomputed) and use `save_every_minutes`
  (for example 10) instead of a checkpoint every epoch.
- **Writes reach Drive with a delay.** End the notebook with
  `drive.flush_and_unmount()` so that the last files are really uploaded.
- Drive is slow for many small files. Read training data from `/content`.

## The crash test (required)

Add this to the job script (the template has it):

```python
CRASH_AT = int(os.environ.get("CRASH_AT", "0"))     # crash test only
...
def one_epoch(epoch, state):
    if CRASH_AT and epoch == CRASH_AT:
        os._exit(1)               # dies at once, like a reclaimed machine
```

Then write the code block of `references/crash-test.md` to `crash_test.py`
and run the test with small settings (a few epochs, a slice of the data, a
local folder, the CPU). It should take seconds:

```bash
python crash_test.py --crash-at 3 -- python train.py --epochs 6 --out {out}
```

It runs the job once to the end, once killed before epoch 4 and restarted, and
compares all output files. `PASS` means the resumed run is identical. Keys of
`results.json` that may differ (run time, date, host) are named with
`--ignore seconds --ignore finished`.

If it fails, the usual causes are:

- something the next epoch needs is not in `state` (scheduler, patience
  counter, a running average, a private `torch.Generator`);
- `on_resume` is missing or does not load every live object;
- "best weights" were stored as `model.state_dict()` without `.clone()`, so
  they changed with the live model;
- outputs are written inside the last epoch instead of in `on_finish`;
- the code seeds a generator again after `fit` has restored it;
- GPU operations that are not deterministic. Run the test on the CPU; two GPU
  runs can differ in the last digits even without a kill.

If you cannot run the test yourself (no Python environment, no data), say so
plainly and give the user the exact command. Do not report the job as
resumable without a pass.

In Colab, the cells in `references/colab-notebook.md` run the same test
before the long run starts.

## Mistakes seen in real use

- Catching exceptions around the epoch to "keep going". Let the job die; the
  restart is the recovery.
- A `--resume` flag or a "set this to True after a disconnect" cell. The
  restart must be the same command.
- Checkpointing only when the validation loss improves. The checkpoint is for
  resuming; the best weights are one entry inside it.
- Measuring run time with one timer around the whole job. Add up the seconds
  per epoch in `state`.
- Padding an early-stopped run with empty epochs up to `max_epochs`. Call
  `trainer.request_stop()`.
- Changing settings between the start and the restart. Write the settings to
  a file in the run folder on the first start and compare on every later start.
