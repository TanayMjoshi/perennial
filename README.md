# Perennial — Bulletproof training on ephemeral GPUs

> Resumable, deterministic training for Colab, Kaggle and spot instances — so a
> lost GPU costs **seconds, not hours**.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Tests](https://github.com/TanayMjoshi/perennial/actions/workflows/tests.yml/badge.svg)
![Dependencies](https://img.shields.io/badge/core-zero%20dependencies-brightgreen)
![License](https://img.shields.io/badge/license-MIT-black)

A small, runnable reference implementation of a pattern I use for every long
training run. The core toolkit has **no framework dependency** — it runs with
the standard library — and there's a PyTorch version that mirrors it one-to-one.

**▶ Interactive walkthrough:** https://perennial-ml.vercel.app

Ephemeral GPUs die without warning. A perennial survives a hard die-back and
returns intact from its roots; here the roots are a checkpoint on durable storage.

> **Renamed.** This project was called *Bulletproof training on ephemeral GPUs*
> and its module `resumable_trainer`. Old links to the repository redirect
> here, and `from resumable_trainer import CheckpointedTrainer` still works:
> it is the same module under its old name.

Four ways to use it:

| You want | Do this |
|---|---|
| the toolkit in your own code | `pip install "git+https://github.com/TanayMjoshi/perennial"` |
| your AI assistant to apply it by itself | install the [skill or plugin](#use-it-from-your-ai-assistant) |
| an assistant that does not read skills | give it [`AGENTS.md`](AGENTS.md) |
| to check code you already have | run [`perennial-audit`](#audit-code-you-already-have) on it |

---

## Run it in 30 seconds

No GPU, no dataset, no heavy install. This trains a tiny model, and you can
kill it mid-run and watch it resume exactly where it left off:

```bash
git clone https://github.com/TanayMjoshi/perennial.git
cd perennial
pip install numpy

python examples/quickstart.py            # trains to completion, checkpointing each epoch
python examples/quickstart.py            # instant: "already complete" (idempotent)

rm -rf .runs
CRASH_AT=8 python examples/quickstart.py # simulates the machine dying at epoch 8
python examples/quickstart.py            # → [resume] continuing from epoch 9 … finishes
```

Because the RNG is checkpointed too, the interrupted run produces **byte-identical**
final weights to an uninterrupted one. A disconnect becomes a non-event.

Prefer real PyTorch? `pip install torch && python examples/pytorch_reference.py`
mirrors the article's code exactly (optimizer + scheduler + RNG, atomic save,
the `weights_only` gotcha).

## The five ideas

The full write-up is in [`content/article-canonical.md`](content/article-canonical.md);
the short version:

1. **Checkpoint the *whole* state, not just the weights.** A resume needs the
   optimizer state, LR-scheduler position, epoch counter, early-stop counter,
   and RNG — not only `model.state_dict()`.
2. **Write atomically.** Save to a temp file, then `os.replace()`. A rename on
   the same filesystem is atomic, so a crash mid-write can't corrupt the file or
   destroy the previous good checkpoint.
3. **A "done marker" makes a whole sweep idempotent.** Write the results file
   *only* on full completion; re-launching the batch skips finished runs and
   resumes the interrupted one — never duplicating work.
4. **Put state where it outlives the machine.** Not the node's local scratch
   disk (wiped on recycle) — a cloud bucket, mounted drive, NAS, or external SSD.
5. **Resume means *continue*, not restart.** On startup, load the checkpoint and
   loop from the saved epoch. Smoke test: kill it, restart, and confirm the
   learning rate picks up smoothly instead of snapping back to its initial value.

## What's in here

```
.
├── src/
│   ├── perennial.py             # the toolkit: atomic save, full-state checkpoint,
│   │                            #   done-marker sweeps, resume, zero dependencies
│   ├── perennial_audit.py       # the audit: reads training code, points at what a lost machine breaks
│   └── resumable_trainer.py     # the old import name: the same module, kept for old code
├── examples/
│   ├── quickstart.py            # NumPy demo: run it, kill it, watch it resume
│   ├── pytorch_reference.py     # the same pattern in real PyTorch (matches the article)
│   └── fragile_train.py         # a loop that loses everything: a target for the audit
├── skills/
│   ├── resumable-training/      # the Agent Skill: instructions, toolkit copy,
│   │                            #   crash test, PyTorch template, Colab notebook
│   └── audit/                   # the Agent Skill behind /perennial:audit
├── .claude-plugin/              # Claude Code plugin and marketplace manifests
├── directory-plugin/            # generated: the same plugin with every script as a Markdown
│                                #   code block, the form the plugin directory accepts
├── AGENTS.md                    # the same rules as one plain file, for any assistant
├── tests/                       # kill a run, resume it, compare with an uninterrupted one
├── tools/sync_skill.py          # regenerates the script copies, the notebook and directory-plugin/
├── docs/
│   └── index.html               # the interactive walkthrough (deployed on Vercel)
├── assets/                      # diagram (PNG + SVG)
├── content/                     # the article and its versions for each platform
└── PUBLISH.md                   # how to push this and deploy the walkthrough
```

## Using the toolkit in your own code

```bash
pip install "git+https://github.com/TanayMjoshi/perennial"
```

The core has no dependencies. If you prefer, copy the single file
`src/perennial.py` next to your script instead.

Install it from GitHub as shown; it is not on PyPI yet. The package is called
`perennial-ml` and you import it as `perennial`. Do not run
`pip install perennial`: that name on PyPI belongs to a different, unrelated
project.

```python
from perennial import CheckpointedTrainer

trainer = CheckpointedTrainer(work_dir="/mnt/durable/run-001", max_epochs=100)

def train_one_epoch(epoch, state):
    # mutate `state` (a plain picklable dict you own) in place
    ...
    return {"loss": loss}   # small metrics dict

trainer.fit(state, train_one_epoch)   # resumes automatically if interrupted
```

Point `work_dir` at durable storage. Re-running after any disconnect resumes
from the last checkpoint; re-running after completion is a no-op.

### Hooks, early stopping, checkpoints by the clock

All optional. Code written for the first version runs unchanged.

```python
trainer = CheckpointedTrainer(work_dir=out, max_epochs=100,
                              save_every_minutes=10)   # instead of save_every=N epochs

def train_one_epoch(epoch, state):
    ...
    if state["bad_epochs"] >= patience:
        trainer.request_stop()        # early stopping: this epoch is the last one
    return {"loss": loss}

def on_resume(state):                 # only after a checkpoint was loaded:
    model.load_state_dict(state["model"])          # put it back into live objects
    optimizer.load_state_dict(state["optimizer"])

def on_finish(state):                 # after the last epoch, before results.json:
    save_atomic(out / "scores.npz", scores, save_npz)   # final outputs go here
    return {"best_val": state["best_val"]}              # merged into the final metrics

results = trainer.fit(state, train_one_epoch, on_resume=on_resume, on_finish=on_finish)
# {"epochs": <epochs that ran>, "metrics": {...}, "stopped_early": True or False}
```

| Addition | What it is for |
|---|---|
| `on_resume(state)` | Reload model, optimiser and scheduler from `state` after a restart. Not called on a fresh run. |
| `on_finish(state)` | Write final outputs so that they exist whenever `results.json` exists. If the machine dies inside it, only this hook runs again. |
| `trainer.request_stop()` | End the run after the current epoch. A stopped run that is killed before the done marker does not train further. |
| `save_every_minutes` | Checkpoint by the clock, for large checkpoints or slow storage such as Google Drive. Replaces `save_every`. |

A complete PyTorch job that uses all four is
[`skills/resumable-training/assets/train_template.py`](skills/resumable-training/assets/train_template.py).

## Audit code you already have

Before you start a long run, let the audit read your training code. It does
not run or change anything. It reads Python files and notebooks and lists,
with file and line, what a vanished machine would break:

```bash
perennial-audit examples/fragile_train.py
```

```text
perennial audit: 1 file(s) read, 1 with findings

examples/fragile_train.py
  CHECK  rule 1  line 13: The random generators are seeded, but their state is not in a checkpoint. ...
  RISK   rule 1  line 18: `optimizer` (optimiser) is created here, but `optimizer.state_dict()` is never saved. ...
  RISK   rule 1  line 19: `scheduler` (learning-rate schedule) is created here, but `scheduler.state_dict()` is never saved. ...
  RISK   rule 5  line 21: The epoch loop always starts at the beginning and nothing in this file loads a checkpoint. ...
  RISK   rule 1  line 27: The only thing saved is one `state_dict()`. ...
  RISK   rule 2  line 27: `torch.save(...)` writes the file in place. ...
  RISK   rule 4  line 27: `/content/checkpoints/model.pt`: /content is Colab's own disk, lost on a disconnect. ...

Summary: 6 RISK, 1 CHECK
```

`RISK` loses work as the code stands. `CHECK` is often wrong and needs a look.
`--strict` gives exit code 1 when there is a `RISK` (for CI), `--json` prints
the findings as JSON, and with no path it reads the current folder. The
command comes with the package; without the package, run the one file
[`src/perennial_audit.py`](src/perennial_audit.py) with Python.

What it is not: a proof. The script works on names and patterns, so it can
miss a problem and it can flag correct code. It does not check the third idea
(the done marker) at all, and it cannot tell whether your checkpoint holds
everything the next epoch needs. The proof stays the kill-and-resume test.

In Claude Code the plugin adds the same audit as a command:

```
/perennial:audit train.py
```

There the assistant runs the script, reads the flagged lines, checks by
reading what the script cannot see, and prints one verdict per idea with file
and line. It changes no file.

## Use it from your AI assistant

The repository carries the pattern in a form that coding assistants can apply
by themselves: when you ask for a training job on Colab, Kaggle or a spot
instance, the assistant builds it on the toolkit, puts the state on durable
storage, and has to pass a kill-and-resume test before it calls the job done.

**Claude Code (plugin).** One command inside Claude Code:

```
/plugin install perennial --marketplace TanayMjoshi/perennial
```

On versions before 2.1.275, in two steps:

```
/plugin marketplace add TanayMjoshi/perennial
/plugin install perennial@tanaymjoshi
```

**Any tool that reads Agent Skills.** The folders
[`skills/resumable-training/`](skills/resumable-training/) and
[`skills/audit/`](skills/audit/) follow the open
[Agent Skills](https://agentskills.io) format, and each works alone. Copy them into
the skills folder of your tool (for Claude Code: `~/.claude/skills/`), or
upload it as a zip where your tool accepts skill uploads.

**Any other assistant.** Copy [`AGENTS.md`](AGENTS.md) into the instructions
file of your project (`AGENTS.md`, `.cursorrules`,
`.github/copilot-instructions.md`), or paste it into the chat before you ask
for the job. It is the same checklist in one plain file.

What the assistant is told to do, in short:

1. build the job on `perennial.py`, from the PyTorch template;
2. check the five ideas above, one by one, against the code;
3. put the run folder on storage that outlives the machine (Drive on Colab,
   persistent files on Kaggle, a persistent volume on a spot instance);
4. run `scripts/crash_test.py`: kill the job, restart it, and compare every
   output file with an uninterrupted run;
5. warn you that replaced checkpoints can fill the Google Drive bin.

## Development

```bash
pip install -e ".[test]"
pytest                          # add torch to also run the PyTorch tests
python tools/sync_skill.py      # after a change to the toolkit, the audit, the template or a SKILL.md
```

The tests kill runs in the middle and require the resumed result to be
identical to an uninterrupted one, for the NumPy example, the PyTorch example
and the template of the skill.

## License

MIT © Tanay Joshi — see [LICENSE](LICENSE). Use it, fork it, ship it.
