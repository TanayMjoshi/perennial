---
name: audit
description: Audits existing training code before a long run on a machine that can vanish (Google Colab, Kaggle, spot or preemptible instances, clusters with time limits). Use when the user asks to audit, check or review a training script, a notebook or a repository for lost work, checkpoints, resuming or preemption, or asks whether a job is safe to start. Reads the code against five rules (whole-state checkpoint, atomic writes, done marker written last, state on durable storage, resume means continue), runs a small script that points at risky lines, and prints a short report with file and line for each rule. Changes no file.
license: MIT
compatibility: Python 3.9 or newer for the script, which uses the standard library only. Without Python the audit is done by reading.
metadata:
  author: Tanay Joshi
  version: "0.4.0"
---

# Audit: will this job survive a vanished machine?

The user has training code and wants to know, before hours of GPU time, what a
Colab disconnect, a Kaggle time limit or a reclaimed spot instance would cost.
This skill answers that with a report. **It changes no file.** Fixing comes
after the report, and only if the user asks for it.

## Files in this skill

| File | Holds | Write its code block to |
|---|---|---|
| `references/audit-script.md` | Reads Python files and notebooks without running them and lists risky lines. One file, standard library only. | `perennial_audit.py` |

The path is relative to the folder of this skill. This edition of the skill
holds its code as text: write the code block, complete and unchanged, to a
file outside the project of the user (a temporary folder), so that the audit
adds nothing to the project. Then run the script from the project folder and
give the script by its full path.

## Steps

1. **Find what to audit.** If the user named files or folders, take those.
   Otherwise take the project folder. Find the entry point: the script or
   notebook that holds the epoch loop.
2. **Run the script** on those paths and read its output:

   ```bash
   python perennial_audit.py train.py src/
   ```

   Here `perennial_audit.py` stands for the full path of the script,
   and `python` may be `python3` on the machine. `RISK` means the code loses work or breaks a resume as it stands. `CHECK`
   means the line is often wrong and needs a look. If Python is not available,
   skip this step and say so in the report.
3. **Read every flagged line in the code** and decide. The script works on
   names and patterns. It can flag correct code, for example a save that is
   made atomic by a helper in another file. Drop a finding only when you can
   name the line that makes it safe.
4. **Check by reading what the script cannot see** (list below). This part
   is required. A report built only on the script is not an audit.
5. **Print the report** in the format below. Nothing else comes before it.
6. **Stop.** Do not edit files. Offer the next step in one line.

## The five rules

1. **The whole state is checkpointed, not only the weights.** Model, optimiser,
   learning-rate schedule, gradient scaler, best weights so far, early-stopping
   counter, loss history, the epoch counter and the random generators (Python,
   NumPy, PyTorch on CPU and GPU).
2. **Every write is atomic.** Temporary file, flush to disk, then `os.replace`.
   This holds for the checkpoint and for every result file.
3. **The done marker is written last.** The file that says "this run is
   finished" appears only after all other outputs exist, and a run that has it
   is skipped.
4. **State lives where it outlives the machine.** Google Drive on Colab, a
   kept folder on Kaggle, a persistent volume on a spot instance, the shared
   file system on a cluster. Not `/tmp`, not `/content`, not a fixed relative
   folder.
5. **Resume means continue.** The same command, run again, goes on from the
   last checkpoint. No flag, no manual step, nothing starts again from epoch 1.

## What the script cannot see

Go through these by reading the code. Count each fault once, under the rule
named at its bullet.

- **Rule 3, all of it.** Find the file that marks a run as finished. Is it
  written after the final weights, scores and plots? Does a new start look for
  it and skip the run? If there is no such file, a finished run is trained
  again after a restart: that is a fail.
- **Is the state complete? (rule 1)** List what the next epoch reads: the model, the
  optimiser, the schedule, the scaler, an averaged copy of the weights, the
  best value so far, the patience counter, running averages, a private
  `torch.Generator`, the position inside a data stream. Each one must be in
  the checkpoint.
- **Is everything loaded back? (rule 5)** For each saved value, find the line
  that loads it after a restart. A value that is saved and never loaded is
  lost just the same.
- **Where does the output path come from? (rule 4)** Follow it from the
  command line or the settings to the save call. A path that looks durable in
  one file can be replaced by a default in another. If the folder is a
  required argument with no default, the code cannot be wrong and cannot be
  checked: that is a `PASS` with the condition "if the start command names a
  durable folder" written under Details.
- **Does the epoch loop continue? (rule 5)** It must start at the saved epoch plus
  one, and the step counter and the schedule must agree with that.
- **Is the best model a real copy? (rule 1)** `model.state_dict()` kept without
  a copy changes together with the live model.
- **Is the file flushed before the rename? (rule 2)** A temporary file and
  `os.replace` without `flush` and `os.fsync` survives a killed process, which
  is the usual case. It can still lose the file when the whole machine goes
  at that moment. That is a `PASS` with a note under Details, not a `FAIL`.
  A `FAIL` under rule 2 is a file that is written in place.
- **Frameworks (rules 1 and 5).** With Lightning, Transformers `Trainer`, Keras or Accelerate
  the checkpoint is written by the framework. Check that checkpoints are
  switched on, that their folder is durable, and that the start command asks
  for the last checkpoint by itself.

## The report

Use this format: one line per rule, in order, then the verdict, the details
and the closing sentence. Show it in a code block so that the columns line up.

```text
Perennial audit: <what was read>

Rule 1  whole state        FAIL    train.py:14   scaler state is never saved
Rule 2  atomic writes      FAIL    train.py:88   torch.save writes the checkpoint in place
Rule 3  done marker last   FAIL    train.py:95   no file marks a finished run
Rule 4  durable storage    UNSURE  train.py:11   output folder comes from a settings file that was not given
Rule 5  resume = continue  PASS    train.py:42   loop starts at the saved epoch + 1

Verdict: not ready for a long run. 3 rules fail, 1 is unsure.

Details
- Rule 1, train.py:14: ...

This is an audit by reading. The proof is a kill-and-resume test: kill the job
in the middle, run the same command again, and compare the result with an
uninterrupted run.
```

- **`FAIL`**: you can name the line that loses work. **`PASS`**: you can name
  the line that makes the rule hold. **`UNSURE`**: you could not tell from the
  code; say what you would need to see.
- Give `file:line` for every `PASS` and `FAIL`. For a notebook give the cell.
  For something that is missing, give the line where it should be: the line
  that creates the object for a value that is never saved, the line that
  loads the checkpoint for a value that is never loaded, the end of the
  training for a missing done marker.
- A rule with several problems gets one line in the table and all of them
  under Details. The line in the table is the worst one: a wrong final result
  is worse than lost time.
- Under Details, each finding gets the reason and the fix, in one or two
  sentences each. Do not write the fix into the files. A `PASS` gets an entry
  only when it holds under a condition.
- **The verdict line** is one of these three:
  "ready by reading. All 5 rules pass.",
  "not ready for a long run. N rules fail, M are unsure." (one `FAIL` is enough),
  "not settled. M rules are unsure." (no `FAIL`, at least one `UNSURE`).
- **The closing sentence is always the last line of the report**, also after
  five times `PASS`: the audit is by reading, the proof is a kill-and-resume
  test.
- The first line of the Details says whether the script was run and what it
  counted.
- Do not round up. A rule you did not check is `UNSURE`, not `PASS`.
- Stay with the five rules. Something else you noticed (for example a bug
  that has nothing to do with a restart) gets at most one line, "Also
  noticed", at the end of the Details.

## After the report

Offer one next step, in one line after the report, and wait:

- If rules fail: offer to rebuild the job on the Perennial toolkit
  (`CheckpointedTrainer`), which handles rules 1, 2, 3 and 5 and leaves rule 4
  to the choice of folder. If a skill named `resumable-training` is available,
  that skill does it and ends with the kill-and-resume test.
- If nothing fails: offer to run a kill-and-resume test with small settings.

## Mistakes to avoid

- Reporting `PASS` because the script found nothing. The script says so
  itself: no finding is not a pass.
- Repeating the script output as the report. The user wants a verdict per
  rule, checked against the code.
- Fixing files during the audit. The user asked what is wrong, not for a
  rewrite.
- Flagging data folders. Data sets and caches may live on the fast local
  disk, because they can be fetched again. Rule 4 is about checkpoints and
  results.
- Calling a GPU run "deterministic" after an audit. Two GPU runs can differ in
  the last digits even without a kill.
