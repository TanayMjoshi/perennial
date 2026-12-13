#!/usr/bin/env python3
"""
sync_skill.py: keep the generated files of the skill in step with their sources.

The skill folder must work alone (an assistant may get only that folder), so it
carries a copy of the toolkit and a Colab notebook that contains the template
job. Both are generated here, never edited by hand:

  src/perennial.py                        -> skills/resumable-training/scripts/perennial.py
  src/perennial_audit.py                  -> skills/audit/scripts/perennial_audit.py
  skills/.../assets/train_template.py     -> skills/.../assets/colab_template.ipynb  (cell 4)
  all of the above                        -> directory-plugin/   (the edition for the plugin directory)

The plugin directory takes only Markdown, text, JSON, YAML and images from
accounts that are not Verified. `directory-plugin/` is therefore a second
edition of the same plugin in which every script is a code block inside a
Markdown file. It is the folder that is submitted to the directory.

    python tools/sync_skill.py            # write the generated files
    python tools/sync_skill.py --check    # exit code 1 if one is out of date (the tests run this)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SKILL = REPO / "skills" / "resumable-training"
DIRECTORY = REPO / "directory-plugin"
DIR_SKILL = DIRECTORY / "skills" / "resumable-training"
AUDIT = REPO / "skills" / "audit"
DIR_AUDIT = DIRECTORY / "skills" / "audit"
GIT_URL = "https://github.com/TanayMjoshi/perennial"


NB_INTRO = """
# Resumable job on Colab (template)

Trains with all state on Google Drive, so a disconnect costs seconds.

**Before you start**
1. Runtime, Change runtime type, choose a GPU.
2. Set `PROJECT` and `RUN` in cell 1.
3. Run the cells from top to bottom. Cell 6 is the long one.

**If Colab disconnects:** run all cells again, unchanged. A finished run is
skipped (`[skip]`), an interrupted one continues from its last checkpoint
(`[resume] continuing from ...`).

**Drive space.** Every checkpoint replaces the previous one. Google Drive may keep
the replaced files in its bin, and the bin counts towards your storage. If Drive
reports that it is full, empty the bin in Google Drive on the web.
"""

NB_MOUNT = """
# Cell 1: mount Drive. All state lives there, so it outlives the Colab machine.
import os
from google.colab import drive
if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')
PROJECT, RUN = 'my_project', 'run_001'          # REPLACE
OUT = f'/content/drive/MyDrive/{PROJECT}/{RUN}'
os.makedirs(OUT, exist_ok=True)
print('state and results go to', OUT)
"""

NB_GPU = """
# Cell 2: GPU check and packages
import torch
print('CUDA:', torch.cuda.is_available(), '|',
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU: change the runtime type')
# !pip -q install <your packages>
"""

NB_CRASH = """
# Cell 5: crash test with small settings on the local disk (not on Drive).
# The job is killed before epoch 4, restarted, and compared with an uninterrupted
# run. Go on only if the last line says PASS.
!python /content/crash_test.py --crash-at 3 --work /content/crash_test -- python /content/train.py --epochs 6 --out {{out}}
"""

NB_RUN = """
# Cell 6: the long run. After a disconnect, run all cells again.
!python /content/train.py --out "{OUT}" --save-every-minutes 10
"""

NB_FLUSH = """
# Cell 7: make sure the last files have reached Drive.
import os
print(sorted(os.listdir(OUT)))
drive.flush_and_unmount()
"""


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def notebook() -> str:
    template = (SKILL / "assets" / "train_template.py").read_text()
    cells = [
        md(NB_INTRO),
        code(NB_MOUNT),
        code(NB_GPU),
        code(f"""
# Cell 3: the resumable-training toolkit and its crash test.
# For a real job replace "main" by a commit hash, so the toolkit cannot change
# under a running sweep.
TOOLKIT = '{GIT_URL}'
REF = 'main'
!pip -q install "git+{{TOOLKIT}}@{{REF}}"
!wget -q -O /content/crash_test.py "{GIT_URL.replace('github.com', 'raw.githubusercontent.com')}/{{REF}}/skills/resumable-training/scripts/crash_test.py"
import perennial
print('toolkit version', perennial.__version__)
"""),
        code("%%writefile /content/train.py\n" + template),
        code(NB_CRASH),
        code(NB_RUN),
        code(NB_FLUSH),
    ]
    for i, cell in enumerate(cells):                # nbformat 4.5 wants an id per cell
        cell["id"] = f"cell-{i}"
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU",
                       "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "cells": cells}
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


# --------------------------------------------------------------------------
# The edition for the plugin directory: every script is a Markdown code block
# --------------------------------------------------------------------------

def swap(text: str, old: str, new: str) -> str:
    """Replace exactly one occurrence, and fail loudly if SKILL.md has drifted."""
    if text.count(old) != 1:
        raise SystemExit(f"sync_skill.py: expected exactly one match in SKILL.md for:\n{old}")
    return text.replace(old, new)


def reference(title: str, intro: str, filename: str, source: str) -> str:
    return (f"# {title}\n\n{intro.strip()}\n\n"
            f"Write the code block below, complete and unchanged, to `{filename}`.\n\n"
            f"```python\n{source.rstrip()}\n```\n")


def directory_skill_md() -> str:
    t = (SKILL / "SKILL.md").read_text()
    t = swap(t, """| File | Purpose |
|---|---|
| `scripts/perennial.py` | The toolkit (Perennial). One file, standard library only. |
| `scripts/crash_test.py` | Kills the job, restarts it, compares with an uninterrupted run. |
| `assets/train_template.py` | A complete PyTorch job built on the toolkit. Start from this. |
| `assets/colab_template.ipynb` | Colab notebook: mount Drive, crash test, long run. |

All paths in this file are relative to the folder of this skill. Copy the
files you use into the project of the user (toolkit and crash test next to the
job script), so that the user can run everything again without the skill.
""", """| File | Holds | Write its code block to |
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
""")
    t = swap(t, """1. **Get the toolkit into the job.** Either copy `scripts/perennial.py`
   next to the job script (works without network, fixed version), or install it:
   `pip install "git+https://github.com/TanayMjoshi/perennial"`.
   Then""", """1. **Get the toolkit into the job.** Write the code block of
   `references/toolkit.md` to `perennial.py` next to the job script
   (works without network, fixed version).
   Then""")
    t = swap(t, "  source: https://github.com/TanayMjoshi/perennial\n", "")
    t = swap(t, "2. **Write the job from `assets/train_template.py`.**",
             "2. **Write the job from `references/train-template.md`.**")
    t = swap(t, "Then run the test with small settings (a few epochs,",
             "Then write the code block of `references/crash-test.md` to `crash_test.py`\n"
             "and run the test with small settings (a few epochs,")
    t = swap(t, "python scripts/crash_test.py --crash-at 3", "python crash_test.py --crash-at 3")
    t = swap(t, "In Colab the notebook template runs the same test in its own cell before the\nlong run starts.",
             "In Colab, the cells in `references/colab-notebook.md` run the same test\nbefore the long run starts.")
    return t


def directory_audit_md() -> str:
    t = (AUDIT / "SKILL.md").read_text()
    t = swap(t, """| File | Purpose |
|---|---|
| `scripts/perennial_audit.py` | Reads Python files and notebooks without running them and lists risky lines. One file, standard library only. |

The path is relative to the folder of this skill. The files to audit are in
the project of the user. So run the script from the project folder and give
the script by its full path.
""", """| File | Holds | Write its code block to |
|---|---|---|
| `references/audit-script.md` | Reads Python files and notebooks without running them and lists risky lines. One file, standard library only. | `perennial_audit.py` |

The path is relative to the folder of this skill. This edition of the skill
holds its code as text: write the code block, complete and unchanged, to a
file outside the project of the user (a temporary folder), so that the audit
adds nothing to the project. Then run the script from the project folder and
give the script by its full path.
""")
    t = swap(t, "  source: https://github.com/TanayMjoshi/perennial\n", "")
    t = swap(t, "python scripts/perennial_audit.py train.py src/", "python perennial_audit.py train.py src/")
    t = swap(t, "Here `scripts/perennial_audit.py` stands for", "Here `perennial_audit.py` stands for")
    return t


def directory_colab_md() -> str:
    def block(text: str) -> str:
        return "```python\n" + text.strip("\n") + "\n```\n"
    intro = NB_INTRO.strip("\n").replace("# Resumable job on Colab (template)", "# Colab notebook, cell by cell")
    intro = intro.replace("Cell 6 is the long one.", "The cell with the long run is the second last one.")
    return "\n".join([
        intro, "",
        "Build the notebook from the cells below, in this order. Each code block is one cell.", "",
        "## Cell 1: mount Drive", "", block(NB_MOUNT),
        "## Cell 2: GPU check and packages", "",
        block(swap(NB_GPU, "# !pip -q install <your packages>", "# add the packages of the job here")),
        "## Cells 3 to 5: the three files", "",
        "Three cells, one per file. Each cell starts with a `%%writefile` line and is",
        "followed by the complete code block of the reference file named in the table.", "",
        "| Cell | First line of the cell | Then the code block of |",
        "|---|---|---|",
        "| 3 | `%%writefile /content/perennial.py` | `toolkit.md` |",
        "| 4 | `%%writefile /content/crash_test.py` | `crash-test.md` |",
        "| 5 | `%%writefile /content/train.py` | `train-template.md`, adapted to the job |", "",
        "## Cell 6: crash test", "",
        "The double braces are needed: the notebook turns them into the single braces",
        "that the crash test expects.", "",
        block(NB_CRASH.replace("# Cell 5:", "# Cell 6:")),
        "## Cell 7: the long run", "", block(NB_RUN.replace("# Cell 6:", "# Cell 7:")),
        "## Cell 8: flush Drive", "", block(NB_FLUSH.replace("# Cell 7:", "# Cell 8:")),
    ])


# No install line in this README, although `claude plugin validate` advises one:
# the policy check of the directory refuses install steps, download and shell
# commands, package manager names and web addresses in a community plugin
# (tests/test_skill.py holds the folder to that).
DIRECTORY_README = """# Perennial (plugin directory edition)

This plugin gives an AI coding assistant two skills. `resumable-training`
makes long training and inference jobs survive a machine that can vanish:
Google Colab, Kaggle, spot or preemptible instances, and clusters with time
limits. After a disconnect the user runs the same command again and the job
continues where it stopped. `audit` reads training code that already exists
and reports, with file and line, what such a machine would break. It changes
no file.

## What the skills do

- It applies five rules: checkpoint the whole state, write every file
  atomically, write the done marker last, keep state on durable storage, and
  make a restart continue.
- It brings a small Python toolkit with no dependencies, a job template for
  PyTorch, and the cells of a Colab notebook.
- It requires a kill-and-resume test before a job is called done.
- The audit checks the same five rules by reading, helped by a small script
  that reads the code without running it, and prints one verdict per rule.

## What data it sends

None. The plugin has two skills and nothing else: no server, no hooks and
no programs. It collects nothing and contacts no service. The
code it holds is text inside Markdown files, which the assistant writes into
the project of the user. That code runs only on the machine of the user and
writes only to the folder the user chooses.

## This folder is generated

This folder is the edition for the plugin directory, in which every script is
a code block inside a Markdown file. It is generated by `tools/sync_skill.py`
from the files in the main repository, so do not edit it by hand. The main
repository also holds the Python package, the tests and the full article:
https://github.com/TanayMjoshi/perennial

## Licence

MIT, see `LICENSE`.
"""


def directory_edition() -> dict:
    refs = DIR_SKILL / "references"
    return {
        DIRECTORY / ".claude-plugin" / "plugin.json": (REPO / ".claude-plugin" / "plugin.json").read_text(),
        DIRECTORY / ".claude-plugin" / "icon.png": (REPO / ".claude-plugin" / "icon.png").read_bytes(),
        DIRECTORY / "LICENSE": (REPO / "LICENSE").read_text(),
        DIRECTORY / "README.md": DIRECTORY_README,
        DIR_SKILL / "SKILL.md": directory_skill_md(),
        refs / "toolkit.md": reference(
            "The toolkit", "One file, standard library only. It holds `CheckpointedTrainer`, "
            "`run_sweep`, `save_atomic` and the helpers for random-generator state.",
            "perennial.py", (REPO / "src" / "perennial.py").read_text()),
        refs / "crash-test.md": reference(
            "The crash test", "Runs a job three times (to the end, killed, restarted) and compares "
            "all output files. The skill explains how to call it.",
            "crash_test.py", (SKILL / "scripts" / "crash_test.py").read_text()),
        refs / "train-template.md": reference(
            "Job template for PyTorch", "A complete job built on the toolkit. Keep its structure "
            "and replace the parts marked REPLACE.",
            "train.py", (SKILL / "assets" / "train_template.py").read_text()),
        refs / "colab-notebook.md": directory_colab_md(),
        DIR_AUDIT / "SKILL.md": directory_audit_md(),
        DIR_AUDIT / "references" / "audit-script.md": reference(
            "The audit script", "Reads Python files and notebooks without running them and lists, with "
            "file and line, what a vanished machine would break. The skill explains how to read its output.",
            "perennial_audit.py", (REPO / "src" / "perennial_audit.py").read_text()),
    }


def generated() -> dict:
    files = {
        SKILL / "scripts" / "perennial.py": (REPO / "src" / "perennial.py").read_text(),
        AUDIT / "scripts" / "perennial_audit.py": (REPO / "src" / "perennial_audit.py").read_text(),
        SKILL / "assets" / "colab_template.ipynb": notebook(),
    }
    files.update(directory_edition())
    return files


def current(path: Path, content):
    if not path.exists():
        return False
    return (path.read_bytes() if isinstance(content, bytes) else path.read_text()) == content


def main() -> int:
    check = "--check" in sys.argv[1:]
    stale = []
    for path, text in generated().items():
        if current(path, text):
            continue
        stale.append(path.relative_to(REPO))
        if not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text) if isinstance(text, bytes) else path.write_text(text)
    wanted = set(generated())
    for path in sorted(DIRECTORY.rglob("*")) if DIRECTORY.exists() else []:
        if path.is_file() and path not in wanted:
            stale.append(path.relative_to(REPO))
            if not check:
                path.unlink()
    if check and stale:
        print("out of date: " + ", ".join(map(str, stale)) + "\nrun: python tools/sync_skill.py")
        return 1
    print("up to date" if not stale else "written: " + ", ".join(map(str, stale)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
