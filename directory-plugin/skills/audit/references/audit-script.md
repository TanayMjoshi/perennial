# The audit script

Reads Python files and notebooks without running them and lists, with file and line, what a vanished machine would break. The skill explains how to read its output.

Write the code block below, complete and unchanged, to `perennial_audit.py`.

```python
#!/usr/bin/env python3
"""
perennial_audit.py: read training code and point at what a vanished machine would break.

It reads Python files and notebooks without running them and reports, with file
and line, the places that usually cost a run on Colab, Kaggle, a spot instance
or a cluster with a time limit. The findings follow the five rules:

  1. the whole state is checkpointed, not only the weights;
  2. every write is atomic (temporary file, then os.replace);
  3. the done marker is written last;
  4. state lives where it outlives the machine;
  5. resume means continue: the same command goes on from the last checkpoint.

Two levels:
  RISK   this loses work or breaks a resume as the code stands;
  CHECK  this is often wrong; read the lines and decide.

    python perennial_audit.py                  # the current folder
    python perennial_audit.py train.py src/    # files and folders
    python perennial_audit.py --json .         # findings as JSON
    python perennial_audit.py --strict .       # exit code 1 if there is a RISK

With the package in the environment the same script is the command
`perennial-audit`, and `python -m perennial_audit` works too.

This is a reading aid, not a proof. It works on names and patterns, so it can
miss a problem and it can flag correct code. Rule 3 is not checked at all. The
proof that a job resumes correctly is a kill-and-resume test: kill it, start it
again, compare with an uninterrupted run.

Standard library only.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

SKIP_DIRS = {".git", ".hg", ".venv", "venv", "env", "__pycache__", "node_modules", "site-packages",
             "build", "dist", ".tox", ".mypy_cache", ".pytest_cache", ".ipynb_checkpoints", ".runs"}
OWN_FILES = {"perennial.py", "resumable_trainer.py", "crash_test.py", "perennial_audit.py"}

SAVE_CALLS = {"torch.save", "pickle.dump", "dill.dump", "cloudpickle.dump", "joblib.dump",
              "np.save", "np.savez", "np.savez_compressed",
              "numpy.save", "numpy.savez", "numpy.savez_compressed"}
ATOMIC_CALLS = {"os.replace", "os.rename", "shutil.move"}
LOAD_CALLS = {"torch.load", "pickle.load", "dill.load", "joblib.load"}
LOAD_METHODS = {"load_state_dict", "load_checkpoint", "load_from_checkpoint"}
SEED_CALLS = {"torch.manual_seed", "np.random.seed", "numpy.random.seed", "random.seed"}
SEED_METHODS = {"seed_everything", "set_seed", "manual_seed_all"}
RNG_STATE_METHODS = {"get_rng_state", "get_rng_state_all", "getstate", "get_state", "capture_rng"}
TEMP_CALLS = {"tempfile.mkdtemp", "tempfile.TemporaryDirectory", "tempfile.gettempdir"}
PYTHON_CELL_MAGICS = {"%%time", "%%timeit", "%%capture", "%%prun"}
OPTIMISERS = {"Adam", "AdamW", "SGD", "RMSprop", "Adagrad", "Adadelta", "Adamax", "NAdam", "RAdam", "LBFGS"}

EPHEMERAL = [
    (re.compile(r"^/tmp(/|$)"), "/tmp is emptied when the machine goes"),
    (re.compile(r"^/var/tmp(/|$)"), "/var/tmp is on the disk of the machine"),
    (re.compile(r"^/dev/shm(/|$)"), "/dev/shm is memory, gone with the machine"),
    (re.compile(r"^/content(/(?!drive(/|$))|$)"), "/content is Colab's own disk, lost on a disconnect"),
    (re.compile(r"^/kaggle/temp(/|$)"), "/kaggle/temp is never kept"),
]
KAGGLE_WORKING = re.compile(r"^/kaggle/working(/|$)")
RELATIVE_OUT = re.compile(r"^(\./)?(checkpoints?|ckpts?|outputs?|runs|saved_models|weights|results)(/.*)?$")
LOOKS_LIKE_OUTPUT = re.compile(r"ckpt|checkpoint|model|weight|result|output|/out|run|save|log")

NOT_COVERED = ("Not covered by this script: rule 3 (the done marker is written last), whether every value "
               "the next epoch needs is in the checkpoint, and whether a restart loads all of it back. "
               "Read the code for those. The proof is a kill-and-resume test.")


def dotted(node) -> str:
    """'torch.optim.AdamW' for a name or attribute chain; '.attr' when the start is not a plain name."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    else:
        parts.append("")
    return ".".join(reversed(parts))


def last(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def stateful_kind(name: str):
    """Which kind of object a constructor makes, if it is one that carries state a resume needs."""
    tail = last(name)
    if tail == "GradScaler":
        return "gradient scaler"
    if "lr_scheduler" in name or tail.endswith("LR") or tail == "ReduceLROnPlateau" \
            or (tail.startswith("get_") and "schedule" in tail):
        return "learning-rate schedule"
    if name.startswith("optim.") or ".optim." in name or tail in OPTIMISERS:
        return "optimiser"
    return None


class Audit:
    """All findings of one source text."""

    def __init__(self, tree: ast.AST):
        self.tree = tree
        self.findings = []          # (level, rule, line, message)
        self.parent = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self.parent[child] = node
        self.calls = [(dotted(n.func), n) for n in ast.walk(tree) if isinstance(n, ast.Call)]
        self.names = {name for name, _ in self.calls}
        self.tails = {last(name) for name in self.names}
        self.keywords = {kw.arg for _, n in self.calls for kw in n.keywords if kw.arg}
        self.imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.imports.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.imports.add(node.module.split(".")[0])

        self.toolkit = bool(self.imports & {"perennial", "resumable_trainer"}) or "CheckpointedTrainer" in self.tails
        self.lightning = bool(self.imports & {"lightning", "pytorch_lightning"})
        self.hf_trainer = "transformers" in self.imports and bool(self.tails & {"Trainer", "Seq2SeqTrainer"})
        self.trains = "backward" in self.tails
        self.saves = [(name, n) for name, n in self.calls if name in SAVE_CALLS]
        self.relevant = self.trains or self.toolkit or bool(self.saves) or self.lightning or self.hf_trainer
        self.loads = (self.toolkit or bool(self.names & LOAD_CALLS) or bool(self.tails & LOAD_METHODS)
                      or bool(self.keywords & {"ckpt_path", "resume_from_checkpoint"}))

    def add(self, level, rule, node, message):
        self.findings.append((level, rule, getattr(node, "lineno", 0), message))

    def scope(self, node):
        """The function a node is in, or the module."""
        while node in self.parent:
            node = self.parent[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                return node
        return self.tree

    def run(self):
        if not self.relevant:
            return []
        self.rule1_whole_state()
        self.rule2_atomic_writes()
        self.rule4_durable_storage()
        self.rule5_resume()
        return sorted(self.findings, key=lambda f: (f[2], f[1]))

    # -- rule 1 ------------------------------------------------------------
    def rule1_whole_state(self):
        saved = {dotted(n.func.value) for _, n in self.calls
                 if isinstance(n.func, ast.Attribute) and n.func.attr == "state_dict"}
        made = []
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.value, ast.Call):
                kind = stateful_kind(dotted(node.value.func))
                target = dotted(node.targets[0])
                if kind and target and not target.startswith("."):
                    made.append((kind, target, node))
        if self.trains:
            for kind, target, node in made:
                if target not in saved:
                    self.add("RISK", 1, node, f"`{target}` ({kind}) is created here, but `{target}.state_dict()` "
                             "is never saved. After a restart it starts from scratch.")
        torch_saves = [n for name, n in self.saves if name == "torch.save"]
        only_weights = [n for n in torch_saves if n.args and isinstance(n.args[0], ast.Call)
                        and isinstance(n.args[0].func, ast.Attribute) and n.args[0].func.attr == "state_dict"]
        if torch_saves and len(only_weights) == len(torch_saves) and not self.toolkit and self.trains:
            self.add("RISK", 1, only_weights[0], "The only thing saved is one `state_dict()`. A resume also needs "
                     "the optimiser, the schedule, the epoch counter and the random generators.")
        seeded = bool(self.names & SEED_CALLS) or bool(self.tails & SEED_METHODS)
        if self.trains and seeded and not self.toolkit and not (self.tails & RNG_STATE_METHODS):
            first = next(n for name, n in self.calls if name in SEED_CALLS or last(name) in SEED_METHODS)
            self.add("CHECK", 1, first, "The random generators are seeded, but their state is not in a checkpoint. "
                     "After a restart the random numbers begin again from the seed, so the resumed run differs.")
        for name, n in self.calls:
            if last(name) != "DataLoader":
                continue
            kw = {k.arg: k.value for k in n.keywords if k.arg}
            workers = kw.get("num_workers")
            if workers is None or (isinstance(workers, ast.Constant) and not workers.value):
                continue
            if "worker_init_fn" not in kw:
                self.add("CHECK", 1, n, "`DataLoader` with workers and no `worker_init_fn`. If the data set draws "
                         "NumPy random numbers (augmentation), the workers can all get the same ones, and the "
                         "numbers are not tied to the seed. Seed NumPy in each worker.")
        if self.toolkit and self.trains and made and "on_resume" not in self.keywords:
            fit = next((n for name, n in self.calls if last(name) == "fit"), None)
            if fit is not None and "load_state_dict" not in self.tails:
                self.add("RISK", 5, fit, "`fit()` is called without `on_resume`, and nothing in this file calls "
                         "`load_state_dict`. After a restart the saved values are in `state`, but nothing loads "
                         "them back into the model and the optimiser.")
            elif fit is not None:
                self.add("CHECK", 5, fit, "`fit()` is called without `on_resume`. Make sure the model, the "
                         "optimiser and the schedule are loaded from `state` after a restart.")

    # -- rule 2 ------------------------------------------------------------
    def rule2_atomic_writes(self):
        save_fn_names = set()
        for name, n in self.calls:
            if last(name) == "save_atomic":
                save_fn_names.update(a.id for a in n.args if isinstance(a, ast.Name))
            save_fn_names.update(kw.value.id for kw in n.keywords
                                 if kw.arg == "save_fn" and isinstance(kw.value, ast.Name))
        scopes_with_rename = {self.scope(n) for name, n in self.calls if name in ATOMIC_CALLS}

        def exempt(node):
            scope = self.scope(node)
            if isinstance(scope, ast.Lambda) or scope in scopes_with_rename:
                return True
            return isinstance(scope, ast.FunctionDef) and scope.name in save_fn_names

        for name, n in self.saves:
            if not exempt(n):
                self.add("RISK", 2, n, f"`{name}(...)` writes the file in place. A kill during the write leaves a "
                         "broken file and has already destroyed the previous one. Write to a temporary file and "
                         "`os.replace` it" + (", or use `save_atomic`." if self.toolkit else "."))
        if self.trains or self.toolkit:
            for name, n in self.calls:
                mode = n.args[1] if len(n.args) > 1 else next((kw.value for kw in n.keywords if kw.arg == "mode"), None)
                if name == "open" and isinstance(mode, ast.Constant) and isinstance(mode.value, str) \
                        and "w" in mode.value and "b" in mode.value and not exempt(n):
                    self.add("CHECK", 2, n, "`open(..., \"" + mode.value + "\")` writes a binary file in place. "
                             "If a resume or the results need this file, write a temporary file and `os.replace` it.")
                if name == "json.dump" and not exempt(n):
                    self.add("CHECK", 2, n, "`json.dump(...)` writes in place. If this file marks the run as done "
                             "or holds results, a kill during the write leaves it half written.")

    # -- rule 4 ------------------------------------------------------------
    def rule4_durable_storage(self):
        docstrings = {n.value for n in ast.walk(self.tree) if isinstance(n, ast.Expr)
                      and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)}
        save_args = {a for _, n in self.saves for a in n.args}
        work_dirs = {kw.value for _, n in self.calls for kw in n.keywords if kw.arg in ("work_dir", "root")}
        for node in ast.walk(self.tree):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)) or node in docstrings:
                continue
            text = node.value.strip()
            for pattern, why in EPHEMERAL:
                if pattern.match(text):
                    output = (node in save_args or node in work_dirs or self.parent.get(node) in work_dirs
                              or LOOKS_LIKE_OUTPUT.search(text.lower()))
                    if output:
                        self.add("RISK", 4, node, f"`{text}`: {why}. Checkpoints and results written here are lost.")
                    else:
                        self.add("CHECK", 4, node, f"`{text}`: {why}. Fine for data and caches that can be fetched "
                                 "again, not for checkpoints or results.")
                    break
            else:
                if KAGGLE_WORKING.match(text):
                    self.add("CHECK", 4, node, f"`{text}` is kept only if the session option Persistence is on "
                             "before the session ends.")
                elif RELATIVE_OUT.match(text):
                    self.add("CHECK", 4, node, f"`{text}` is a fixed relative path. On Colab and Kaggle that is "
                             "the machine's own disk. Take the output folder from the command line and point it "
                             "at durable storage.")
        for name, n in self.calls:
            if name in TEMP_CALLS:
                self.add("CHECK", 4, n, f"`{name}` gives a temporary folder. Nothing a resume needs may live there.")

    # -- rule 5 ------------------------------------------------------------
    def rule5_resume(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and dotted(node.iter.func) == "range":
                words = dotted(node.target).lower() + " " + " ".join(dotted(a).lower() for a in node.iter.args)
                if "epoch" not in words:
                    continue
                args = node.iter.args
                if not self.loads:
                    self.add("RISK", 5, node, "The epoch loop always starts at the beginning and nothing in this "
                             "file loads a checkpoint. A restart repeats all finished epochs.")
                elif not self.toolkit and (len(args) == 1 or isinstance(args[0], ast.Constant)):
                    self.add("CHECK", 5, node, "The epoch loop starts at a fixed number. Does it continue from the "
                             "epoch stored in the checkpoint?")
            if isinstance(node, ast.ExceptHandler) and self.inside_loop(node):
                broad = node.type is None or dotted(node.type) in ("Exception", "BaseException")
                if broad and node.body and isinstance(node.body[-1], (ast.Continue, ast.Pass)):
                    self.add("CHECK", 5, node, "Errors are caught and the loop goes on. Let the job die; the "
                             "restart is the recovery, and a swallowed error can hide a broken epoch.")
        for name, n in self.calls:
            tail = last(name)
            if tail == "add_argument" and n.args and isinstance(n.args[0], ast.Constant) \
                    and str(n.args[0].value).startswith("--resume"):
                self.add("CHECK", 5, n, "A resume flag means the restart is a different command. After a "
                         "disconnect the same command must continue by itself.")
            if name == "torch.load" and not any(kw.arg == "weights_only" for kw in n.keywords):
                self.add("CHECK", 5, n, "`torch.load` without `weights_only`. Since PyTorch 2.6 the default refuses "
                         "a full checkpoint that holds more than tensors. For a checkpoint this job wrote itself, "
                         "pass `weights_only=False`.")
            if self.lightning and tail == "fit" and "ckpt_path" not in self.keywords:
                self.add("CHECK", 5, n, "Lightning `fit()` without `ckpt_path`. A restart begins a new run unless "
                         "`ckpt_path` points at the last checkpoint (for example `ckpt_path=\"last\"`).")
            if self.hf_trainer and tail == "train" and "resume_from_checkpoint" not in self.keywords:
                self.add("CHECK", 5, n, "Transformers `train()` without `resume_from_checkpoint`. A restart "
                         "begins again unless it is set.")

    def inside_loop(self, node):
        while node in self.parent:
            node = self.parent[node]
            if isinstance(node, (ast.For, ast.While)):
                return True
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return False
        return False


def notebook_source(path: Path):
    """The code cells of a notebook as one text, and for each line of it (cell number, line in the cell)."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    lines, where = [], []
    count = 0
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        count += 1
        source = cell.get("source", "")
        text = "".join(source) if isinstance(source, list) else source
        first = text.lstrip().split("\n", 1)[0]
        other_language = first.startswith("%%") and first.split()[0] not in PYTHON_CELL_MAGICS
        command = False                               # inside a notebook command that runs over several lines
        for i, line in enumerate(text.split("\n"), 1):
            stripped = line.lstrip()
            if other_language:
                line = ""
            elif command:                             # the rest of a command: an empty line
                command = stripped.rstrip().endswith("\\")
                line = ""
            elif stripped.startswith(("%", "!")):
                # notebook commands are not Python; `pass` keeps an `if` above them valid
                command = stripped.rstrip().endswith("\\")
                line = line[:len(line) - len(stripped)] + "pass"
            lines.append(line)
            where.append((count, i))
    return "\n".join(lines) + "\n", where


def audit_file(path: Path):
    """(findings, error). A finding is a dict with level, rule, file, line, where and message."""
    where = None
    try:
        if path.suffix == ".ipynb":
            source, where = notebook_source(path)
        else:
            source = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source)
    except (SyntaxError, ValueError, OSError) as exc:
        return [], f"could not be read as Python ({type(exc).__name__})"
    out = []
    for level, rule, line, message in Audit(tree).run():
        spot = f"line {line}"
        if where and 0 < line <= len(where):
            spot = f"cell {where[line - 1][0]}, line {where[line - 1][1]}"
        out.append({"level": level, "rule": rule, "file": str(path), "line": line, "where": spot,
                    "message": message})
    return out, None


def collect(paths):
    files = []
    for p in map(Path, paths):
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.suffix in (".py", ".ipynb") and f.is_file() and f.name not in OWN_FILES \
                        and not (set(f.relative_to(p).parts[:-1]) & SKIP_DIRS):
                    files.append(f)
        else:
            sys.exit(f"perennial audit: no such file or folder: {p}")
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Point at what a vanished machine would break in training code.")
    ap.add_argument("paths", nargs="*", default=["."], help="files and folders (default: the current folder)")
    ap.add_argument("--json", action="store_true", help="print the findings as JSON")
    ap.add_argument("--strict", action="store_true", help="exit code 1 if there is at least one RISK")
    args = ap.parse_args(argv)

    files = collect(args.paths)
    findings, unread = [], []
    for f in files:
        found, error = audit_file(f)
        findings += found
        if error:
            unread.append((str(f), error))
    risks = sum(f["level"] == "RISK" for f in findings)
    checks = len(findings) - risks

    if args.json:
        print(json.dumps({"files_read": len(files) - len(unread), "risk": risks, "check": checks,
                          "findings": findings, "unread": [{"file": f, "reason": r} for f, r in unread],
                          "not_covered": NOT_COVERED}, indent=2))
    else:
        with_findings = sorted({f["file"] for f in findings})
        print(f"perennial audit: {len(files) - len(unread)} file(s) read, {len(with_findings)} with findings")
        for name in with_findings:
            print(f"\n{name}")
            for f in findings:
                if f["file"] == name:
                    print(f"  {f['level']:5s}  rule {f['rule']}  {f['where']}: {f['message']}")
        for name, reason in unread:
            print(f"\n{name}: {reason}")
        print(f"\nSummary: {risks} RISK, {checks} CHECK")
        if not findings:
            print("No finding is not a pass: this script reads names and patterns only.")
        print(NOT_COVERED)
    return 1 if args.strict and risks else 0


if __name__ == "__main__":
    sys.exit(main())
```
