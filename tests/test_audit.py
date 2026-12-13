"""The audit: the script (src/perennial_audit.py) and the skill that uses it (skills/audit/)."""
import ast
import json
import re
import subprocess
import sys
import textwrap

import pytest

import perennial
import perennial_audit

SPEC_KEYS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}

FRAGILE = """
    import argparse, json
    import torch
    from torch.utils.data import DataLoader

    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")

    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 10)
    scaler = torch.cuda.amp.GradScaler()
    loader = DataLoader([], batch_size=8, shuffle=True, num_workers=4)

    for epoch in range(100):
        for x, y in loader:
            try:
                loss = ((model(x) - y) ** 2).mean()
                loss.backward()
                optimizer.step()
            except Exception:
                continue
        scheduler.step()
        torch.save(model.state_dict(), "/content/checkpoints/model.pt")

    with open("checkpoints/results.json", "w") as fh:
        json.dump({"loss": 0.1}, fh)
"""

# A hand-written loop that keeps all five rules, without the toolkit.
CAREFUL = """
    import os, sys
    import torch

    def save(obj, path):
        tmp = path + ".tmp"
        torch.save(obj, tmp)
        os.replace(tmp, path)

    def main(out):
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        start = 0
        ck = os.path.join(out, "ckpt.pt")
        if os.path.exists(ck):
            c = torch.load(ck, weights_only=False)
            model.load_state_dict(c["model"])
            opt.load_state_dict(c["opt"])
            torch.set_rng_state(c["rng"])
            start = c["epoch"] + 1
        for epoch in range(start, 10):
            loss = model(torch.randn(8, 4)).pow(2).mean()
            loss.backward()
            opt.step()
            save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                  "rng": torch.get_rng_state()}, ck)

    main(sys.argv[1])
"""


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(textwrap.dedent(text))
    return p


def found(path):
    findings, error = perennial_audit.audit_file(path)
    assert error is None
    return findings


def has(findings, level, rule, line, word):
    return any(f["level"] == level and f["rule"] == rule and f["line"] == line and word in f["message"]
               for f in findings)


# ------------------------------------------------------------------ the script
def test_fragile_loop_gets_every_expected_finding(tmp_path):
    f = found(write(tmp_path, "train.py", FRAGILE))
    assert has(f, "RISK", 1, 11, "`optimizer` (optimiser)")
    assert has(f, "RISK", 1, 12, "`scheduler` (learning-rate schedule)")
    assert has(f, "RISK", 1, 13, "`scaler` (gradient scaler)")
    assert has(f, "RISK", 1, 25, "only thing saved")
    assert has(f, "RISK", 2, 25, "torch.save")
    assert has(f, "RISK", 4, 25, "/content")
    assert has(f, "RISK", 5, 16, "epoch loop")
    assert has(f, "CHECK", 1, 9, "seeded")
    assert has(f, "CHECK", 1, 14, "worker_init_fn")
    assert has(f, "CHECK", 2, 28, "json.dump")
    assert has(f, "CHECK", 4, 27, "relative")
    assert has(f, "CHECK", 5, 7, "resume flag")
    assert has(f, "CHECK", 5, 22, "Errors are caught")
    assert len(f) == 13, [(x["level"], x["rule"], x["line"]) for x in f]


def test_careful_loop_without_the_toolkit_has_no_finding(tmp_path):
    assert found(write(tmp_path, "train.py", CAREFUL)) == []


def test_each_repair_removes_its_finding(tmp_path):
    def n(text, word):
        return sum(word in f["message"] for f in found(write(tmp_path, "t.py", text)))
    base = textwrap.dedent(FRAGILE)
    assert n(base, "/content") == 1
    assert n(base.replace('"/content/checkpoints/model.pt"', 'os.path.join(out, "model.pt")'), "/content") == 0
    assert n(base.replace("/content/checkpoints", "/content/drive/MyDrive/run"), "Colab's own disk") == 0
    assert n(base, "worker_init_fn") == 1
    assert n(base.replace("num_workers=4", "num_workers=4, worker_init_fn=seed_worker"), "worker_init_fn") == 0
    assert n(base.replace("num_workers=4", "num_workers=0"), "worker_init_fn") == 0
    saved_all = base.replace('torch.save(model.state_dict(), "/content/checkpoints/model.pt")',
                             'torch.save({"m": model.state_dict(), "o": optimizer.state_dict(), '
                             '"s": scheduler.state_dict(), "a": scaler.state_dict()}, path)')
    assert n(base, "is never saved") == 3
    assert n(saved_all, "is never saved") == 0
    assert n(saved_all, "only thing saved") == 0
    assert n(saved_all, "writes the file in place") == 1           # still not atomic


def test_data_on_the_local_disk_is_a_check_and_not_a_risk(tmp_path):
    text = """
        import torch
        data = torch.load("/content/data/train.pt", weights_only=True)
        model = torch.nn.Linear(4, 1)
        model(data).sum().backward()
    """
    f = found(write(tmp_path, "t.py", text))
    assert [(x["level"], x["rule"]) for x in f] == [("CHECK", 4)]


def test_torch_load_without_weights_only_is_flagged(tmp_path):
    text = CAREFUL.replace("torch.load(ck, weights_only=False)", "torch.load(ck)")
    f = found(write(tmp_path, "t.py", text))
    assert len(f) == 1 and has(f, "CHECK", 5, 17, "weights_only")


def test_toolkit_job_without_on_resume_is_a_risk(tmp_path, repo):
    template = (repo / "skills" / "resumable-training" / "assets" / "train_template.py").read_text()
    assert found(write(tmp_path, "ok.py", template)) == []
    broken = re.sub(r",\s*on_resume=\w+", "", template)
    assert broken != template
    f = found(write(tmp_path, "broken.py", broken))
    assert any(x["rule"] == 5 and "on_resume" in x["message"] for x in f)
    nothing_loaded = re.sub(r"\w+\.load_state_dict\(", "ignore(", broken)
    f = found(write(tmp_path, "worse.py", nothing_loaded))
    assert any(x["level"] == "RISK" and "on_resume" in x["message"] for x in f)


def test_files_that_do_not_train_are_left_alone(tmp_path):
    text = """
        import json
        with open("/tmp/report.json", "w") as fh:
            json.dump({"a": 1}, fh)
        for epoch in range(3):
            print(epoch)
    """
    assert found(write(tmp_path, "report.py", text)) == []


def test_notebook_findings_name_the_cell(tmp_path):
    cells = [{"cell_type": "markdown", "source": ["# title"]},
             {"cell_type": "code", "source": ["!nvidia-smi\n", "%matplotlib inline\n", "import torch\n"]},
             {"cell_type": "code", "source": "model = torch.nn.Linear(4, 1)\nloss = model(torch.ones(4)).sum()\n"
                                             "loss.backward()\ntorch.save(model, '/tmp/model.pt')\n"}]
    nb = tmp_path / "job.ipynb"
    nb.write_text(json.dumps({"cells": cells, "nbformat": 4}))
    f = found(nb)
    assert {x["where"] for x in f} == {"cell 2, line 4"}
    assert {(x["level"], x["rule"]) for x in f} == {("RISK", 2), ("RISK", 4)}


def test_notebook_commands_do_not_break_the_reading(tmp_path):
    cells = [{"cell_type": "code", "source": "%%writefile /content/job.py\nthis is not python (\n"},
             {"cell_type": "code", "source": "%%time\nimport os, torch\nif not os.path.exists('x'):\n"
                                             "    !python setup.py \\\n        --fast \\\n        --quiet\n"
                                             "model = torch.nn.Linear(4, 1)\nmodel(torch.ones(4)).sum().backward()\n"
                                             "torch.save(model, 'm.pt')\n"}]
    nb = tmp_path / "job.ipynb"
    nb.write_text(json.dumps({"cells": cells, "nbformat": 4}))
    f = found(nb)
    assert [(x["level"], x["rule"], x["where"]) for x in f] == [("RISK", 2, "cell 2, line 9")]


def test_a_file_that_is_not_python_is_reported_and_not_fatal(tmp_path):
    bad = write(tmp_path, "broken.py", "def f(:\n")
    findings, error = perennial_audit.audit_file(bad)
    assert findings == [] and "could not be read" in error
    r = subprocess.run([sys.executable, "-m", "perennial_audit", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0 and "could not be read as Python" in r.stdout


def test_the_repository_itself(repo):
    """The examples and the template built on the toolkit are clean; the fragile example is not."""
    out = {}
    for f in perennial_audit.collect([str(repo / "examples"), str(repo / "skills"), str(repo / "src")]):
        out[f.name] = found(f)
    assert out.pop("fragile_train.py")
    assert out and all(v == [] for v in out.values()), {k: v for k, v in out.items() if v}


def run_cli(*args, cwd=None):
    return subprocess.run([sys.executable, "-m", "perennial_audit", *args], capture_output=True, text=True, cwd=cwd)


def test_command_line(repo, tmp_path):
    fragile = str(repo / "examples" / "fragile_train.py")
    r = run_cli(fragile)
    assert r.returncode == 0                       # a report, not a gate, unless --strict
    assert "Summary: 6 RISK, 1 CHECK" in r.stdout and "rule 3" in r.stdout
    assert run_cli("--strict", fragile).returncode == 1
    assert run_cli("--strict", str(repo / "examples" / "pytorch_reference.py")).returncode == 0
    data = json.loads(run_cli("--json", fragile).stdout)
    assert data["risk"] == 6 and data["check"] == 1 and data["files_read"] == 1
    assert {"level", "rule", "file", "line", "where", "message"} == set(data["findings"][0])
    write(tmp_path, "train.py", FRAGILE)
    (tmp_path / ".venv").mkdir()
    write(tmp_path / ".venv", "other.py", FRAGILE)
    r = run_cli(cwd=tmp_path)                      # no path: the current folder, without environments
    assert "1 file(s) read" in r.stdout
    assert "no such file or folder" in run_cli(str(tmp_path / "missing")).stderr


def test_clean_output_does_not_claim_a_pass(repo):
    r = run_cli(str(repo / "examples" / "pytorch_reference.py"))
    assert "No finding is not a pass" in r.stdout
    assert "PASS" not in r.stdout


def test_readme_shows_the_real_output(repo):
    """Every line of the sample in the README is the start of a real output line."""
    readme = (repo / "README.md").read_text()
    sample = re.search(r"```text\n(perennial audit: .*?)```", readme, flags=re.S).group(1)
    real = run_cli("examples/fragile_train.py", cwd=repo).stdout
    for line in filter(None, sample.splitlines()):
        assert line.rstrip(" .").rstrip() in real, line


def test_script_uses_the_standard_library_only(repo):
    tree = ast.parse((repo / "src" / "perennial_audit.py").read_text())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module.split(".")[0])
    assert mods <= {"__future__", "argparse", "ast", "json", "re", "sys", "pathlib"}


# ------------------------------------------------------------------ the skill
@pytest.fixture
def skill(repo):
    return repo / "skills" / "audit"


def front_matter(path):
    yaml = pytest.importorskip("yaml")
    text = path.read_text()
    assert text.startswith("---\n")
    head, body = text[4:].split("\n---\n", 1)
    return yaml.safe_load(head), body


def test_skill_md_follows_the_agent_skills_specification(skill):
    meta, body = front_matter(skill / "SKILL.md")
    assert set(meta) <= SPEC_KEYS
    assert meta["name"] == skill.name == "audit"        # the command is /perennial:audit
    assert 1 <= len(meta["description"]) <= 1024
    assert len(meta.get("compatibility", "x")) <= 500
    assert meta["metadata"]["version"] == perennial.__version__
    assert len(body.splitlines()) < 500
    for rel in set(re.findall(r"`((?:scripts|assets|references)/[\w./-]+)`", body)):
        assert (skill / rel).is_file(), rel


def test_skill_says_it_changes_nothing_and_names_what_the_script_cannot_see(skill):
    _, body = front_matter(skill / "SKILL.md")
    assert "changes no file" in body and "Do not edit files" in body
    assert "What the script cannot see" in body and "Rule 3, all of it" in body
    assert "kill-and-resume" in body


def test_skill_copy_of_the_script_is_the_real_one(repo, skill):
    assert (skill / "scripts" / "perennial_audit.py").read_text() == (repo / "src" / "perennial_audit.py").read_text()


def test_directory_edition_of_the_skill(repo):
    folder = repo / "directory-plugin" / "skills" / "audit"
    meta, body = front_matter(folder / "SKILL.md")
    assert meta["name"] == "audit"
    assert "scripts/" not in body
    named = set(re.findall(r"`(references/[\w.-]+)`", body))
    assert named == {"references/audit-script.md"}
    blocks = re.findall(r"^```python\n(.*?)^```$", (folder / "references" / "audit-script.md").read_text(),
                        flags=re.S | re.M)
    assert len(blocks) == 1
    assert blocks[0].rstrip() == (repo / "src" / "perennial_audit.py").read_text().rstrip()
