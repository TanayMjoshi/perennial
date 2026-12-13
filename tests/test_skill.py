"""The skill folder, the plugin manifest and the marketplace manifest.

The format rules checked here are those of the Agent Skills specification
(agentskills.io/specification) and of the Claude Code plugin reference, as
read on 10 Dec 2026. The official tools say the same:
    skills-ref validate skills/resumable-training
    claude plugin validate . --strict
"""
import json
import re
import subprocess
import sys
import textwrap

import pytest

yaml = pytest.importorskip("yaml")

import perennial

SKILL_NAME = "resumable-training"
SPEC_KEYS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}


@pytest.fixture
def skill(repo):
    return repo / "skills" / SKILL_NAME


def front_matter(skill):
    text = (skill / "SKILL.md").read_text()
    assert text.startswith("---\n")
    head, body = text[4:].split("\n---\n", 1)
    return yaml.safe_load(head), body


# ------------------------------------------------------------------ format
def test_skill_md_follows_the_agent_skills_specification(skill):
    meta, body = front_matter(skill)
    assert set(meta) <= SPEC_KEYS, "only keys of the open specification, so every tool accepts it"
    name = meta["name"]
    assert name == skill.name == SKILL_NAME
    assert 1 <= len(name) <= 64
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name)
    assert 1 <= len(meta["description"]) <= 1024
    assert len(meta.get("compatibility", "x")) <= 500
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in meta["metadata"].items())
    assert len(body.splitlines()) < 500


def test_every_file_named_in_skill_md_exists(skill):
    _, body = front_matter(skill)
    named = set(re.findall(r"`((?:scripts|assets|references)/[\w./-]+)`", body))
    assert named, "SKILL.md should point at its bundled files"
    for rel in named:
        assert (skill / rel).is_file(), rel


def test_generated_files_are_up_to_date(repo):
    r = subprocess.run([sys.executable, str(repo / "tools" / "sync_skill.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_notebook_template_is_a_notebook_with_the_template_job(skill):
    nb = json.loads((skill / "assets" / "colab_template.ipynb").read_text())
    assert nb["nbformat"] == 4
    assert all(c["cell_type"] in ("markdown", "code") for c in nb["cells"])
    sources = ["".join(c["source"]) for c in nb["cells"]]
    template = (skill / "assets" / "train_template.py").read_text()
    assert any(s == "%%writefile /content/train.py\n" + template.rstrip("\n") for s in sources)
    assert any("crash_test.py" in s and "{{out}}" in s for s in sources)


def test_manifests_and_versions_agree(repo, skill):
    plugin = json.loads((repo / ".claude-plugin" / "plugin.json").read_text())
    market = json.loads((repo / ".claude-plugin" / "marketplace.json").read_text())
    meta, _ = front_matter(skill)

    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", plugin["name"])
    assert {"name", "owner", "plugins"} <= set(market) and market["owner"]["name"]
    entry, = market["plugins"]
    assert entry["name"] == plugin["name"]
    assert entry["source"] == "./"               # the plugin is this repository
    assert (repo / "skills" / SKILL_NAME / "SKILL.md").is_file()   # where a plugin keeps skills

    assert plugin["version"] == meta["metadata"]["version"] == perennial.__version__


def test_plugin_icon_is_a_square_png_of_the_size_the_directory_asks_for(repo):
    # square PNG, 512 to 2048 pixels per side, under 2 MB (claude plugin validate, Dec 2026)
    data = (repo / ".claude-plugin" / "icon.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    assert width == height and 512 <= width <= 2048
    assert len(data) < 2 * 1024 * 1024


# ------------------------------------------------------------------ the crash test itself
GOOD_JOB = """
    import os, random, sys
    from perennial import CheckpointedTrainer
    CRASH_AT = int(os.environ.get("CRASH_AT", "0"))
    random.seed(0)
    def one_epoch(epoch, state):
        if CRASH_AT and epoch == CRASH_AT:
            os._exit(1)
        state["total"] += random.random()
        return {"total": state["total"]}
    CheckpointedTrainer(sys.argv[1], max_epochs=6).fit({"total": 0.0}, one_epoch)
"""
# the same job, but the running total lives outside the checkpointed state
BROKEN_JOB = GOOD_JOB.replace('state["total"] += random.random()',
                              'TOTAL[0] += random.random(); state["total"] = TOTAL[0]'
                              ).replace("random.seed(0)", "random.seed(0); TOTAL = [0.0]")


def crash_test(skill, tmp_path, *cmd, crash_at=3):
    return subprocess.run(
        [sys.executable, str(skill / "scripts" / "crash_test.py"), "--crash-at", str(crash_at),
         "--work", str(tmp_path / "work"), "--", sys.executable, *cmd],
        capture_output=True, text=True, timeout=600)


def test_crash_test_passes_a_resumable_job(skill, tmp_path):
    job = tmp_path / "job.py"
    job.write_text(textwrap.dedent(GOOD_JOB))
    r = crash_test(skill, tmp_path, str(job), "{out}")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PASS" in r.stdout


def test_crash_test_catches_state_that_is_not_checkpointed(skill, tmp_path):
    job = tmp_path / "job.py"
    job.write_text(textwrap.dedent(BROKEN_JOB))
    r = crash_test(skill, tmp_path, str(job), "{out}")
    assert r.returncode == 1
    assert "results.json differs" in r.stdout


def test_crash_test_catches_a_job_that_ignores_crash_at(skill, tmp_path):
    job = tmp_path / "job.py"
    job.write_text(textwrap.dedent(GOOD_JOB).replace("if CRASH_AT and", "if False and"))
    r = crash_test(skill, tmp_path, str(job), "{out}")
    assert r.returncode == 1
    assert "finished normally" in r.stdout


@pytest.mark.parametrize("extra", [[], ["--epochs", "40", "--patience", "2"]],
                         ids=["full length", "early stopping"])
def test_pytorch_template_passes_its_own_crash_test(skill, tmp_path, extra):
    pytest.importorskip("torch")
    r = crash_test(skill, tmp_path, str(skill / "assets" / "train_template.py"),
                   "--out", "{out}", *extra)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "2 file(s) identical" in r.stdout     # results.json and best_model.pt


# ---------------------------------------------------------------------------
# The edition for the plugin directory (directory-plugin/): Markdown only
# ---------------------------------------------------------------------------

DIRECTORY_SUFFIXES = {".md", ".json", ".png"}          # plus the LICENSE file


@pytest.fixture()
def directory(repo):
    return repo / "directory-plugin"


def code_block(path):
    """The single code block of a reference file, as the text of a file."""
    blocks = re.findall(r"^```python\n(.*?)^```$", path.read_text(), flags=re.S | re.M)
    assert len(blocks) == 1, f"{path.name} must hold exactly one code block"
    return blocks[0]


def test_directory_edition_holds_only_files_the_directory_accepts(directory):
    files = [p for p in directory.rglob("*") if p.is_file()]
    assert files, "directory-plugin/ is missing; run tools/sync_skill.py"
    for p in files:
        assert p.suffix in DIRECTORY_SUFFIXES or p.name == "LICENSE", p
        if p.suffix != ".png":
            assert not p.read_text().startswith("#!"), p
    text_size = sum(p.stat().st_size for p in files if p.suffix != ".png")
    assert text_size < 500 * 1024
    assert json.loads((directory / ".claude-plugin" / "plugin.json").read_text())["name"]


def test_directory_edition_code_blocks_are_the_real_files(repo, skill, directory):
    refs = directory / "skills" / SKILL_NAME / "references"
    pairs = {"toolkit.md": repo / "src" / "perennial.py",
             "crash-test.md": skill / "scripts" / "crash_test.py",
             "train-template.md": skill / "assets" / "train_template.py"}
    for name, source in pairs.items():
        assert code_block(refs / name).rstrip() == source.read_text().rstrip(), name


def test_directory_edition_skill_names_only_files_it_has(directory):
    folder = directory / "skills" / SKILL_NAME
    text = (folder / "SKILL.md").read_text()
    named = set(re.findall(r"`(references/[\w.-]+)`", text))
    assert len(named) == 4
    for rel in named:
        assert (folder / rel).is_file(), rel
    assert "scripts/" not in text and "assets/" not in text


def test_directory_edition_readme_is_long_enough_and_says_what_data_it_sends(directory):
    text = (directory / "README.md").read_text()
    prose = re.sub(r"```.*?```", "", text, flags=re.S)
    assert len(prose.split()) >= 40                    # the directory counts words outside code
    assert "What data it sends" in text


def test_directory_edition_written_out_passes_the_crash_test(directory, tmp_path):
    """Do what the skill tells the assistant: write the blocks to files, run the test."""
    pytest.importorskip("torch")
    refs = directory / "skills" / SKILL_NAME / "references"
    job = tmp_path / "job"
    job.mkdir()
    for name, target in {"toolkit.md": "perennial.py", "crash-test.md": "crash_test.py",
                         "train-template.md": "train.py"}.items():
        (job / target).write_text(code_block(refs / name))
    r = subprocess.run([sys.executable, "crash_test.py", "--crash-at", "3", "--work", str(tmp_path / "w"),
                        "--", sys.executable, "train.py", "--out", "{out}"],
                       cwd=job, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PASS" in r.stdout


# Words the automatic policy check of the directory refused on 10 Dec 2026 (it
# matches words, so harmless text counts too). Web addresses may stay in the
# top-level README and in the link fields of plugin.json.
POLICY_WORDS = re.compile(r"install|\bpip\b|\bnpm\b|\bconda\b|download|wget|curl|\$[A-Za-z_{ ]", re.I)
WEB_ADDRESS = re.compile(r"https?://|www\.|\b[a-z0-9-]+\.(com|org|net|io|ai|dev)\b|[\w.-]+@[\w-]+\.\w+", re.I)


def test_directory_edition_keeps_to_the_wording_rules_of_the_directory(directory):
    for p in sorted(directory.rglob("*")):
        if not p.is_file() or p.suffix == ".png" or p.name == "LICENSE":
            continue
        text = p.read_text()
        rel = p.relative_to(directory).as_posix()
        assert not POLICY_WORDS.search(text), (rel, POLICY_WORDS.search(text).group(0))
        if rel not in ("README.md", ".claude-plugin/plugin.json"):
            assert not WEB_ADDRESS.search(text), (rel, WEB_ADDRESS.search(text).group(0))
