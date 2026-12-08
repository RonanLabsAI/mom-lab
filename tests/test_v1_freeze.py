import hashlib, importlib.util, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "scripts" / "v1" / "freeze_v1.py"
CARD_REL = "preregs/2026-11-27-v1-granite.md"

def load():
    spec = importlib.util.spec_from_file_location("freeze_v1", FREEZE)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def make_repo(tmp: Path) -> Path:
    (tmp / "preregs").mkdir(parents=True); (tmp / CARD_REL).write_text("# v1 card\n")
    for d in ["scripts/v1", "configs/v1", "configs/queues", "tests", "artifacts", "results", "logs/queue", "train"]:
        (tmp / d).mkdir(parents=True, exist_ok=True)
    (tmp / "train/train.py").write_text("x=1\n"); (tmp / "scripts/trainq.py").write_text("x=1\n")
    (tmp / "scripts/memory_report.py").write_text("x=1\n")
    for n in ["audit_data", "match_tpu", "trainer_smoke", "make_queues", "freeze_v1"]:
        (tmp / f"scripts/v1/{n}.py").write_text("x=1\n")
    (tmp / "configs/v1/models.json").write_text("{}\n")
    (tmp / "configs/queues/v1lr.jsonl").write_text("{}\n")
    (tmp / "tests/test_v1_dummy.py").write_text("def test_dummy():\n    pass\n")
    return tmp

def run_cli(root, *args):
    env = dict(os.environ); env["V1_ROOT"] = str(root)
    return subprocess.run([sys.executable, str(FREEZE), *args], capture_output=True, text=True, env=env, cwd=str(root))

def test_refusals(tmp_path):
    root = make_repo(tmp_path / "a"); (root / "results/v1-x").mkdir()
    assert run_cli(root, "--stage", "card").returncode == 1
    root = make_repo(tmp_path / "b"); (root / "logs/queue/v1lr.state.json").write_text("{}")
    assert run_cli(root, "--stage", "card").returncode == 1
    root = make_repo(tmp_path / "c"); (root / "results/v1gen-x").mkdir()
    assert run_cli(root, "--stage", "eval").returncode == 1
    root = make_repo(tmp_path / "d"); (root / "results/v1test-x").mkdir()
    assert run_cli(root, "--stage", "dev").returncode == 1
    # eval refusal does not block card pattern semantics: v1gen also matches results/v1* for card
    assert run_cli(root, "--stage", "card").returncode == 1

def test_manifest_and_freeze_ok_detects_edit(tmp_path):
    root = make_repo(tmp_path)
    assert run_cli(root, "--stage", "card").returncode == 0
    man = root / "artifacts/V1_FREEZE.sha256"; text = man.read_text()
    for rel in [CARD_REL, "train/train.py", "scripts/trainq.py", "scripts/memory_report.py",
                "scripts/v1/audit_data.py", "configs/v1/models.json", "configs/queues/v1lr.jsonl", "tests/test_v1_dummy.py"]:
        assert rel in text, rel
    for line in text.splitlines():
        if line and not line.startswith("#"):
            digest, rel = line.split("  ", 1)
            assert hashlib.sha256((root / rel).read_bytes()).hexdigest() == digest
    m = load(); assert m.freeze_ok("card", root=root)
    (root / CARD_REL).write_text("# edited\n"); assert not m.freeze_ok("card", root=root)

def test_empty_stage_and_fix_overlay(tmp_path):
    root = make_repo(tmp_path); m = load()
    assert run_cli(root, "--stage", "card").returncode == 0
    assert run_cli(root, "--stage", "eval").returncode == 0
    assert m.freeze_ok("eval", root) and not m.freeze_ok("dev", root)
    (root / "results/v1gen-x").mkdir()
    f = root / "scripts/v1/audit_data.py"; f.write_text("x=2\n")
    assert not m.freeze_ok("eval", root)
    assert m.freeze_fix(1, "", root) == 1
    assert m.freeze_fix(1, "deviation 1", root) == 0
    assert m.freeze_ok("eval", root)
    assert m.freeze_fix(1, "again", root) == 1

def test_later_stage_supersedes_fix(tmp_path):
    root = make_repo(tmp_path); m = load()
    assert m.freeze("card", root) == 0 and m.freeze("eval", root) == 0
    f = root / "scripts/v1/audit_data.py"; f.write_text("x=2\n")
    assert m.freeze_fix(1, "d1", root) == 0
    time.sleep(1.1); f.write_text("x=3\n")
    assert m.freeze("dev", root) == 0
    assert m.freeze_ok("dev", root)
