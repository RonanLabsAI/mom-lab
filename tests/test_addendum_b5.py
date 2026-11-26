"""Amendment 1 (block B5): every B5 job is a copy of a B1-B4 job, changed only where the card says."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("jobs", ROOT / "scripts/addendum/jobs.py")
J = importlib.util.module_from_spec(spec)
spec.loader.exec_module(J)
MAIN = {j["run"]: j for j in J.read_jobs(ROOT / "configs/addendum/addendum_jobs.txt")}
B5 = J.read_jobs(ROOT / "configs/addendum/addendum_jobs_b5.txt")
ALLOWED = {"block", "run", "route", "smoke", "src", "gseed", "greedy", "from"}
SAMPLED = {r for r, j in MAIN.items() if j["kind"] == "gen" and (J.is_on(j, "think") or int(j.get("n", "1")) > 1)}


def test_validates():
    assert J.validate(B5) == []
    assert all(j["block"] == "B5" for j in B5)


def test_copies_only_change_allowed_keys():
    for j in B5:
        s = MAIN[j["src"]]
        diff = {k for k in set(j) | set(s) if j.get(k) != s.get(k)}
        assert diff <= ALLOWED, (j["run"], diff - ALLOWED)
        if j["kind"] == "gen":
            assert j["route"] == s["route"].replace("research-mom-add-", "research-mom-addR-")


def test_seed1_covers_every_sampled_arm_and_only_seed_changes():
    g1 = {j["src"]: j for j in B5 if "-g1" in j["run"] and j["kind"] == "gen"}
    assert set(g1) == SAMPLED
    for src, j in g1.items():
        assert j["gseed"] == "1" and MAIN[src]["gseed"] == "0"


def test_repeats_keep_seed_zero():
    for j in B5:
        if j["kind"] == "gen" and "-g1" not in j["run"]:
            assert j.get("gseed", "0") == "0" and j["run"] == "r-" + j["src"]


def test_selections_use_b5_inputs():
    runs = {j["run"] for j in B5}
    for j in B5:
        if j["kind"] == "select":
            g, s = j["from"].split(",")
            assert g in runs and s in runs and "-g1" in s and "-g1" not in g


def test_no_grammar_no_parity_ids():
    assert not any(J.is_on(j, "grammar") for j in B5)
    assert not any(j["run"] in MAIN for j in B5)


def test_gen_args_seed_and_hardware():
    j = next(x for x in B5 if x["run"] == "r-rules-qwen3-32b-think-schema-g1")
    a = J.gen_args(j, py="py", wt=ROOT, main=Path("/M"), router="http://r/v1", keyfile="k", smoke=False,
                   hardware="RTX PRO 6000 batch-invariant (Station RIGHT)")
    assert a[a.index("--seed") + 1] == "1" and a[a.index("--step") + 1] == "addB5"
    assert a[a.index("--hardware") + 1].endswith("(Station RIGHT)")


def test_routes_documented():
    y = (ROOT / "docs/addendum/litellm-routes.yaml").read_text()
    block = y.split("# >>> research-mom-addR ", 1)[1].split("# <<< research-mom-addR", 1)[0]
    for r in {j["route"] for j in B5 if j["kind"] == "gen"}:
        lines = block.splitlines()
        line = next(l for l in lines if f"model_name: {r}" in l)
        nxt = lines[lines.index(line) + 1]
        assert "drop_params: false" in nxt and ":8692/v1" in nxt


def test_weights_manifest_present():
    m = (ROOT / "configs/addendum/b5_weights.sha256").read_text().splitlines()
    assert len(m) == 55 and sum(".safetensors" in l for l in m) == 31
