"""Tests for the Runner: reproducible cross-envelope variance (m1 gate)."""

from __future__ import annotations

import json

import pytest

from envelcost.runner import (
    DEFAULT_HARNESSES,
    VARIANCE_FLOOR,
    VARIANCE_GATE_MULTIPLIER,
    Runner,
)


@pytest.fixture
def runner(tmp_path):
    # Use a per-test store so the repo never carries benchmark state in git.
    return Runner(store_dir=tmp_path / ".envelcost")


def test_loads_five_canonical_tasks(runner):
    assert len(runner.tasks.tasks) == 5
    ids = [t.task_id for t in runner.tasks.tasks]
    assert all(i.startswith("swe-bench-mini-") for i in ids)


def test_run_task_native_is_baseline(runner):
    prof = runner.run_task("swe-bench-mini-001", "deepseek-native")
    assert prof.harness == "deepseek-native"
    assert prof.multiplier_vs_baseline == 1.0
    assert prof.envelope_overhead_tokens == 0


def test_run_task_openai_exceeds_two_x(runner):
    """The load-bearing m1 assertion: openai-shape > 2x native on this task."""
    prof = runner.run_task("swe-bench-mini-001", "openai-shape")
    assert prof.multiplier_vs_baseline > VARIANCE_GATE_MULTIPLIER


def test_run_benchmark_produces_grid(runner):
    profiles = runner.run_benchmark(harnesses=DEFAULT_HARNESSES)
    # 5 tasks × 2 harnesses.
    assert len(profiles) == 10
    harnesses = {p.harness for p in profiles}
    assert harnesses == set(DEFAULT_HARNESSES)
    tasks = {p.task_id for p in profiles}
    assert len(tasks) == 5


def test_variance_report_m1_gate_passes(runner):
    """mvp_plan §8 kill #1: >2x on >=3/5 tasks (done bar); >=1.5x floor held.

    This is the falsifiable core of the product — if this test goes red, the
    whole thesis is falsified and the build halts (see DRIFT_REPORT protocol).
    """
    profiles = runner.run_benchmark(harnesses=DEFAULT_HARNESSES)
    vr = runner.variance_report(profiles)
    assert vr.task_count == 5
    assert vr.tasks_above_gate >= 3, (
        f"m1 gate FAILED: only {vr.tasks_above_gate}/5 tasks above 2.0x — "
        "core thesis falsified"
    )
    assert vr.floor_passed is True
    assert vr.gate_passed is True


def test_variance_report_per_task_keys(runner):
    profiles = runner.run_benchmark(harnesses=DEFAULT_HARNESSES)
    vr = runner.variance_report(profiles)
    for tid, mults in vr.per_task_multiplier.items():
        assert "deepseek-native" in mults
        assert "openai-shape" in mults
        assert mults["deepseek-native"] == 1.0
        assert mults["openai-shape"] >= VARIANCE_FLOOR


def test_profiles_persist_to_store(runner):
    profiles = runner.run_benchmark(harnesses=DEFAULT_HARNESSES)
    loaded = runner.load_profiles()
    assert len(loaded) == len(profiles)
    assert {p.task_id for p in loaded} == {p.task_id for p in profiles}


def test_three_envelope_benchmark_includes_claude_code(runner):
    harnesses = ("deepseek-native", "openai-shape", "claude-code-cliproxy")
    profiles = runner.run_benchmark(harnesses=harnesses)
    assert len(profiles) == 15
    cc = [p for p in profiles if p.harness == "claude-code-cliproxy"]
    assert cc
    # claude-code-cliproxy is strictly heavier than openai-shape (extra scaffold).
    openai_map = {
        p.task_id: p.multiplier_vs_baseline
        for p in profiles
        if p.harness == "openai-shape"
    }
    for p in cc:
        assert p.multiplier_vs_baseline >= openai_map[p.task_id]


def test_single_harness_variance_report_skips_kill_gate(runner):
    """fix-single-harness-run-falsifies-thesis: a single-harness (baseline-only)
    run cannot evaluate cross-envelope variance, so the m1 kill gate must be
    SKIPPED — not tripped. Previously peak=1.0 for every task made floor_passed
    False and the CLI falsified the thesis + exit(1)."""
    profiles = runner.run_benchmark(harnesses=("deepseek-native",))
    assert len(profiles) == 5
    vr = runner.variance_report(profiles)
    assert vr.harnesses == ("deepseek-native",)
    assert len(vr.harnesses) < 2
    assert vr.floor_evaluable is False
    # gate is held (skipped), NOT broken — the thesis is not falsified.
    assert vr.floor_passed is True
    # to_dict surfaces the new flag so reports/JSON stay self-describing.
    assert vr.to_dict()["floor_evaluable"] is False


def test_two_harness_variance_report_evaluates_kill_gate(runner):
    """With >=2 harnesses the kill gate is evaluable and the m1 floor holds
    (openai-shape > 1.5x on every task) — guarding against the skip logic
    accidentally neutering the real gate."""
    profiles = runner.run_benchmark(harnesses=DEFAULT_HARNESSES)
    vr = runner.variance_report(profiles)
    assert len(vr.harnesses) == 2
    assert vr.floor_evaluable is True
    assert vr.floor_passed is True
    assert vr.gate_passed is True


def test_store_upsert_no_duplicates_across_runs(runner):
    """fix-store-appends-duplicate-profiles: repeated run_benchmark must NOT
    append duplicate rows. Previously _store opened profiles.jsonl in append
    mode with no dedup, so a second run doubled the row count read by
    report/project (and the file grew without bound)."""
    runner.run_benchmark(harnesses=DEFAULT_HARNESSES)
    runner.run_benchmark(harnesses=DEFAULT_HARNESSES)  # same grid, second time
    loaded = runner.load_profiles()
    # 5 tasks x 2 harnesses = 10, NOT 20 — upsert by (task_id, harness), last-wins.
    assert len(loaded) == 10
    keys = {(p.task_id, p.harness) for p in loaded}
    assert len(keys) == 10  # no duplicate (task_id, harness) keys


def test_store_upsert_replaces_stale_subset(runner):
    """fix-store-appends-duplicate-profiles: a later run with a different
    --harnesses subset must not leave stale profiles from the prior run mixed
    in as duplicates. Upsert keeps the latest measurement per (task_id,
    harness); re-measuring the same (task_id, harness) replaces the old row in
    place rather than appending a second copy."""
    runner.run_benchmark(harnesses=DEFAULT_HARNESSES)  # 10 rows: native + openai
    first_openai = {
        p.task_id: p.multiplier_vs_baseline
        for p in runner.load_profiles()
        if p.harness == "openai-shape"
    }
    # Second run: only openai-shape — its rows are refreshed in place; native
    # rows persist. No duplicate (task_id, harness) keys.
    runner.run_benchmark(harnesses=("openai-shape",))
    loaded = runner.load_profiles()
    keys = {(p.task_id, p.harness) for p in loaded}
    assert len(loaded) == 10  # native retained + openai-shape re-measured, NOT 15
    assert len(keys) == 10
    # openai-shape rows still hold the same deterministic offline values
    # (re-measure replaced the row, did not alter the value).
    for p in loaded:
        if p.harness == "openai-shape":
            assert p.multiplier_vs_baseline == first_openai[p.task_id]


def test_two_harness_non_baseline_run_breaks_kill_gate(runner):
    """fix-kill-gate-holds-when-baseline-absent: a valid 2-harness run that
    EXCLUDES the deepseek-native baseline (openai-shape + claude-code-cliproxy,
    both ~3x but within ~1.07x of each other) must report the m1 kill floor
    BROKEN — not HELD. The old gate used ``peak = max(mults.values())``, which is
    only the true cross-harness ratio when the 1.0x baseline is present (then
    min=1.0 and max/min == max). Without the baseline, peak ~3.0 >= 1.5 on every
    task so the gate silently held and the build did not halt — directly
    violating mvp_plan §8 kill #1 (the real spread ~1.07x < 1.5x on all 5 tasks
    => thesis falsified). The ``spread = max/min`` fix makes the gate correct
    regardless of whether the baseline harness was measured."""
    harnesses = ("openai-shape", "claude-code-cliproxy")
    profiles = runner.run_benchmark(harnesses=harnesses)
    assert len(profiles) == 10  # 5 tasks x 2 harnesses
    vr = runner.variance_report(profiles)
    assert set(vr.harnesses) == set(harnesses)
    assert "deepseek-native" not in vr.harnesses  # baseline deliberately absent
    # 2 harnesses => the cross-variance gate IS evaluable (not skipped).
    assert vr.floor_evaluable is True
    # The true cross-harness spread (max/min) is ~1.07x on every task — far
    # below the 1.5x kill floor, so §8 kill #1 trips. (These spread values are
    # computed from the same mults dict pre- and post-fix; the bug was only in
    # how the gate consumed them.)
    for mults in vr.per_task_multiplier.values():
        spread = max(mults.values()) / min(mults.values())
        assert spread < VARIANCE_FLOOR
    # below 1.5x on >=3/5 tasks => kill floor BROKEN, gate (>=3/5 above 2x) NOT
    # passed. On the pre-fix max-only code above_floor=5 and floor_passed=True,
    # so these three assertions are the load-bearing regression checks.
    assert vr.tasks_above_floor < 3
    assert vr.floor_passed is False  # gate BROKEN — halt
    assert vr.gate_passed is False


# --- v0.6.0 grill bug-hunt fixes (amend-envelcost-v0.6.0) ---
# fix-online-usage-shape-silent-zero + fix-tokenizer-trust-remote-code-unpinned.

import httpx  # noqa: E402


class _FakeResponse:
    """Minimal httpx.Response stand-in for the online ``run_online`` path."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _RecordingClient:
    """Context-manager httpx.Client fake returning a fixed JSON payload.

    Records the number of POST calls so a test can assert exactly how many
    (harness, task) pairs were billed through the (mocked) paid API.
    """

    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.calls = 0

    def __enter__(self) -> "_RecordingClient":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def post(self, url, headers=None, json=None) -> _FakeResponse:
        self.calls += 1
        return _FakeResponse(self._payload)


@pytest.mark.parametrize(
    "bad_usage",
    [
        {"output_tokens": 7},   # differently-keyed field
        {},                     # usage present but empty
        None,                   # usage key absent entirely
        "not-a-dict",           # usage is the wrong type
    ],
    ids=["different-key", "empty", "absent", "wrong-type"],
)
def test_online_usage_shape_mismatch_warns_not_silent_zero(
    runner, monkeypatch, bad_usage
):
    """fix-online-usage-shape-silent-zero: a 200 response whose ``usage``
    block is missing or uses a non-standard key must emit a VISIBLE warning
    instead of silently storing ``output_tokens=0``. The module docstring
    promises "a clear warning if the response shape differs"; the old
    ``usage = r.json().get("usage", {})`` /
    ``int(usage.get("completion_tokens", 0))`` did NO shape check, so any 200
    with a missing/differently-keyed usage block silently stored
    ``output_tokens=0`` with no warning — the online run looked successful but
    the output-token data was silently wrong."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    payload = {} if bad_usage is None else {"usage": bad_usage}
    fake = _RecordingClient(payload)
    monkeypatch.setattr(httpx, "Client", lambda *a, **k: fake)

    with pytest.warns(UserWarning, match="non-standard shape"):
        profiles = runner.run_online(
            harnesses=("openai-shape",),
            task_ids=["swe-bench-mini-001"],
        )
    # Exactly one (harness, task) pair was billed through the mocked API.
    assert fake.calls == 1
    assert len(profiles) == 1
    # output_tokens treated as unknown (0) — but WITH a visible warning, NOT a
    # silent zero. The offline measurement is still carried so the profile row
    # is complete.
    assert profiles[0].output_tokens == 0


def test_online_usage_shape_standard_no_warning(runner, monkeypatch):
    """fix-online-usage-shape-silent-zero guard: a 200 response with the
    STANDARD ``usage.completion_tokens`` shape reads ``output_tokens``
    normally and emits NO shape-mismatch warning — the fix must not cry wolf on
    the happy path. The carried online value overrides the offline 0."""
    import warnings as _w

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    fake = _RecordingClient({"usage": {"completion_tokens": 42}})
    monkeypatch.setattr(httpx, "Client", lambda *a, **k: fake)

    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        profiles = runner.run_online(
            harnesses=("openai-shape",),
            task_ids=["swe-bench-mini-001"],
        )
    shape_warnings = [str(w.message) for w in caught]
    assert not any("non-standard shape" in m for m in shape_warnings), shape_warnings
    assert fake.calls == 1
    assert len(profiles) == 1
    # The standard-shape happy path carries the real online output_tokens.
    assert profiles[0].output_tokens == 42


def test_deepseek_tokenizer_pins_revision_and_no_trust_remote_code(monkeypatch):
    """fix-tokenizer-trust-remote-code-unpinned: ``AutoTokenizer.from_pretrained``
    must be called with a PINNED ``revision=`` (a known-good commit SHA, not the
    unpinned ``main`` tip) and ``trust_remote_code=False`` so a later
    compromised / MitM'd repo revision cannot execute arbitrary
    ``tokenization_*.py`` / ``modeling_*.py`` code at tokenizer-load time.
    Mocked — no network / torch needed."""
    import re
    import sys
    from unittest.mock import MagicMock

    fake_transformers = MagicMock()
    captured: dict = {}

    def _from_pretrained(repo_id, **kwargs):
        captured["repo_id"] = repo_id
        captured["kwargs"] = kwargs
        return MagicMock(name="deepseek_tokenizer")

    fake_transformers.AutoTokenizer.from_pretrained = _from_pretrained
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    from envelcost.tokenizer import (
        Tokenizer,
        _DEEPSEEK_TOKENIZER_REPO,
        _DEEPSEEK_TOKENIZER_REVISION,
    )

    tok = Tokenizer()
    tok._ensure_deepseek()

    # The load succeeded against the (mocked) pinned snapshot.
    assert tok._deepseek_ok is True
    # The pinned repo + a 40-char commit SHA (not "main" / None / unpinned).
    assert captured["repo_id"] == _DEEPSEEK_TOKENIZER_REPO
    assert re.fullmatch(r"[0-9a-f]{40}", _DEEPSEEK_TOKENIZER_REVISION)
    assert captured["kwargs"].get("revision") == _DEEPSEEK_TOKENIZER_REVISION
    assert captured["kwargs"].get("revision") not in (None, "main")
    # Custom code in the repo is NOT executed — the standard fast tokenizer
    # needs no trust_remote_code.
    assert captured["kwargs"].get("trust_remote_code") is False


def test_deepseek_tokenizer_falls_back_when_pinned_load_fails(monkeypatch):
    """fix-tokenizer-trust-remote-code-unpinned: if the pinned tokenizer cannot
    be loaded safely (offline / HF down / revision unavailable), the
    deterministic ``_approx_count`` fallback keeps the m1 gate reproducible —
    no crash, no remote-code execution attempt beyond the pinned (non-custom)
    load. Proves the real tokenizer is non-load-bearing for the m1 gate."""
    import sys
    from unittest.mock import MagicMock

    fake_transformers = MagicMock()
    attempted: dict = {}

    def _boom(repo_id, **kwargs):
        attempted["repo_id"] = repo_id
        attempted["kwargs"] = kwargs
        raise RuntimeError("network unavailable / pinned revision not found")

    fake_transformers.AutoTokenizer.from_pretrained = _boom
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    from envelcost.tokenizer import (
        Tokenizer,
        _DEEPSEEK_CHARS_PER_TOKEN,
        _DEEPSEEK_TOKENIZER_REPO,
        _DEEPSEEK_TOKENIZER_REVISION,
    )

    tok = Tokenizer()
    tok._ensure_deepseek()

    # The safe (pinned, no-trust) load was attempted before the fallback engaged.
    assert attempted["repo_id"] == _DEEPSEEK_TOKENIZER_REPO
    assert attempted["kwargs"].get("revision") == _DEEPSEEK_TOKENIZER_REVISION
    assert attempted["kwargs"].get("trust_remote_code") is False
    # Load failed safely -> fallback engaged, no crash, no remote code run.
    assert tok._deepseek_ok is False
    assert tok._deepseek_enc is None
    assert tok.deepseek_available is False
    # The deterministic char-ratio approximation is used instead.
    text = "hello world " * 10
    expected = max(int(round(len(text) / _DEEPSEEK_CHARS_PER_TOKEN)), 1)
    assert tok._count_deepseek(text) == expected


# --- v0.7.0 grill bug-hunt fix (amend-envelcost-v0.7.0) ---
# fix-corrupt-store-line-bricks-all-commands: a single malformed profiles.jsonl
# line (legacy pre-atomic-append partial write / hand edit / external
# corruption) must be skipped with a warning instead of aborting the whole load
# and bricking report/project. Both store read loops are guarded.

def test_load_profiles_skips_corrupt_store_line(runner):
    """fix-corrupt-store-line-bricks-all-commands: ``load_profiles`` does an
    unguarded ``json.loads(line)`` (plus ``datetime.fromisoformat`` +
    ``EnvelopeProfile(**d)``) per line, so a single malformed row raised
    JSONDecodeError/TypeError and aborted the whole load — bricking ``report``
    and ``project``. The bad row is now skipped with a visible warning; the
    good row survives. On the pre-fix code this raises instead of warning."""
    prof = runner.run_task("swe-bench-mini-001", "deepseek-native")
    runner.store_dir.mkdir(parents=True, exist_ok=True)
    store = runner.store_dir / "profiles.jsonl"
    good_line = json.dumps(prof.to_dict())
    # Un-JSON-parseable: a partial write left by a killed pre-v0.3.0 append run.
    corrupt_line = "{this is not valid json"
    store.write_text(good_line + "\n" + corrupt_line + "\n", encoding="utf-8")

    with pytest.warns(UserWarning, match="skipping corrupt profiles.jsonl line"):
        loaded = runner.load_profiles()
    # Only the good row survives — the corrupt row was dropped, not fatal.
    assert len(loaded) == 1
    assert loaded[0].task_id == prof.task_id
    assert loaded[0].harness == prof.harness


def test_store_reread_skips_corrupt_line_and_self_heals(runner):
    """fix-corrupt-store-line-bricks-all-commands: ``_store`` re-reads the
    existing ``profiles.jsonl`` before upserting (the self-heal path at
    runner.py:194-199), so a corrupt line there crashed ``run`` on the SAME bad
    row instead of overwriting it — the user had to manually delete the store.
    The re-read now skips the corrupt line (with a warning) and the subsequent
    atomic rewrite drops it, so a fresh ``envelcost run`` self-heals the store."""
    prof = runner.run_task("swe-bench-mini-001", "deepseek-native")
    runner.store_dir.mkdir(parents=True, exist_ok=True)
    store = runner.store_dir / "profiles.jsonl"
    good_line = json.dumps(prof.to_dict())
    corrupt_line = "<<<corrupt-legacy-row>>>"
    store.write_text(good_line + "\n" + corrupt_line + "\n", encoding="utf-8")

    with pytest.warns(
        UserWarning, match="skipping corrupt profiles.jsonl line during store"
    ):
        runner.run_benchmark(
            harnesses=("deepseek-native",), task_ids=["swe-bench-mini-001"]
        )
    # The store self-healed: no corrupt line remains after the atomic rewrite.
    lines = store.read_text(encoding="utf-8").splitlines()
    assert corrupt_line not in lines
    assert all(json.loads(line) for line in lines if line.strip())
    loaded = runner.load_profiles()
    assert len(loaded) == 1
    assert loaded[0].task_id == "swe-bench-mini-001"
    assert loaded[0].harness == "deepseek-native"


# --- v0.8.0 grill bug-hunt fixes (amend-envelcost-v0.8.0) ---
# fix-package-version-constant-drift: the package __version__ constant must stay
# in lockstep with VERSION + pyproject [project].version, or `envelcost --version`
# (and the rendered demo gif) report a stale version.

def test_version_constant_in_lockstep_with_version_file_and_pyproject():
    """fix-package-version-constant-drift: envelcost.__version__ must equal the
    VERSION file string and the pyproject.toml [project].version field. The
    v0.7.0 ship bumped VERSION/pyproject/CHANGELOG to 0.7.0 but left
    envelcost/__init__.py:__version__ at 0.6.0, so `envelcost --version` printed
    0.6.0 for the whole v0.7.0 line (and assets/demo.gif showed 0.6.0 because
    docs/demo.tape runs `envelcost --version` first). This pins the three
    surfaces together so a future bump cannot silently desync the package
    constant from VERSION / pyproject again."""
    import re
    import envelcost
    from pathlib import Path

    repo_root = Path(envelcost.__file__).resolve().parent.parent
    version_file = (repo_root / "VERSION").read_text(encoding="utf-8").strip()
    pyproject = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    assert m is not None, "pyproject.toml [project].version not found"
    pyproject_version = m.group(1)

    assert envelcost.__version__ == version_file, (
        f"__version__ ({envelcost.__version__}) != VERSION ({version_file})"
    )
    assert envelcost.__version__ == pyproject_version, (
        f"__version__ ({envelcost.__version__}) != pyproject version "
        f"({pyproject_version})"
    )


# --- v0.9.0 grill bug-hunt fixes (amend-envelcost-v0.9.0) ---

def _repo_root() -> "Path":
    import envelcost
    from pathlib import Path
    return Path(envelcost.__file__).resolve().parent.parent


def test_wheel_builds_and_contains_tasks_yaml(tmp_path):
    """fix-wheel-build-duplicate-tasks-include: the wheel target must actually
    build. pyproject declared `packages = ["envelcost"]` (which already carries
    envelcost/tasks/swe-bench-mini.yaml) AND a force-include mapping
    "envelcost/tasks" -> "envelcost/tasks", so hatchling added the same file to
    the archive twice and hard-failed every wheel build ("A second file is
    being added to the wheel archive at the same path") — release.yml's
    `python -m build` failed on EVERY tag from v0.1.0 through v0.8.0, and
    `pip install git+...` was broken for every user. CI never caught it
    because it smoke-tests via an editable install. This test drives the same
    WheelBuilder `python -m build` invokes, so the artifact-producing path is
    exercised on every run."""
    import zipfile

    hatchling = pytest.importorskip("hatchling")
    from hatchling.builders.wheel import WheelBuilder

    builder = WheelBuilder(str(_repo_root()))
    artifacts = list(builder.build(directory=str(tmp_path), versions=["standard"]))
    assert artifacts, "wheel builder produced no artifact"
    names = zipfile.ZipFile(artifacts[0]).namelist()
    # The tasks YAML — the very file the duplicate force-include collided on —
    # must be carried by the wheel via `packages = ["envelcost"]`.
    assert "envelcost/tasks/swe-bench-mini.yaml" in names


def test_docs_install_commands_resolve():
    """fix-readme-install-commands-404: no shipped doc may instruct a bare
    PyPI install (`uv tool install envelcost` / `pipx install envelcost` /
    `uvx envelcost`) — the package is not published to PyPI, so those commands
    fail at minute zero of the documented happy path. The v0.8.0 READMEs led
    with `uv tool install envelcost`; the README rewrite on main replaced the
    install sections, and this pins every doc surface (both READMEs +
    examples/quickstart.sh) against regressing to a bare PyPI instruction."""
    for rel in ("README.md", "README.en.md", "examples/quickstart.sh"):
        text = (_repo_root() / rel).read_text(encoding="utf-8")
        assert "uv tool install envelcost" not in text, f"{rel} instructs a bare PyPI install"
        assert "pipx install envelcost" not in text, f"{rel} instructs a bare PyPI install"
        assert "uvx envelcost" not in text, f"{rel} instructs a bare `uvx envelcost`"


def test_readme_recorded_demo_counts_match_computed():
    """fix-readme-roadmap-claims-drift (theme guard): the original defect —
    README claims drifting from shipped reality (an unchecked m2 box, a stale
    2.83–3.27x multiplier range) — was removed upstream by the post-v0.8.0
    README rewrite before this iteration. This guard pins the SAME honesty
    contract on the rewritten READMEs: the recorded presentation-demo token
    counts they embed must equal what the shipped ToolDef/Tokenizer actually
    compute, so a future tokenizer/template change that invalidates the
    recorded numbers fails here instead of silently misleading readers."""
    from envelcost.envelope import ToolDef
    from envelcost.tokenizer import Tokenizer

    tool = ToolDef(
        name="read",
        description="Read a file",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    )
    tok = Tokenizer()
    compact = tok.count(tool.native_block(), "openai")
    schema = tok.count(tool.openai_block(), "openai")

    for rel in ("README.md", "README.en.md"):
        text = (_repo_root() / rel).read_text(encoding="utf-8")
        assert f'"tokens_same_cl100k": {compact}' in text, (
            f"{rel} recorded compact count drifted from the computed {compact}"
        )
        assert f'"tokens_same_cl100k": {schema}' in text, (
            f"{rel} recorded json-schema count drifted from the computed {schema}"
        )


# --- v0.11.0 grill bug-hunt fix (amend-envelcost-v0.11.0) ---
# fix-kill-floor-holds-on-too-small-task-sample.


def test_single_task_two_harness_variance_is_not_evaluable(runner):
    """mvp_plan §8 kill #1 is defined over the 5-task grid (">=3/5 tasks"). A
    2-harness run of ONE task previously reported floor_passed=True AND
    floor_evaluable=True (the latter only checked the harness count), so the CLI
    printed "kill floor (1.5x) HELD" from a sample the criterion never covers.
    The sample-size precondition must make the floor unevaluable, while still
    counting what was measured.
    """
    profiles = runner.run_benchmark(task_ids=["swe-bench-mini-001"])
    vr = runner.variance_report(profiles)
    assert vr.task_count == 1
    assert set(vr.harnesses) == set(DEFAULT_HARNESSES)
    assert vr.tasks_above_floor == 1  # the one measured task does clear 1.5x
    assert vr.floor_evaluable is False
    # Not tripped — merely unevaluable: the boolean must not read as a verdict.
    assert vr.gate_passed is False


def test_three_task_run_is_evaluable(runner):
    """The threshold is a minimum, not a ban: 3 tasks with 2 harnesses make the
    floor evaluable (the pre-fix behaviour for >=3 tasks must be preserved)."""
    ids = [t.task_id for t in runner.tasks.tasks][:3]
    vr = runner.variance_report(runner.run_benchmark(task_ids=ids))
    assert vr.task_count == 3
    assert vr.floor_evaluable is True
    assert vr.floor_passed is True


# --- v0.12.0 grill bug-hunt fixes (amend-envelcost-v0.12.0) ---

# fix-variance-gate-comparable-tasks: the m1 gate must evaluate only tasks
# measured under >=2 harnesses, and expose comparable_tasks separately.

def test_variance_gate_mixed_partial_store_uses_comparable_subset(runner):
    runner.run_benchmark(
        harnesses=DEFAULT_HARNESSES, task_ids=["swe-bench-mini-001"]
    )
    runner.run_benchmark(
        harnesses=("deepseek-native",),
        task_ids=[
            "swe-bench-mini-002",
            "swe-bench-mini-003",
            "swe-bench-mini-004",
        ],
    )
    vr = runner.variance_report(runner.load_profiles())
    # 4 tasks measured, only swe-bench-mini-001 has both harnesses.
    assert vr.task_count == 4
    assert vr.comparable_tasks == 1
    assert vr.floor_evaluable is False
    # n=1 comparable task is "skipped", not a BROKEN kill floor.
    assert vr.floor_passed is True
    assert vr.gate_passed is False
    payload = vr.to_dict()
    assert payload["task_count"] == 4
    assert payload["comparable_tasks"] == 1
    assert payload["floor_evaluable"] is False
    assert payload["floor_passed"] is True


def test_variance_gate_disjoint_incomplete_grid_has_zero_comparable_tasks(runner):
    runner.run_benchmark(
        harnesses=("openai-shape",), task_ids=["swe-bench-mini-001"]
    )
    runner.run_benchmark(
        harnesses=("deepseek-native",),
        task_ids=[
            "swe-bench-mini-002",
            "swe-bench-mini-003",
            "swe-bench-mini-004",
        ],
    )
    vr = runner.variance_report(runner.load_profiles())
    assert vr.task_count == 4
    assert vr.comparable_tasks == 0
    assert vr.floor_evaluable is False
    assert vr.floor_passed is True  # never BROKEN
    assert vr.tasks_above_gate == 0
    assert vr.tasks_above_floor == 0


def test_default_run_exposes_total_and_comparable_task_counts(runner):
    vr = runner.variance_report(runner.run_benchmark(harnesses=DEFAULT_HARNESSES))
    assert vr.task_count == 5
    assert vr.comparable_tasks == 5
    assert vr.tasks_above_gate == 5
    assert vr.tasks_above_floor == 5
    assert vr.floor_evaluable is True
    assert vr.floor_passed is True
    assert vr.gate_passed is True
    payload = vr.to_dict()
    assert payload["task_count"] == 5
    assert payload["comparable_tasks"] == 5


# fix-non-utf8-store-decode: both readers decode per line so a non-UTF-8 row is
# skipped with the existing corrupt-line warning and self-healed on rewrite.

def test_load_profiles_skips_non_utf8_row(runner):
    prof = runner.run_task("swe-bench-mini-001", "deepseek-native")
    runner.store_dir.mkdir(parents=True, exist_ok=True)
    store = runner.store_dir / "profiles.jsonl"
    store.write_bytes(
        json.dumps(prof.to_dict(), ensure_ascii=False).encode("utf-8")
        + b"\n\xff\xfe\n"
    )
    with pytest.warns(UserWarning, match="skipping corrupt profiles.jsonl line"):
        loaded = runner.load_profiles()
    assert len(loaded) == 1
    assert loaded[0].task_id == "swe-bench-mini-001"


def test_store_reread_heals_non_utf8_row(runner):
    prof = runner.run_task("swe-bench-mini-001", "deepseek-native")
    runner.store_dir.mkdir(parents=True, exist_ok=True)
    store = runner.store_dir / "profiles.jsonl"
    store.write_bytes(
        json.dumps(prof.to_dict(), ensure_ascii=False).encode("utf-8")
        + b"\n\xff\xfe\n"
    )
    with pytest.warns(
        UserWarning, match="skipping corrupt profiles.jsonl line during store"
    ):
        runner.run_benchmark(
            harnesses=("deepseek-native",), task_ids=["swe-bench-mini-001"]
        )
    raw = store.read_bytes()
    assert b"\xff\xfe" not in raw
    assert len(runner.load_profiles()) == 1


def test_load_profiles_skips_utf8_malformed_json_control(runner):
    prof = runner.run_task("swe-bench-mini-001", "deepseek-native")
    runner.store_dir.mkdir(parents=True, exist_ok=True)
    store = runner.store_dir / "profiles.jsonl"
    store.write_text(
        json.dumps(prof.to_dict()) + "\n{not json\n", encoding="utf-8"
    )
    with pytest.warns(UserWarning, match="skipping corrupt profiles.jsonl line"):
        loaded = runner.load_profiles()
    assert len(loaded) == 1


# fix-corrupt-store-row-type-validation: wrong-typed/NaN fields are rejected by
# the shared row validator instead of crashing variance_report/Projector later.

@pytest.mark.parametrize(
    "mutation",
    [
        {"multiplier_vs_baseline": None},
        {"multiplier_vs_baseline": "NaN"},
        {"multiplier_vs_baseline": float("nan")},
        {"multiplier_vs_baseline": 0},
        {"multiplier_vs_baseline": -1.5},
        {"input_tokens": "12"},
        {"input_tokens": float("nan")},
        {"output_tokens": None},
        {"envelope_overhead_tokens": "NaN"},
        {"harness": 7},
        {"task_id": None},
        {"model": ["deepseek"]},
        {"quality_score": "NaN"},
        {"measured_at": "not-a-date"},
    ],
    ids=[
        "null-multiplier",
        "string-nan-multiplier",
        "unquoted-nan-multiplier",
        "zero-multiplier",
        "negative-multiplier",
        "string-input-tokens",
        "nan-input-tokens",
        "null-output-tokens",
        "string-nan-overhead",
        "nonstring-harness",
        "null-task-id",
        "nonstring-model",
        "string-nan-quality",
        "bad-measured-at",
    ],
)
def test_load_profiles_skips_wrong_type_rows(runner, mutation):
    prof = runner.run_task("swe-bench-mini-001", "deepseek-native")
    row = prof.to_dict()
    row.update(mutation)
    runner.store_dir.mkdir(parents=True, exist_ok=True)
    store = runner.store_dir / "profiles.jsonl"
    store.write_text(
        json.dumps(prof.to_dict(), ensure_ascii=False)
        + "\n"
        + json.dumps(row, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    with pytest.warns(UserWarning, match="skipping corrupt profiles.jsonl line"):
        loaded = runner.load_profiles()
    assert len(loaded) == 1
    assert loaded[0].multiplier_vs_baseline == prof.multiplier_vs_baseline


def test_store_reread_self_heals_wrong_type_row(runner):
    prof = runner.run_task("swe-bench-mini-001", "deepseek-native")
    bad = prof.to_dict()
    bad["task_id"] = "swe-bench-mini-999"
    bad["multiplier_vs_baseline"] = None
    runner.store_dir.mkdir(parents=True, exist_ok=True)
    store = runner.store_dir / "profiles.jsonl"
    store.write_text(
        json.dumps(prof.to_dict(), ensure_ascii=False)
        + "\n"
        + json.dumps(bad, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    with pytest.warns(
        UserWarning, match="skipping corrupt profiles.jsonl line during store"
    ):
        runner.run_benchmark(
            harnesses=("deepseek-native",), task_ids=["swe-bench-mini-002"]
        )
    loaded = runner.load_profiles()
    assert {p.task_id for p in loaded} == {
        "swe-bench-mini-001",
        "swe-bench-mini-002",
    }


# fix-tokenizer-provenance-and-multiplier-basis: profiles/reports record the
# tokenizer name + real-vs-fallback source, and the multiplier counts both
# envelopes with one shared tokenizer.

def test_profile_records_tokenizer_provenance_and_shared_ratio(runner):
    from envelcost.envelope import get_envelope

    task = runner.tasks.by_id("swe-bench-mini-001")
    native_env = get_envelope("deepseek-native")
    openai_env = get_envelope("openai-shape")
    native_prof = runner.run_task("swe-bench-mini-001", "deepseek-native")
    openai_prof = runner.run_task("swe-bench-mini-001", "openai-shape")

    assert native_prof.multiplier_vs_baseline == 1.0
    assert native_prof.tokenizer_name == "deepseek"
    assert native_prof.tokenizer_source in ("real", "fallback")
    assert openai_prof.tokenizer_name == "openai"
    assert openai_prof.tokenizer_source in ("real", "fallback")

    tok = runner.tokenizer
    openai_tokens = tok.count(openai_env.billed_input_text(task), "openai")
    native_tokens = tok.count(native_env.billed_input_text(task), "openai")
    expected = round(openai_tokens / native_tokens, 4)
    assert openai_prof.multiplier_vs_baseline == expected
    if tok.openai_available:
        # cl100k fixture: 9102 / 2970 = 3.0646 (3.065 to 3dp), not the
        # mixed-vocabulary 2.528 or 2.811.
        assert openai_prof.input_tokens == 9102
        assert openai_prof.envelope_overhead_tokens == 9102 - 2970
        assert openai_prof.multiplier_vs_baseline == round(9102 / 2970, 4)
        assert round(openai_prof.multiplier_vs_baseline, 3) == 3.065
        assert openai_prof.multiplier_vs_baseline not in (2.528, 2.811)


def test_profile_provenance_distinguishes_hf_tokenizer_availability(tmp_path):
    from envelcost.tokenizer import Tokenizer

    class _FakeDeepSeekEnc:
        def encode(self, text, add_special_tokens=False):
            return list(text)

    tok_real = Tokenizer()
    tok_real._deepseek_ok = True
    tok_real._deepseek_enc = _FakeDeepSeekEnc()
    tok_fallback = Tokenizer()
    tok_fallback._deepseek_ok = False
    tok_fallback._deepseek_enc = None

    real_runner = Runner(tokenizer=tok_real, store_dir=tmp_path / "real")
    fallback_runner = Runner(tokenizer=tok_fallback, store_dir=tmp_path / "fb")
    real_prof = real_runner.run_task("swe-bench-mini-001", "deepseek-native")
    fallback_prof = fallback_runner.run_task(
        "swe-bench-mini-001", "deepseek-native"
    )
    assert real_prof.tokenizer_source == "real"
    assert fallback_prof.tokenizer_source == "fallback"
    assert real_prof.input_tokens != fallback_prof.input_tokens
    # The openai-shape multiplier uses the shared cl100k tokenizer for both
    # envelopes, independent of HF availability.
    if tok_real.openai_available:
        assert real_runner.run_task(
            "swe-bench-mini-001", "openai-shape"
        ).multiplier_vs_baseline == fallback_runner.run_task(
            "swe-bench-mini-001", "openai-shape"
        ).multiplier_vs_baseline


def test_report_records_tokenizer_provenance(runner):
    from envelcost.report import render_json, render_markdown

    profiles = runner.run_benchmark(harnesses=DEFAULT_HARNESSES)
    variance = runner.variance_report(profiles).to_dict()
    md = render_markdown(profiles, variance)
    assert "tokenizer" in md
    for p in profiles:
        assert p.tokenizer_name in md
        assert p.tokenizer_source in md
    payload = json.loads(render_json(profiles, variance))
    for row in payload["profiles"]:
        assert row["tokenizer_name"] in ("openai", "deepseek")
        assert row["tokenizer_source"] in ("real", "fallback")


def test_report_markdown_exposes_total_and_comparable_task_counts(runner):
    from envelcost.report import render_markdown

    profiles = runner.run_benchmark(harnesses=DEFAULT_HARNESSES)
    variance = runner.variance_report(profiles).to_dict()
    md = render_markdown(profiles, variance)
    assert "tasks: 5" in md
    assert "5 / 5 comparable tasks" in md
    assert "kill floor: held" in md
    assert "gate: passed" in md


def test_readmes_document_shared_tokenizer_basis_and_fallback():
    root = _repo_root()
    zh = (root / "README.md").read_text(encoding="utf-8")
    en = (root / "README.en.md").read_text(encoding="utf-8")
    assert "tokenizer_name" in zh and "tokenizer_source" in zh
    assert "fallback" in zh and "同一" in zh
    assert "tokenizer_name" in en and "tokenizer_source" in en
    assert "shared tokenizer" in en and "fallback" in en
