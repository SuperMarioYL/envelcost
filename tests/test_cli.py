"""Regression tests for the v0.2.0 + v0.4.0 CLI fixes
(amend-envelcost-v0.2.0, amend-envelcost-v0.4.0).

Covers, end-to-end through the typer ``run`` command:

* fix-online-run-ignores-harnesses-filter — ``--online --harnesses <X>`` must
  bill only the selected harness(es) (and ``--task <Y>`` only the selected
  tasks), never the full 5-task x 3-envelope grid.
* fix-single-harness-run-falsifies-thesis — a single-harness run must NOT print
  "core thesis falsified" / exit 1; it surfaces a "skipping kill gate" note.
* fix-task-resolver-silently-drops-nonmatching-list-parts — a ``--task``
  comma-list part that matches no task id must raise ``BadParameter`` before
  any measurement or paid API call, instead of silently running the matching
  subset.

The DeepSeek API is replaced by a recording fake so no network call is made.
"""

from __future__ import annotations

import httpx
import pytest
from typer.testing import CliRunner

from envelcost.cli import app
from envelcost.runner import Runner


@pytest.fixture
def cli_runner() -> CliRunner:
    return CliRunner()


class _FakeResponse:
    """Minimal stand-in for the slice of httpx.Response envelcost reads."""

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"usage": {"completion_tokens": 7}}


class _FakeClient:
    """Context-manager httpx.Client fake that records every POST body.

    Recording the body lets a test assert which (harness, task) pairs were
    actually billed through the (mocked) paid DeepSeek API.
    """

    def __init__(self, *args, **kwargs) -> None:
        self.posts: list[dict] = []

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def post(self, url, headers=None, json=None) -> _FakeResponse:
        self.posts.append(json or {})
        return _FakeResponse()


def test_online_run_respects_harnesses_filter(cli_runner, tmp_path, monkeypatch):
    """--online --harnesses openai-shape bills ONLY openai-shape (5 tasks x 1
    harness = 5 API calls), not the full 5x3 grid (15 calls = 3x expected spend).
    """
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    fake = _FakeClient()
    monkeypatch.setattr(httpx, "Client", lambda *a, **k: fake)

    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app,
        ["run", "--online", "--harnesses", "openai-shape", "--store", str(store)],
    )
    assert result.exit_code == 0, result.output

    # Only the selected harness was billed — 5 tasks x 1 harness.
    assert len(fake.posts) == 5
    profiles = Runner(store_dir=store).load_profiles()
    assert {p.harness for p in profiles} == {"openai-shape"}
    assert len(profiles) == 5
    # Single-harness online run -> kill gate skipped, no falsification/halt.
    assert "skipping kill gate" in result.output
    assert "falsified" not in result.output


def test_online_run_respects_task_filter(cli_runner, tmp_path, monkeypatch):
    """--task must reach run_online: --task swe-bench-mini-001 bills a single
    (task, harness) pair, proving --task is no longer a dead option online.
    """
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    fake = _FakeClient()
    monkeypatch.setattr(httpx, "Client", lambda *a, **k: fake)

    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app,
        [
            "run", "--online",
            "--harnesses", "openai-shape",
            "--task", "swe-bench-mini-001",
            "--store", str(store),
        ],
    )
    assert result.exit_code == 0, result.output
    assert len(fake.posts) == 1  # 1 task x 1 harness
    profiles = Runner(store_dir=store).load_profiles()
    assert {p.task_id for p in profiles} == {"swe-bench-mini-001"}
    assert {p.harness for p in profiles} == {"openai-shape"}


def test_online_run_respects_two_harness_filter(cli_runner, tmp_path, monkeypatch):
    """A multi-harness online filter bills exactly tasks x |harnesses| pairs,
    guarding against a regression to 'all 3 envelopes'."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    fake = _FakeClient()
    monkeypatch.setattr(httpx, "Client", lambda *a, **k: fake)

    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app,
        [
            "run", "--online",
            "--harnesses", "deepseek-native,openai-shape",
            "--store", str(store),
        ],
    )
    assert result.exit_code == 0, result.output
    # 5 tasks x 2 harnesses — NOT 5 x 3.
    assert len(fake.posts) == 10
    profiles = Runner(store_dir=store).load_profiles()
    assert {p.harness for p in profiles} == {"deepseek-native", "openai-shape"}


def test_single_harness_offline_run_does_not_halt(cli_runner, tmp_path):
    """The exact regression: `envelcost run --harnesses deepseek-native`
    previously printed 'core thesis falsified' and exit(1); it must now exit 0
    with the 'skipping kill gate' note (cross-variance gate is unevaluable)."""
    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app, ["run", "--harnesses", "deepseek-native", "--store", str(store)]
    )
    assert result.exit_code == 0, result.output
    assert "skipping kill gate" in result.output
    assert "falsified" not in result.output
    assert "SKIPPED" in result.output


def test_online_bad_task_surfaces_before_billing(cli_runner, tmp_path, monkeypatch):
    """A typoed --task raises BadParameter (exit 2) BEFORE any API call is
    billed — the resolver runs before run_online touches the network."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    fake = _FakeClient()
    monkeypatch.setattr(httpx, "Client", lambda *a, **k: fake)

    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app,
        ["run", "--online", "--task", "nope-not-a-task", "--store", str(store)],
    )
    assert result.exit_code == 2  # typer.BadParameter -> usage error
    assert len(fake.posts) == 0  # nothing billed


def test_offline_run_respects_task_filter(cli_runner, tmp_path):
    """fix-offline-run-ignores-task-filter: the DEFAULT (offline) `run` must
    honor --task. `envelcost run --task swe-bench-mini-001` (no --online) must
    measure only that one task — not all 5. Previously the offline branch called
    run_benchmark with no task_ids, so --task was a dead option in offline mode
    (the v0.2.0 fix only closed the online half)."""
    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app,
        [
            "run",
            "--harnesses", "openai-shape",
            "--task", "swe-bench-mini-001",
            "--store", str(store),
        ],
    )
    assert result.exit_code == 0, result.output
    profiles = Runner(store_dir=store).load_profiles()
    # 1 task x 1 harness — NOT 5 x 1.
    assert {p.task_id for p in profiles} == {"swe-bench-mini-001"}
    assert {p.harness for p in profiles} == {"openai-shape"}
    assert len(profiles) == 1
    # single-harness offline run -> kill gate skipped, no falsification/halt.
    assert "skipping kill gate" in result.output
    assert "falsified" not in result.output


def test_offline_run_default_task_runs_full_set(cli_runner, tmp_path):
    """Guard: the default --task (swe-bench-mini, the shared prefix of all 5
    canonical tasks) still resolves to the full 5-task set offline — the
    fix-offline-run-ignores-task-filter change must not narrow the default."""
    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app, ["run", "--harnesses", "openai-shape", "--store", str(store)]
    )
    assert result.exit_code == 0, result.output
    profiles = Runner(store_dir=store).load_profiles()
    assert {p.harness for p in profiles} == {"openai-shape"}
    assert len({p.task_id for p in profiles}) == 5


def test_offline_bad_task_surfaces_before_run(cli_runner, tmp_path):
    """A typoed --task raises BadParameter (exit 2) in offline mode too — the
    resolver now runs in the offline path, so a bad --task fails fast."""
    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app,
        ["run", "--task", "nope-not-a-task", "--store", str(store)],
    )
    assert result.exit_code == 2  # typer.BadParameter -> usage error


def test_resolve_task_ids_raises_on_nonmatching_list_part():
    """fix-task-resolver-silently-drops-nonmatching-list-parts: a comma-list
    --task part that matches no task id must raise BadParameter — not be
    silently dropped, running only the matching subset. ``--task
    swe-bench-mini-001,002`` previously resolved to just
    ``["swe-bench-mini-001"]`` because ``"002"`` is not a prefix of any shipped
    id (they are ``swe-bench-mini-002``, …), and the aggregate-only ``if not
    selected`` guard never fired (the first part DID match)."""
    import typer

    from envelcost.cli import _resolve_task_ids

    all_ids = [f"swe-bench-mini-{i:03d}" for i in range(1, 6)]
    # First part matches; "002" matches nothing (ids are swe-bench-mini-002, not 002).
    with pytest.raises(typer.BadParameter) as exc_info:
        _resolve_task_ids(all_ids, "swe-bench-mini-001,002")
    assert "002" in str(exc_info.value)


def test_offline_task_partial_match_surfaces_before_run(cli_runner, tmp_path):
    """fix-task-resolver-silently-drops-nonmatching-list-parts: a comma-list
    --task where one part matches and another matches nothing must raise
    BadParameter (exit 2) before any measurement — not silently run only the
    subset that matched. ``envelcost run --task swe-bench-mini-001,002``
    previously measured only swe-bench-mini-001 and exited 0, so ``--online``
    would bill an incomplete grid with no error."""
    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app,
        ["run", "--task", "swe-bench-mini-001,002", "--store", str(store)],
    )
    assert result.exit_code == 2  # typer.BadParameter -> usage error
    assert "002" in result.output  # the offending part is named in the message
    # The resolver raises before run_benchmark, so nothing was measured/stored.
    assert not (store / "profiles.jsonl").exists()


def test_project_partial_store_does_not_falsify_baseline_fit(cli_runner, tmp_path):
    """fix-project-summary-false-not-fit (end-to-end): the natural single-envelope
    flow `envelcost run --harnesses openai-shape` (the v0.2.0 --harnesses fix
    made it first-class) leaves the deepseek-native baseline unmeasured. The
    `project` summary previously derived harnesses only from measured profiles,
    so `fits_harness('deepseek-native')` returned None and the summary printed
    'deepseek-native does NOT fit' — a FALSE verdict for the 1.0x baseline that
    always fits first. It must now project the baseline at 1.0x parity and
    report that it fits.
    """
    store = tmp_path / ".envelcost"
    run_result = cli_runner.invoke(
        app,
        ["run", "--harnesses", "openai-shape", "--store", str(store)],
    )
    assert run_result.exit_code == 0, run_result.output
    # Sanity: the store really is partial (only openai-shape was measured).
    profiles = Runner(store_dir=store).load_profiles()
    assert {p.harness for p in profiles} == {"openai-shape"}

    result = cli_runner.invoke(
        app,
        ["project", "--gpus", "8xH100", "--seats", "50", "--store", str(store)],
    )
    assert result.exit_code == 0, result.output
    # The false verdict must be gone — the baseline fits (1.0x parity).
    assert "deepseek-native does NOT fit" not in result.output
    assert "deepseek-native fits" in result.output


def test_project_bad_gpu_count_surfaces_clean_error(cli_runner, tmp_path):
    """fix-parse-gpu-spec-traceback-and-zero-count + fix-project-gpus-spec-traceback
    (end-to-end): a zero/typoed/unknown --gpus spec must exit non-zero with a
    clean one-line human message — NOT a Python traceback and NOT a silently
    bogus 0/negative-capex projection.

    Regression history: the v0.5.0 fix made parse_gpu_spec raise a friendly
    ValueError instead of a raw int() traceback, but the ValueError still
    escaped the `project` command uncaught — under typer's pretty-exceptions
    handler every real-terminal invocation printed a full rich Traceback panel
    (verified against shipped v0.9.0: frames cli.py -> projector.py ->
    config.py). The old form of this test passed vacuously: it asserted only
    `"Traceback" not in result.output`, which click's CliRunner guarantees by
    capturing result.exception without printing it. The fix catches the
    ValueError in the command and exits cleanly, so the load-bearing assertion
    is that NO exception escapes (result.exception is None) and the friendly
    message is echoed."""
    store = tmp_path / ".envelcost"
    store.mkdir(parents=True, exist_ok=True)
    friendly = {
        "0xH100": "count must be >= 1",
        "-2xH100": "count must be >= 1",
        "H100x8": "bad gpu spec",
        "8xTPU": "unknown GPU",
    }
    for spec, msg in friendly.items():
        result = cli_runner.invoke(
            app,
            ["project", "--gpus", spec, "--seats", "50", "--store", str(store)],
        )
        assert result.exit_code != 0, result.output
        # No unexpected exception may escape the command — pre-fix, the
        # uncaught ValueError landed in result.exception (and dumped a rich
        # traceback in a real terminal); the fix converts it to a controlled
        # typer.Exit(1), which click's runner reports as SystemExit.
        assert isinstance(result.exception, SystemExit), repr(result.exception)
        # A clean one-line human message, not a raw traceback to stderr.
        assert "Traceback" not in result.output
        assert "error:" in result.output, result.output
        assert msg in result.output, result.output


def test_project_json_machine_readable(cli_runner, tmp_path):
    """feat-project-json-output: `envelcost project --json` prints
    Projection.to_dict() as JSON to stdout and skips the text table + summary
    line. Mirrors the JSON output `report` already ships; closes the
    inconsistency that project (the m3 commercial hook) printed only a text
    table, blocking CI/scripting integration. No new deps — to_dict() already
    exists and is tested for serializability (test_projection_to_dict_serializable).
    """
    store = tmp_path / ".envelcost"
    # Populate a 2-harness store so the projection has the product-story shape:
    # deepseek-native fits 50 seats, openai-shape (4x) does not.
    run_result = cli_runner.invoke(
        app,
        [
            "run",
            "--harnesses", "deepseek-native,openai-shape",
            "--store", str(store),
        ],
    )
    assert run_result.exit_code == 0, run_result.output

    result = cli_runner.invoke(
        app,
        ["project", "--json", "--gpus", "8xH100", "--seats", "50", "--store", str(store)],
    )
    assert result.exit_code == 0, result.output
    import json as _json
    parsed = _json.loads(result.output)
    assert parsed["gpu_count"] == 8
    assert parsed["target_seats"] == 50
    rows = {r["harness"]: r for r in parsed["rows"]}
    assert "deepseek-native" in rows
    assert rows["deepseek-native"]["fits_target"] is True
    assert "openai-shape" in rows
    assert rows["openai-shape"]["fits_target"] is False
    # --json path skips the human text table + summary line.
    assert "does NOT fit" not in result.output
    assert "total capex" not in result.output


def test_project_default_path_unchanged_without_json(cli_runner, tmp_path):
    """feat-project-json-output guard: the default (no --json) `project` path
    is unchanged — it still prints the human text table + summary line, not
    JSON.
    """
    store = tmp_path / ".envelcost"
    run_result = cli_runner.invoke(
        app,
        ["run", "--harnesses", "deepseek-native,openai-shape", "--store", str(store)],
    )
    assert run_result.exit_code == 0, run_result.output

    result = cli_runner.invoke(
        app,
        ["project", "--gpus", "8xH100", "--seats", "50", "--store", str(store)],
    )
    assert result.exit_code == 0, result.output
    # The human summary line + table are still printed.
    assert "total capex" in result.output
    assert "deepseek-native fits" in result.output
    # Not JSON.
    import json as _json
    with pytest.raises(_json.JSONDecodeError):
        _json.loads(result.output)


# --- v0.8.0 grill bug-hunt fixes (amend-envelcost-v0.8.0) ---
# fix-package-version-constant-drift + fix-report-md-misleads-on-skipped-kill-gate.

def test_version_flag_echoes_shipped_version(cli_runner):
    """fix-package-version-constant-drift: `envelcost --version` must echo the
    shipped version (the VERSION file / pyproject [project].version), not a
    stale package __version__ constant. The v0.7.0 ship left
    envelcost/__init__.py:__version__ at 0.6.0 while VERSION/pyproject said
    0.7.0, so --version printed 0.6.0 for the whole v0.7.0 line (and the demo
    gif showed 0.6.0 because docs/demo.tape runs `envelcost --version` first).
    The CLI imports and echoes envelcost.__version__ (cli.py:24,41)."""
    import envelcost
    from pathlib import Path

    result = cli_runner.invoke(app, ["--version"])
    assert result.exit_code == 0, result.output
    # The flag must echo the package __version__ constant.
    assert result.output.strip() == envelcost.__version__
    # And that constant must match the VERSION file (the source of truth).
    repo_root = Path(envelcost.__file__).resolve().parent.parent
    version_file = (repo_root / "VERSION").read_text(encoding="utf-8").strip()
    assert result.output.strip() == version_file


def test_report_md_single_harness_says_skipped_not_held(cli_runner, tmp_path):
    """fix-report-md-misleads-on-skipped-kill-gate: a single-harness
    (baseline-only) run's persisted envelcost-report.md must say the kill floor
    is SKIPPED and the gate is unevaluable — NOT "kill floor held: True". The
    CLI stdout was already honest ("kill floor (1.5x) SKIPPED (<2 harnesses)"),
    but the persisted markdown report previously ignored variance.floor_evaluable
    and rendered "kill floor held: True" / "gate passed: False", claiming the
    gate HELD when it was actually unevaluable. The report must now mirror the
    CLI's honesty (report.py _MD_TEMPLATE consumes floor_evaluable)."""
    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app, ["run", "--harnesses", "deepseek-native", "--store", str(store)]
    )
    assert result.exit_code == 0, result.output
    # CLI stdout was already honest before this fix.
    assert "skipping kill gate" in result.output

    md = (store / "envelcost-report.md").read_text(encoding="utf-8")
    # The persisted report must now surface the skipped/unevaluable status.
    assert "kill floor: skipped" in md, md
    assert "gate: unevaluable" in md, md
    # It must NOT claim the kill floor "held" for a single-harness run — the
    # old template rendered "kill floor held: True" here.
    assert "held" not in md, md


def test_report_md_two_harness_passing_says_held(cli_runner, tmp_path):
    """fix-report-md-misleads-on-skipped-kill-gate guard: a 2-harness PASSING
    run (the default deepseek-native + openai-shape, kill floor genuinely held)
    must still render 'held' / 'passed' in the persisted markdown report — the
    honesty fix must not cry wolf on the evaluable happy path."""
    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app,
        ["run", "--harnesses", "deepseek-native,openai-shape", "--store", str(store)],
    )
    assert result.exit_code == 0, result.output
    md = (store / "envelcost-report.md").read_text(encoding="utf-8")
    assert "kill floor: held" in md, md
    assert "gate: passed" in md, md
    # A genuinely-held gate must not be mislabeled as skipped/unevaluable.
    assert "skipped" not in md, md
    assert "unevaluable" not in md, md


# --- v0.9.0 grill bug-hunt fixes (amend-envelcost-v0.9.0) ---

def test_run_online_missing_api_key_clean_error(cli_runner, tmp_path, monkeypatch):
    """fix-run-online-missing-key-traceback: `run --online` without
    DEEPSEEK_API_KEY must surface a clean one-line CLI error with a non-zero
    exit code — NOT a Python traceback. Previously the RuntimeError raised by
    Runner.run_online propagated through typer and dumped a full rich
    traceback, the only documented main-path error that did so."""
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(app, ["run", "--online", "--store", str(store)])
    assert result.exit_code == 1, result.output
    # The friendly runner message, not a traceback.
    assert "DEEPSEEK_API_KEY not set" in result.output
    assert "error:" in result.output
    assert "Traceback" not in result.output
    # Nothing was measured or stored.
    assert not (store / "profiles.jsonl").exists()


def test_run_command_computes_variance_report_once(cli_runner, tmp_path, monkeypatch):
    """fix-run-command-duplicate-variance-computation: the `run` command must
    compute the variance report exactly once per invocation. Previously
    cli.py called runner.variance_report(profiles) twice — once inside the
    Reporter.render(...) arguments and again for the gate echo — the same
    pure computation running twice on every run."""
    calls: list[int] = []
    original = Runner.variance_report

    def counting(self, profiles=None):
        calls.append(1)
        return original(self, profiles)

    monkeypatch.setattr(Runner, "variance_report", counting)

    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app, ["run", "--harnesses", "openai-shape", "--store", str(store)]
    )
    assert result.exit_code == 0, result.output
    # Exactly one computation per `run` invocation (was 2 pre-fix).
    assert len(calls) == 1
    # The rendered output still carries the full gate line.
    assert "m1 variance gate" in result.output


# --- v0.11.0 grill bug-hunt fixes (amend-envelcost-v0.11.0) ---


def test_project_nonpositive_seats_clean_error(cli_runner, tmp_path):
    """fix-project-accepts-nonpositive-seats: `project --seats 0` / `-5` rendered
    a complete fits/no-fit table (negative deficits) and exited 0. Now: a clean
    one-line error, exit 1, no table, no escaping exception."""
    store = tmp_path / ".envelcost"
    for seats in ("0", "-5"):
        result = cli_runner.invoke(
            app,
            ["project", "--gpus", "8xH100", "--seats", seats, "--store", str(store)],
        )
        assert result.exit_code == 1, result.output
        assert isinstance(result.exception, SystemExit), repr(result.exception)
        assert "error:" in result.output, result.output
        assert "seats must be >= 1" in result.output, result.output
        assert "Traceback" not in result.output
        # No projection table and no verdict line.
        assert "total capex" not in result.output, result.output
        assert "does NOT fit" not in result.output


def test_empty_harness_list_is_rejected(cli_runner, tmp_path):
    """fix-empty-harness-list-silently-runs-defaults: `--harnesses ''` silently
    ran (and with --online billed) the default two-envelope grid. An explicitly
    empty list is a user error, like every other invalid harness value."""
    store = tmp_path / ".envelcost"
    for raw in ("", ","):
        result = cli_runner.invoke(
            app, ["run", "--harnesses", raw, "--store", str(store)]
        )
        assert result.exit_code == 2, result.output
        assert "empty harness list" in result.output, result.output
        assert "deepseek-native" in result.output  # the valid names are listed
    assert not (store / "profiles.jsonl").exists()


def test_project_partial_store_marks_unmeasured_not_fits(cli_runner, tmp_path):
    """fix-project-fabricates-parity-for-unmeasured-harness (end-to-end): after
    measuring ONLY claude-code-cliproxy, `project` printed openai-shape at
    1.00x / "fits" — a fabricated measurement. It must now say unmeasured."""
    store = tmp_path / ".envelcost"
    run_result = cli_runner.invoke(
        app, ["run", "--harnesses", "claude-code-cliproxy", "--store", str(store)]
    )
    assert run_result.exit_code == 0, run_result.output

    result = cli_runner.invoke(
        app, ["project", "--gpus", "8xH100", "--seats", "50", "--store", str(store)]
    )
    assert result.exit_code == 0, result.output
    assert "openai-shape unmeasured" in result.output, result.output
    assert "openai-shape fits" not in result.output
    assert "openai-shape does NOT fit" not in result.output
    # The measured harness still gets a real row (its shared-tokenizer ratio
    # means NO) and the definitional baseline still gets its verdict.
    assert "claude-code-cliproxy  3.40x    64    18     NO" in result.output, result.output
    assert "deepseek-native fits" in result.output
    # The table must not carry a fabricated openai-shape row.
    assert "openai-shape          1.00x" not in result.output


def test_project_json_reports_unmeasured_list(cli_runner, tmp_path):
    """The --json payload is what CI/scripts read: it must carry the unmeasured
    names instead of a fabricated fits_target row."""
    store = tmp_path / ".envelcost"
    run_result = cli_runner.invoke(
        app, ["run", "--harnesses", "claude-code-cliproxy", "--store", str(store)]
    )
    assert run_result.exit_code == 0, run_result.output
    result = cli_runner.invoke(
        app,
        ["project", "--json", "--gpus", "8xH100", "--seats", "50", "--store", str(store)],
    )
    assert result.exit_code == 0, result.output
    import json as _json

    parsed = _json.loads(result.output)
    assert parsed["unmeasured"] == ["openai-shape"]
    assert all(r["harness"] != "openai-shape" for r in parsed["rows"])
    assert {r["harness"] for r in parsed["rows"]} == {
        "claude-code-cliproxy",
        "deepseek-native",
    }


def test_single_task_run_skips_kill_gate(cli_runner, tmp_path):
    """fix-kill-floor-holds-on-too-small-task-sample: a 1-task run must not print
    "kill floor (1.5x) HELD" — the criterion is defined over >=3/5 tasks."""
    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app, ["run", "--task", "swe-bench-mini-001", "--store", str(store)]
    )
    assert result.exit_code == 0, result.output
    assert "HELD" not in result.output, result.output
    assert "SKIPPED" in result.output, result.output
    # The explanatory line names the sample that fell short.
    assert "skipping kill gate" in result.output
    assert "tasks: 1/3" in result.output, result.output


def test_single_task_report_md_says_skipped(cli_runner, tmp_path):
    """The persisted report regenerated by `run` must mirror the CLI: a 1-task
    sample is unevaluable, never "held"."""
    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app, ["run", "--task", "swe-bench-mini-001", "--store", str(store)]
    )
    assert result.exit_code == 0, result.output
    md = (store / "envelcost-report.md").read_text(encoding="utf-8")
    assert "kill floor: skipped" in md, md
    assert "gate: unevaluable" in md, md
    assert "held" not in md, md


# --- v0.12.0 grill bug-hunt fixes (amend-envelcost-v0.12.0) ---


def test_mixed_partial_store_report_says_skipped_not_broken(cli_runner, tmp_path):
    """fix-variance-gate-comparable-tasks (end-to-end): a mixed partial store
    (one task measured under both harnesses, others under one) must report the
    gate unevaluable, never BROKEN."""
    store = tmp_path / ".envelcost"
    r1 = cli_runner.invoke(
        app,
        [
            "run", "--harnesses", "deepseek-native,openai-shape",
            "--task", "swe-bench-mini-001", "--store", str(store),
        ],
    )
    assert r1.exit_code == 0, r1.output
    r2 = cli_runner.invoke(
        app,
        [
            "run", "--harnesses", "deepseek-native",
            "--task", "swe-bench-mini-002,swe-bench-mini-003,swe-bench-mini-004",
            "--store", str(store),
        ],
    )
    assert r2.exit_code == 0, r2.output
    result = cli_runner.invoke(app, ["report", "--store", str(store)])
    assert result.exit_code == 0, result.output

    import json as _json

    payload = _json.loads((store / "envelcost-report.json").read_text(encoding="utf-8"))
    variance = payload["variance"]
    assert variance["task_count"] == 4
    assert variance["comparable_tasks"] == 1
    assert variance["floor_evaluable"] is False
    assert variance["floor_passed"] is True  # skipped, not BROKEN

    md = (store / "envelcost-report.md").read_text(encoding="utf-8")
    assert "comparable" in md
    assert "BROKEN" not in md
    assert "kill floor: skipped" in md
    assert "gate: unevaluable" in md


def test_report_and_project_survive_non_utf8_store_row(cli_runner, tmp_path):
    """fix-non-utf8-store-decode: a non-UTF-8 row is skipped with a warning and
    both report/project still exit 0; a subsequent run self-heals the store."""
    store = tmp_path / ".envelcost"
    run_result = cli_runner.invoke(
        app,
        ["run", "--harnesses", "deepseek-native,openai-shape", "--store", str(store)],
    )
    assert run_result.exit_code == 0, run_result.output
    store_path = store / "profiles.jsonl"
    with store_path.open("ab") as f:
        f.write(b"\xff\xfe\n")

    with pytest.warns(UserWarning, match="skipping corrupt profiles.jsonl line"):
        report_result = cli_runner.invoke(app, ["report", "--store", str(store)])
    assert report_result.exit_code == 0, report_result.output
    assert "swe-bench-mini-001" in report_result.output

    with pytest.warns(UserWarning, match="skipping corrupt profiles.jsonl line"):
        project_result = cli_runner.invoke(
            app,
            ["project", "--gpus", "8xH100", "--seats", "50", "--store", str(store)],
        )
    assert project_result.exit_code == 0, project_result.output

    with pytest.warns(
        UserWarning, match="skipping corrupt profiles.jsonl line during store"
    ):
        heal_result = cli_runner.invoke(
            app,
            [
                "run", "--harnesses", "deepseek-native",
                "--task", "swe-bench-mini-001", "--store", str(store),
            ],
        )
    assert heal_result.exit_code == 0, heal_result.output
    assert b"\xff\xfe" not in store_path.read_bytes()


def test_report_and_project_survive_wrong_type_store_row(cli_runner, tmp_path):
    """fix-corrupt-store-row-type-validation: a row with every key present but
    multiplier_vs_baseline=null is skipped with the warning instead of crashing
    report/project later."""
    import json as _json

    store = tmp_path / ".envelcost"
    run_result = cli_runner.invoke(
        app,
        ["run", "--harnesses", "deepseek-native,openai-shape", "--store", str(store)],
    )
    assert run_result.exit_code == 0, run_result.output
    valid = Runner(store_dir=store).load_profiles()[0]
    bad = valid.to_dict()
    bad["task_id"] = "swe-bench-mini-999"
    bad["multiplier_vs_baseline"] = None
    with (store / "profiles.jsonl").open("a", encoding="utf-8") as f:
        f.write(_json.dumps(bad) + "\n")

    with pytest.warns(UserWarning, match="skipping corrupt profiles.jsonl line"):
        report_result = cli_runner.invoke(app, ["report", "--store", str(store)])
    assert report_result.exit_code == 0, report_result.output
    with pytest.warns(UserWarning, match="skipping corrupt profiles.jsonl line"):
        project_result = cli_runner.invoke(
            app,
            ["project", "--gpus", "8xH100", "--seats", "50", "--store", str(store)],
        )
    assert project_result.exit_code == 0, project_result.output


def test_subset_run_preserves_full_store_report_and_scopes_stdout(cli_runner, tmp_path):
    """fix-run-renders-report-from-store: a subset run after a full run must
    keep the merged 10-row report in the store while stdout shows only the
    current run's rows."""
    import json as _json

    store = tmp_path / ".envelcost"
    full = cli_runner.invoke(app, ["run", "--store", str(store)])
    assert full.exit_code == 0, full.output
    assert len(Runner(store_dir=store).load_profiles()) == 10

    subset = cli_runner.invoke(
        app, ["run", "--task", "swe-bench-mini-001", "--store", str(store)]
    )
    assert subset.exit_code == 0, subset.output

    loaded = Runner(store_dir=store).load_profiles()
    assert len(loaded) == 10
    payload = _json.loads((store / "envelcost-report.json").read_text(encoding="utf-8"))
    assert len(payload["profiles"]) == 10
    variance = payload["variance"]
    assert variance["task_count"] == 5
    assert variance["comparable_tasks"] == 5
    assert variance["floor_evaluable"] is True
    assert variance["gate_passed"] is True
    assert variance["floor_passed"] is True

    md_after_run = (store / "envelcost-report.md").read_text(encoding="utf-8")
    assert "gate: passed" in md_after_run
    assert "kill floor: held" in md_after_run

    # Stdout reflects only this invocation's two rows.
    stdout_rows = [
        line for line in subset.output.splitlines() if "swe-bench-mini-" in line
    ]
    assert len(stdout_rows) == 2
    assert all("swe-bench-mini-001" in line for line in stdout_rows)

    report_result = cli_runner.invoke(app, ["report", "--store", str(store)])
    assert report_result.exit_code == 0, report_result.output
    assert (store / "envelcost-report.md").read_text(encoding="utf-8") == md_after_run


# fix-duplicate-harness-names: repeated --harnesses names are deduplicated
# before measuring, reporting and billing.

def test_duplicate_harness_names_are_deduplicated_offline(cli_runner, tmp_path):
    import json as _json

    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app,
        [
            "run", "--harnesses", "openai-shape,openai-shape",
            "--store", str(store),
        ],
    )
    assert result.exit_code == 0, result.output
    stdout_rows = [
        line for line in result.output.splitlines() if "swe-bench-mini-" in line
    ]
    assert len(stdout_rows) == 5
    payload = _json.loads((store / "envelcost-report.json").read_text(encoding="utf-8"))
    assert len(payload["profiles"]) == 5
    md = (store / "envelcost-report.md").read_text(encoding="utf-8")
    md_rows = [line for line in md.splitlines() if line.startswith("| swe-bench-mini-")]
    assert len(md_rows) == 5
    stored_lines = [
        line
        for line in (store / "profiles.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(stored_lines) == 5
    assert {p.harness for p in Runner(store_dir=store).load_profiles()} == {
        "openai-shape"
    }


def test_duplicate_harness_names_online_bills_once(cli_runner, tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    fake = _FakeClient()
    monkeypatch.setattr(httpx, "Client", lambda *a, **k: fake)
    store = tmp_path / ".envelcost"
    result = cli_runner.invoke(
        app,
        [
            "run", "--online", "--harnesses", "openai-shape,openai-shape",
            "--store", str(store),
        ],
    )
    assert result.exit_code == 0, result.output
    # 5 tasks x 1 unique harness -> 5 POSTs, not 10.
    assert len(fake.posts) == 5
    assert len(Runner(store_dir=store).load_profiles()) == 5


def test_parse_harnesses_deduplicates_preserving_order():
    from envelcost.cli import _parse_harnesses

    assert _parse_harnesses(
        "openai-shape,openai-shape,deepseek-native,openai-shape"
    ) == ("openai-shape", "deepseek-native")


# fix-online-failure-masks-and-overwrites: failed --online calls exit non-zero
# naming the pair, never store fallback rows, and preserve prior stored rows.

class _UsageClient(_FakeClient):
    """Recording httpx.Client fake returning a configurable usage payload."""

    def __init__(self, payload: dict) -> None:
        super().__init__()
        self.payload = payload

    def post(self, url, headers=None, json=None):
        self.posts.append(json or {})
        return _PayloadResponse(self.payload)


class _PayloadResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _RaisingClient:
    """httpx.Client fake whose post() raises a transport exception."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc
        self.posts = 0

    def __enter__(self) -> "_RaisingClient":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def post(self, url, headers=None, json=None):
        self.posts += 1
        raise self.exc


class _StatusRaisingResponse:
    def __init__(self, code: int) -> None:
        self.code = code

    def raise_for_status(self) -> None:
        request = httpx.Request("POST", "https://api.deepseek.com/v1/chat/completions")
        response = httpx.Response(self.code, request=request)
        raise httpx.HTTPStatusError(
            f"HTTP {self.code}", request=request, response=response
        )

    def json(self) -> dict:
        return {}


class _StatusRaisingClient:
    def __init__(self, code: int) -> None:
        self.code = code
        self.posts = 0

    def __enter__(self) -> "_StatusRaisingClient":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def post(self, url, headers=None, json=None):
        self.posts += 1
        return _StatusRaisingResponse(self.code)


@pytest.mark.parametrize(
    "failure",
    ["connect", "read-timeout", "http-401", "http-429", "http-500"],
)
def test_online_failure_exits_nonzero_and_preserves_prior_row(
    cli_runner, tmp_path, monkeypatch, failure
):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    store = tmp_path / ".envelcost"

    # Seed a real online row (output_tokens=88).
    ok_client = _UsageClient({"usage": {"completion_tokens": 88}})
    monkeypatch.setattr(httpx, "Client", lambda *a, **k: ok_client)
    ok = cli_runner.invoke(
        app,
        [
            "run", "--online", "--harnesses", "openai-shape",
            "--task", "swe-bench-mini-001", "--store", str(store),
        ],
    )
    assert ok.exit_code == 0, ok.output
    seeded = Runner(store_dir=store).load_profiles()
    assert len(seeded) == 1 and seeded[0].output_tokens == 88

    if failure == "connect":
        failing = _RaisingClient(httpx.ConnectError("connection failed"))
    elif failure == "read-timeout":
        failing = _RaisingClient(httpx.ReadTimeout("read timed out"))
    else:
        failing = _StatusRaisingClient(int(failure.split("-")[1]))
    monkeypatch.setattr(httpx, "Client", lambda *a, **k: failing)

    with pytest.warns(UserWarning, match="online call failed"):
        result = cli_runner.invoke(
            app,
            [
                "run", "--online", "--harnesses", "openai-shape",
                "--task", "swe-bench-mini-001", "--store", str(store),
            ],
        )
    assert result.exit_code != 0, result.output
    assert "swe-bench-mini-001/openai-shape" in result.output, result.output

    loaded = Runner(store_dir=store).load_profiles()
    rows = [
        p
        for p in loaded
        if p.task_id == "swe-bench-mini-001" and p.harness == "openai-shape"
    ]
    assert len(rows) == 1
    assert rows[0].output_tokens == 88  # prior real measurement preserved


def test_online_failure_fresh_store_writes_no_fallback_rows(
    cli_runner, tmp_path, monkeypatch
):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *a, **k: _RaisingClient(httpx.ConnectError("down")),
    )
    store = tmp_path / ".envelcost"
    with pytest.warns(UserWarning, match="online call failed"):
        result = cli_runner.invoke(
            app,
            [
                "run", "--online", "--harnesses", "openai-shape",
                "--task", "swe-bench-mini-001", "--store", str(store),
            ],
        )
    assert result.exit_code != 0, result.output
    assert "swe-bench-mini-001/openai-shape" in result.output, result.output
    assert not (store / "profiles.jsonl").exists()


def test_online_success_control_stores_output_tokens(
    cli_runner, tmp_path, monkeypatch
):
    import warnings as _w

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    ok_client = _UsageClient({"usage": {"completion_tokens": 88}})
    monkeypatch.setattr(httpx, "Client", lambda *a, **k: ok_client)
    store = tmp_path / ".envelcost"
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        result = cli_runner.invoke(
            app,
            [
                "run", "--online", "--harnesses", "openai-shape",
                "--task", "swe-bench-mini-001", "--store", str(store),
            ],
        )
    assert result.exit_code == 0, result.output
    assert not any("online call failed" in str(w.message) for w in caught)
    loaded = Runner(store_dir=store).load_profiles()
    assert len(loaded) == 1
    assert loaded[0].output_tokens == 88
