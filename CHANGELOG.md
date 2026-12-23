# Changelog

All notable changes to **envelcost** are documented here. Versions follow the
grill bug-hunt amendment cadence. Each entry lists the fix-ids from the
amendment findings YAML.

## [0.12.0] — 2026-12-24

The v0.12.0 grill bug-hunt (amend-envelcost-v0.12.0). Eight fixes: the m1 gate
now scores only comparable tasks, measured envelopes serialize as UTF-8 wire
JSON, the store tolerates non-UTF-8 and wrong-typed rows, `run` renders its
persisted report from the merged store, failed `--online` calls no longer
masquerade as measurements, duplicate `--harnesses` names are deduplicated, and
profiles record tokenizer provenance while the multiplier uses one shared
tokenizer.

### Fixed

- **fix-variance-gate-comparable-tasks** (`envelcost/runner.py`,
  `envelcost/report.py`, `envelcost/cli.py`): the m1 gate counted every stored
  task, so single-harness tasks (degenerate 1.0 spread) inflated the sample and
  partial or disjoint stores produced a false "kill floor: BROKEN" verdict.
  Only tasks measured under >=2 harnesses are evaluated now; `task_count` and
  `comparable_tasks` are both exposed in `to_dict()` and the persisted report
  markdown, and insufficient comparable samples say skipped/unevaluable.
- **fix-openai-envelope-utf8-serialization** (`envelcost/envelope.py`):
  `ToolDef.openai_block` and the nested `call_args` serialization now pass
  `ensure_ascii=False`, measuring UTF-8 wire JSON instead of `\uXXXX` escapes
  (49 tokens vs 91 for the Chinese fixture; ASCII output unchanged).
- **fix-non-utf8-store-decode** (`envelcost/runner.py`): both store readers
  decode line-by-line so a single non-UTF-8 byte reaches the corrupt-row guard
  instead of raising `UnicodeDecodeError` before it; the bad row is skipped with
  the existing warning and `run`'s atomic rewrite self-heals the store.
- **fix-corrupt-store-row-type-validation** (`envelcost/runner.py`): a shared
  row validator rejects null/`"NaN"`/unquoted-`NaN` numeric values, wrong-typed
  strings and invalid timestamps before constructing `EnvelopeProfile`, so
  `report`/`project` survive and `run` self-heals instead of crashing later.
- **fix-run-renders-report-from-store** (`envelcost/cli.py`): a supported
  subset run (`run --task ...`) now renders the persisted report from the
  merged store after upsert, keeping the full-store report consistent with
  `profiles.jsonl` and `envelcost report`; stdout remains scoped to the current
  invocation.
- **fix-online-failure-masks-and-overwrites** (`envelcost/runner.py`,
  `envelcost/cli.py`): failed `--online` calls (transport, timeout, HTTP
  errors) are recorded per `(task_id, harness)` and never persisted as
  `output_tokens=0` fallbacks; prior stored rows stay intact and the CLI exits
  non-zero naming every failed pair.
- **fix-duplicate-harness-names** (`envelcost/cli.py`): `_parse_harnesses`
  deduplicates validated names preserving first-seen order, so repeated
  `--harnesses` values no longer double measure, report or bill.
- **fix-tokenizer-provenance-and-multiplier-basis** (`envelcost/envelope.py`,
  `envelcost/runner.py`, `envelcost/report.py`, `envelcost/tokenizer.py`,
  `README.md`, `README.en.md`): profiles and reports record `tokenizer_name`
  and `tokenizer_source` (`real` or `fallback`), and `multiplier_vs_baseline`
  counts both the baseline and candidate envelopes with one shared tokenizer
  (cl100k fixture: 9102/2970 = 3.065 rather than the mixed-vocabulary 2.528).

### Tests

- Variance gate: comparable-task evaluation against mixed partial stores, a
  disjoint incomplete grid and the full 5×2 run; `task_count` /
  `comparable_tasks` in report JSON and Markdown; single-task skip unchanged.
- Envelope: UTF-8 openai-shape blocks and nested `call_args` (Chinese fixture
  49 tokens vs 91; ASCII fixture unchanged at 43).
- Store: non-UTF-8 rows, null/`"NaN"`/unquoted-`NaN` numeric values and
  wrong-typed strings are skipped with the corrupt-line warning; `run` heals
  the store while keeping valid rows.
- CLI/online: subset run renders the merged-store report consistently; failed
  `--online` calls exit non-zero, name the failed pairs, and preserve prior
  rows; duplicate `--harnesses` names measure/report/bill once.
- Tokenizer: profiles and reports record `tokenizer_name` / `tokenizer_source`,
  and the multiplier equals the ratio of one shared tokenizer's counts.

## [0.11.0] — 2026-11-20

The v0.11.0 grill bug-hunt (amend-envelcost-v0.11.0). Four fixes, all on the two
surfaces the product demos — the m1 gate line and the `project` table. No
feature and no new CLI surface: every change removes a verdict or number the
input could not support. The 65 prior tests still pass; 12 regression tests are
added (77 total).

### Fixed

- **fix-project-accepts-nonpositive-seats** (`envelcost/projector.py`): a
  `--seats 0` or `--seats -5` target rendered a complete projection table —
  negative deficits, every harness "fits" — and exited 0. The seat target is
  half the projection's input, so it now gets the same `<= 0` guard the GPU
  count already has in `parse_gpu_spec`: `Projector.project` raises
  `ValueError("target seats must be >= 1, ...")`, and the `project` command
  turns it into `error: ...` with exit 1 and no table.
- **fix-empty-harness-list-silently-runs-defaults** (`envelcost/cli.py`):
  `--harnesses ""` (an unset shell variable, a stray comma) fell through
  `tuple(parts) or DEFAULT_HARNESSES` to the default two-envelope grid, silently
  running — and with `--online`, billing — harnesses the caller meant to
  exclude. An explicitly empty list is now a usage error naming the valid
  harnesses.
- **fix-project-fabricates-parity-for-unmeasured-harness**
  (`envelcost/projector.py`): `multiplier_for` returned 1.0 for any harness with
  no measured profile, so a store measured with only `claude-code-cliproxy`
  projected `openai-shape` at 1.00x and "fits" — a fabricated measurement on the
  commercial hook. Only the baseline (1.0x by definition) keeps that ratio; an
  unmeasured non-baseline harness now has no multiplier, gets no row and no fit
  verdict, and is reported on `Projection.unmeasured` (printed by the human
  summary, emitted as `"unmeasured": [...]` by `project --json`).
- **fix-kill-floor-holds-on-too-small-task-sample** (`envelcost/runner.py`):
  `envelcost run --task swe-bench-mini-001` printed "kill floor (1.5x) HELD"
  from a one-task sample, although mvp_plan §8 kill #1 is defined over ">=3/5
  tasks". `VarianceReport.floor_evaluable` now requires >=2 distinct harnesses
  **and** >=3 tasks (`VARIANCE_MIN_HARNESSES` / `VARIANCE_MIN_TASKS`, shared
  with the done-bar gate), so the CLI and the persisted report markdown say
  "skipped / unevaluable" and name the sampled harness/task counts instead of
  inventing a verdict.

## [0.10.0] — 2026-10-16

The v0.10.0 grill bug-hunt (amend-envelcost-v0.10.0). Two fixes: the
last remaining main-path CLI traceback, and release-asset hygiene. No behavior
change to the variance/runner/projector logic (pinned by the 65 prior tests).

### Fixed

- **fix-project-gpus-spec-traceback** (`envelcost/cli.py`): every bad `--gpus`
  input (no-`x` spec, reversed `H100x8`, `0xH100`, `-2xH100`, unknown chip
  `8xTPU`) raised a bare `ValueError` from `parse_gpu_spec`/`resolve_gpu`
  (`envelcost/config.py`) that escaped the `project` command uncaught — under
  typer's pretty-exceptions handler, every real-terminal invocation printed a
  full rich Traceback panel (verified against shipped v0.9.0: frames
  cli.py → projector.py → config.py). The v0.5.0 changelog claimed a clean
  error, and the existing regression test passed vacuously: it asserted only
  `"Traceback" not in result.output`, which click's `CliRunner` guarantees by
  capturing `result.exception` without printing it. The `project` command now
  catches the `ValueError` and echoes the same friendly one-line message with
  exit code 1 (mirroring the v0.9.0 `run --online` missing-key guard). The
  strengthened test asserts `result.exception is None` and the friendly message
  per bad-spec class, so the vacuous pass is no longer possible.
- **fix-release-assets-junk-gitignore** (release pipeline): the v0.9.0 GitHub
  release shipped three assets — `default.gitignore` (junk),
  `envelcost-0.9.0-py3-none-any.whl`, `envelcost-0.9.0.tar.gz`. `uv build`
  drops a `.gitignore` into `dist/` and the publish flow uploads every file in
  `dist/`; `release.yml` is artifacts-only, so the manual publish is the sole
  asset owner. The v0.10.0 publish deletes `dist/.gitignore` immediately after
  the build so the release carries exactly wheel + sdist and nothing else.

## [0.9.0] — 2026-09-12

The v0.9.0 grill bug-hunt (amend-envelcost-v0.9.0). Headline: the wheel build
has been broken since the first release — this version makes the package
installable from source for the first time.

### Fixed

- **fix-wheel-build-duplicate-tasks-include** (`pyproject.toml`): the wheel
  target declared `packages = ["envelcost"]` (which already carries
  `envelcost/tasks/swe-bench-mini.yaml`) AND a force-include mapping
  `"envelcost/tasks" -> "envelcost/tasks"`, so hatchling added the same file
  to the archive twice and hard-failed with "A second file is being added to
  the wheel archive at the same path: `envelcost/tasks/swe-bench-mini.yaml`".
  The release workflow's `python -m build` step failed on EVERY tag from
  v0.1.0 through v0.8.0 (8/8 red release runs), meaning the repo never
  produced a buildable wheel and `pip install
  git+https://github.com/SuperMarioYL/envelcost` was broken for every user;
  CI never caught it because the smoke test installs editable. The redundant
  force-include is removed — a regression test now drives hatchling's
  WheelBuilder (the same builder `python -m build` invokes) on every run and
  asserts the tasks YAML ships in the wheel.
- **fix-readme-install-commands-404** (`examples/quickstart.sh`): the
  v0.8.0 READMEs led with `uv tool install envelcost` / `pipx install
  envelcost`, but the package has never been published to PyPI (the release
  workflow's PyPI job is opt-in and was never enabled — and could not have
  succeeded while the wheel build failed), so the documented install path
  404'd at minute zero. The README rewrite that landed on main after the
  v0.8.0 tag already replaced both install sections with a working
  clone-and-editable flow; this release fixes the remaining surface
  (`examples/quickstart.sh`'s bare `uvx envelcost` mention → the git-source
  form that now verifiably builds) and adds a docs regression test pinning
  all doc surfaces against regressing to a bare PyPI instruction.
- **fix-run-online-missing-key-traceback** (`envelcost/cli.py`): `envelcost
  run --online` without `DEEPSEEK_API_KEY` dumped a full Python traceback
  (the RuntimeError from `Runner.run_online`) instead of a clean CLI error —
  the only documented main-path error that did so. The CLI now surfaces the
  runner's friendly one-line message with exit code 1 and no traceback.
- **fix-run-command-duplicate-variance-computation** (`envelcost/cli.py`):
  the `run` command computed `variance_report(profiles)` twice per
  invocation (once inside the `Reporter.render(...)` arguments, once for the
  gate echo). It is now computed once and reused; a regression test asserts
  exactly one call per run.
- **fix-readme-roadmap-claims-drift** (no code change — resolved upstream):
  the defect this fix targeted (the v0.8.0 READMEs' roadmap section: an
  unchecked m2 box for long-shipped functionality and a stale "2.83–3.27x"
  multiplier range vs the measured 2.81–2.99x) was removed by the post-tag
  README rewrite that landed on main before this iteration. The rewritten
  READMEs' recorded demo numbers were verified against the shipped
  `presentation-demo` output (12/37 tokens, exact match), and a guard test
  now pins those recorded counts to the computed values so future drift
  fails CI instead of misleading readers.

### Tests

- Wheel-build regression: hatchling `WheelBuilder` build succeeds and
  `envelcost/tasks/swe-bench-mini.yaml` is present in the artifact
  (the artifact-producing path CI never exercised).
- Docs regression: no shipped doc (README.md, README.en.md,
  examples/quickstart.sh) instructs a bare PyPI install command.
- README recorded demo counts equal the computed ToolDef/Tokenizer counts.
- `run --online` without the API key exits 1 with the friendly message and
  no traceback; nothing is measured or stored.
- `Runner.variance_report` is called exactly once per `run` invocation.

## [0.8.0] — 2026-08-31

The v0.8.0 grill bug-hunt (amend-envelcost-v0.8.0). Two honest version/report
drift fixes; no behavior change to the core variance/runner logic (which the
6 prior grill iterations pin with adversarial tests).

### Fixed

- **fix-package-version-constant-drift** (`envelcost/__init__.py`): the package
  `__version__` constant was still `0.6.0` after the v0.7.0 ship — every other
  version surface (VERSION, `pyproject.toml [project].version`, CHANGELOG) had
  been bumped to 0.7.0, but `__init__.py` was missed. The CLI's `--version`
  callback imports and echoes this constant
  (`from . import __version__` / `typer.echo(__version__)`), so
  `envelcost --version` printed `0.6.0` for the entire v0.7.0 line. The stale
  value also leaked into the rendered demo asset: `docs/demo.tape` runs
  `envelcost --version` as its first step, so `assets/demo.gif` showed `0.6.0`.
  Now bumped to `0.8.0` and kept in lockstep with VERSION + pyproject; a
  regression test asserts `envelcost.__version__` equals the VERSION file and
  that the `--version` CLI flag echoes the same string, so a future bump cannot
  silently desync again.
- **fix-report-md-misleads-on-skipped-kill-gate** (`envelcost/report.py`): the
  persisted `envelcost-report.md` variance-gate section printed
  `gate passed: {{ variance.gate_passed }}` and
  `kill floor held: {{ variance.floor_passed }}` but ignored
  `variance.floor_evaluable` (which `VarianceReport.to_dict()` already emits).
  So a single-harness (baseline-only) run — where `floor_evaluable=False` and
  `floor_passed=True` ONLY because the gate is skipped — rendered the written
  report as "kill floor held: True" / "gate passed: False", claiming the kill
  floor HELD when it was actually unevaluable, and making "gate passed: False"
  read like a done-bar failure rather than "cannot be evaluated with one
  harness". The CLI stdout was already honest ("kill floor (1.5x) SKIPPED (<2
  harnesses)"); the persisted report now mirrors it: the gate line says
  "unevaluable (<2 harnesses measured)" / "passed" / "not yet", and the
  kill-floor line says "skipped (<2 harnesses)" / "held" / "BROKEN — halt". No
  data-model change — `to_dict()` already carried the flag; one localized
  template edit.

### Tests

- Added `tests/test_runner.py` coverage: `envelcost.__version__` equals the
  VERSION file string and the `pyproject.toml [project].version` field, and
  the `envelcost --version` CLI flag echoes that same string — guarding against
  a future version bump silently desyncing the package constant from VERSION /
  pyproject (the v0.7.0 regression).
- Added `tests/test_runner.py` coverage: a single-harness
  (`--harnesses deepseek-native`) run's persisted `envelcost-report.md` says
  the gate is "unevaluable" and the kill floor is "skipped" — NOT "held" — so
  the written report is as honest as the CLI stdout; a 2-harness passing run
  still says "held" / "passed".

## [0.7.0] — 2026-08-23

The v0.7.0 grill bug-hunt (amend-envelcost-v0.7.0). One HIGH-severity
read-side robustness fix; no contract change on the standard happy path.

### Fixed

- **fix-corrupt-store-line-bricks-all-commands** (`envelcost/runner.py`): both
  store read loops did an unguarded per-line `json.loads` — `_store`'s
  re-read-before-upsert (the self-heal path) and `load_profiles`' parse
  (`json.loads` + `datetime.fromisoformat` + `EnvelopeProfile(**d)`) — so a
  single malformed line (a partial write left by a killed pre-v0.3.0
  append-mode run, a hand-edited store, or any externally-corrupted row)
  raised `JSONDecodeError`/`TypeError` and aborted the whole load. This bricked
  every store-touching command: `report` and `project` (via `load_profiles`)
  traceback, and `run` could not recover because `_store` itself re-read the
  existing file before upserting, crashing on the same corrupt line instead of
  overwriting it — the user had to manually delete `.envelcost/profiles.jsonl`.
  The per-line parse is now wrapped in `try/except` that skips the bad row with
  a visible `warnings.warn`; the existing atomic tmp+`os.replace` write path is
  untouched, so a subsequent `envelcost run` upserts over the gap and self-heals
  the store. This is a localized read-side robustness guard against
  legacy/externally-corrupted stores, not a producer change.

### Tests

- Added `tests/test_runner.py` coverage: a store containing one good line
  plus one un-JSON-parseable line is loaded by `load_profiles` without raising
  (the good row survives, the bad row is skipped with a warning); a fresh
  `run_benchmark` re-reads the corrupt store via `_store` without crashing and
  the atomic rewrite self-heals it (no corrupt line remains afterward).

## [0.6.0] — 2026-08-19

The v0.6.0 grill bug-hunt (amend-envelcost-v0.6.0). Two correctness/security
fixes; no behavior change on the standard happy path.

### Fixed

- **fix-online-usage-shape-silent-zero** (`envelcost/runner.py`): the online
  `run_online` path did no shape check on the DeepSeek `usage` block —
  `r.json().get("usage", {})` / `int(usage.get("completion_tokens", 0))`
  silently stored `output_tokens=0` for any 200 response whose `usage` block
  was missing or used a differently-keyed field (e.g. `output_tokens` /
  `generated_tokens`), contradicting the module docstring's promise of "a
  clear warning if the response shape differs." A non-standard/missing usage
  shape now emits a visible `warnings.warn` and treats `output_tokens` as
  unknown (0 + warning, not a silent zero), falling back to the offline
  measurement so the profile row stays complete.
- **fix-tokenizer-trust-remote-code-unpinned** (`envelcost/tokenizer.py`):
  `AutoTokenizer.from_pretrained("deepseek-ai/deepseek-coder-1.3b-instruct",
  trust_remote_code=True)` fetched the latest HuggingFace `main` revision with
  no `revision=` pin and executed custom `tokenization_*.py`/`modeling_*.py`
  files from the repo — an RCE risk on a compromised/MitM'd revision. The load
  now pins a known-good commit (`revision=<sha>`) and sets
  `trust_remote_code=False` (the 1.3b-instruct tokenizer ships a standard fast
  tokenizer that needs no custom code); if the pinned snapshot is unavailable
  (offline / HF down), the deterministic `_approx_count` fallback keeps the m1
  gate reproducible without attempting remote-code execution.

### Tests

- Added `tests/test_runner.py` coverage: non-standard online `usage` shapes
  (different key / empty / absent / wrong type) warn instead of silently
  zeroing; the standard shape reads `output_tokens` with no false warning; the
  DeepSeek tokenizer load pins a 40-char commit revision with
  `trust_remote_code=False`; a failed pinned load falls back to `_approx_count`.
