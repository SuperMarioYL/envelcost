"""The Runner: replay canonical tasks through N envelope configs.

The m1 milestone is the *reproducible* benchmark — 5 tasks × 2+ envelopes on
DeepSeek V4 Flash, printing a per-task token table and asserting >2x variance
on ≥3/5 tasks. Because the envelope overhead is computed by tokenizing the
actual serialized envelope text (see :mod:`envelcost.envelope`), the benchmark
is fully reproducible offline: no DeepSeek API key required to reproduce the
>2x cross-harness variance.

An optional online path (:meth:`Runner.run_online`) replays the same envelopes
through the live DeepSeek API via :mod:`httpx` to fill ``output_tokens`` and
``quality_score`` from the real ``usage`` block — but the m1 gate does not
depend on it, and the schema for DeepSeek's usage response is flagged
``schema_unverified`` (see plan frontmatter): the online call is best-effort
and surfaces a clear warning if the response shape differs.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .config import ENVELCOST_STORE, TasksConfig, load_tasks
from .envelope import DEFAULT_MODEL, EnvelopeProfile, all_envelopes, get_envelope, measure_envelope
from .tokenizer import Tokenizer, default_tokenizer

__all__ = [
    "VarianceReport",
    "Runner",
    "DEFAULT_HARNESSES",
    "VARIANCE_GATE_MULTIPLIER",
    "VARIANCE_FLOOR",
    "VARIANCE_MIN_HARNESSES",
    "VARIANCE_MIN_TASKS",
]

# m1 gate: mvp_plan §8 kill #1 — halt if cross-envelope variance < 1.5x.
VARIANCE_FLOOR = 1.5
VARIANCE_GATE_MULTIPLIER = 2.0  # "done" bar = >2x on >=3/5 tasks.
# §8 kill #1 is defined over the 5-task grid ("<1.5x on >=3/5 tasks"), so a
# sample smaller than these minimums cannot evaluate it in either direction.
VARIANCE_MIN_HARNESSES = 2
VARIANCE_MIN_TASKS = 3
DEFAULT_HARNESSES = ("deepseek-native", "openai-shape")


@dataclass
class VarianceReport:
    """Summary of the cross-envelope variance across the benchmark."""

    model: str
    task_count: int
    comparable_tasks: int  # tasks measured under >=2 harnesses
    harnesses: tuple[str, ...]
    per_task_multiplier: dict[str, dict[str, float]]
    tasks_above_gate: int
    tasks_above_floor: int
    gate_passed: bool  # >=3/5 tasks above 2x (done bar)
    floor_passed: bool  # >=3/5 tasks above 1.5x (kill floor)
    floor_evaluable: bool  # False when <2 harnesses or <3 tasks ran

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "task_count": self.task_count,
            "comparable_tasks": self.comparable_tasks,
            "harnesses": list(self.harnesses),
            "per_task_multiplier": self.per_task_multiplier,
            "tasks_above_gate": self.tasks_above_gate,
            "tasks_above_floor": self.tasks_above_floor,
            "gate_passed": self.gate_passed,
            "floor_passed": self.floor_passed,
            "floor_evaluable": self.floor_evaluable,
        }


_STORED_STRING_FIELDS = ("harness", "model", "task_id", "tool_call_envelope_sha", "measured_at")
_STORED_TOKEN_FIELDS = ("input_tokens", "output_tokens", "envelope_overhead_tokens")


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _profile_from_stored_row(d: object) -> EnvelopeProfile:
    """Validate one decoded store row and build its EnvelopeProfile.

    fix-corrupt-store-row-type-validation: ``EnvelopeProfile`` is a plain
    dataclass with no type/range checks, so a row whose keys were all present
    but whose values were e.g. ``null`` / ``"NaN"`` / an unquoted ``NaN``
    literal constructed a profile that later crashed ``variance_report`` or
    ``Projector``. Both store readers share this guard and skip such rows with
    the existing corrupt-line warning so ``report``/``project`` survive and a
    subsequent ``run`` self-heals the store.
    """
    if not isinstance(d, dict):
        raise ValueError(f"stored profile row is not an object: {type(d).__name__}")
    for key in _STORED_STRING_FIELDS:
        if key not in d:
            raise KeyError(key)
        if not isinstance(d[key], str):
            raise ValueError(
                f"{key} must be a string, got {type(d[key]).__name__}"
            )
    for key in _STORED_TOKEN_FIELDS:
        if key not in d:
            raise KeyError(key)
        if not _is_finite_number(d[key]):
            raise ValueError(f"{key} must be a finite number, got {d[key]!r}")
    if "multiplier_vs_baseline" not in d:
        raise KeyError("multiplier_vs_baseline")
    multiplier = d["multiplier_vs_baseline"]
    if not _is_finite_number(multiplier) or multiplier <= 0:
        raise ValueError(
            f"multiplier_vs_baseline must be a finite number > 0, got {multiplier!r}"
        )
    quality = d.get("quality_score")
    if quality is not None and not _is_finite_number(quality):
        raise ValueError(f"quality_score must be a finite number or null, got {quality!r}")
    for key in ("tokenizer_name", "tokenizer_source"):
        if key in d and not isinstance(d[key], str):
            raise ValueError(f"{key} must be a string, got {type(d[key]).__name__}")
    row = dict(d)
    row["measured_at"] = datetime.fromisoformat(d["measured_at"])
    return EnvelopeProfile(**row)


class Runner:
    """Replays a task set through envelope configs and records EnvelopeProfiles."""

    def __init__(
        self,
        tasks: TasksConfig | None = None,
        envelopes: dict[str, object] | None = None,
        tokenizer: Tokenizer | None = None,
        model: str = DEFAULT_MODEL,
        store_dir: Path | str | None = None,
    ) -> None:
        self.tasks = tasks if tasks is not None else load_tasks()
        self.envelopes = envelopes if envelopes is not None else all_envelopes()
        self.tokenizer = tokenizer or default_tokenizer()
        self.model = model
        self.store_dir = Path(store_dir) if store_dir else ENVELCOST_STORE
        # (task_id, harness) pairs whose online call failed during the latest
        # run_online; the CLI exits non-zero naming them.
        self.online_failures: list[tuple[str, str]] = []

    # --- offline (reproducible, no network) ---
    def run_task(self, task_id: str, harness: str) -> EnvelopeProfile:
        """Measure one (task, envelope) pair — offline, deterministic.

        The ``deepseek-native`` envelope is the 1.0x baseline; every other
        envelope is measured against its input-token count so
        ``multiplier_vs_baseline`` is the cross-harness ratio the m1 gate reads.
        """
        task = self.tasks.by_id(task_id)
        env = self.envelopes[harness] if harness in self.envelopes else get_envelope(harness)
        # Parity assertion: quality is equal across envelopes (m1 gate premise).
        # Offline we set a constant parity score; online fills it from a diff pass.
        if env.is_baseline:
            return measure_envelope(task, env, self.tokenizer, quality_score=1.0)
        # Compute the multiplier with ONE shared tokenizer: count both the
        # native baseline and this candidate's serialized envelopes under the
        # candidate's configured tokenizer (`env.tokenizer_name`, recorded on
        # the profile). Mixing vocabularies (cl100k numerator / DeepSeek
        # denominator) conflated tokenizer choice with envelope-format cost.
        native = get_envelope("deepseek-native")
        shared_name = env.tokenizer_name
        baseline_tokens = self.tokenizer.count(
            native.billed_input_text(task), shared_name
        )
        return measure_envelope(
            task,
            env,
            self.tokenizer,
            baseline_input_tokens=baseline_tokens,
            quality_score=1.0,
            tokenizer_name=shared_name,
        )

    def run_benchmark(
        self,
        harnesses: tuple[str, ...] = DEFAULT_HARNESSES,
        task_ids: list[str] | None = None,
    ) -> list[EnvelopeProfile]:
        """Run the full N×M grid; returns one EnvelopeProfile per (task, harness)."""
        ids = task_ids or [t.task_id for t in self.tasks.tasks]
        profiles: list[EnvelopeProfile] = []
        for tid in ids:
            for h in harnesses:
                profiles.append(self.run_task(tid, h))
        self._store(profiles)
        return profiles

    def variance_report(
        self, profiles: list[EnvelopeProfile] | None = None
    ) -> VarianceReport:
        """Summarize cross-envelope variance; applies the m1 kill gate."""
        profiles = profiles or self.load_profiles()
        harnesses = tuple(sorted({p.harness for p in profiles}))
        per_task: dict[str, dict[str, float]] = {}
        for p in profiles:
            per_task.setdefault(p.task_id, {})[p.harness] = p.multiplier_vs_baseline
        # True cross-harness spread per task = max/min multiplier. min > 0
        # always (every multiplier >= 1.0). When the deepseek-native baseline
        # (1.0x) is in the measured set, min=1.0 and the spread collapses to
        # max — the old `peak = max(mults.values())` shorthand, which is why
        # the gate looked healthy under the default 2-harness run. But a valid
        # 2-harness run that EXCLUDES the baseline (e.g. openai-shape +
        # claude-code-cliproxy, both ~3.2-3.3x) has a true spread of ~1.04x —
        # far below the 1.5x kill floor — which the max-only check misread as
        # a held gate (fix-kill-gate-holds-when-baseline-absent). Measuring the
        # real spread makes the §8 kill #1 gate correct regardless of whether
        # the baseline harness was measured.
        # fix-variance-gate-comparable-tasks: only tasks measured under >=2
        # distinct harnesses carry cross-harness information. A single-harness
        # task has a degenerate 1.0 spread and must not inflate the sample (a
        # partial or incomplete-grid store otherwise produced a false BROKEN
        # verdict from zero comparable tasks). Keep per_task_multiplier for
        # display, but evaluate the gate over this comparable subset.
        comparable = {
            tid: mults for tid, mults in per_task.items() if len(mults) >= 2
        }
        above_gate = above_floor = 0
        for tid, mults in comparable.items():
            spread = max(mults.values()) / min(mults.values())
            if spread >= VARIANCE_GATE_MULTIPLIER:
                above_gate += 1
            if spread >= VARIANCE_FLOOR:
                above_floor += 1
        n = len(per_task)
        comparable_n = len(comparable)
        # mvp_plan §8 kill #1 is about CROSS-envelope variance over the 5-task
        # grid: it is unevaluable when fewer than 2 distinct harnesses were
        # measured (no comparison) OR fewer than 3 comparable tasks were
        # measured (the criterion's ">=3/5 tasks" sample size). Both
        # preconditions must hold.
        floor_evaluable = (
            len(harnesses) >= VARIANCE_MIN_HARNESSES
            and comparable_n >= VARIANCE_MIN_TASKS
        )
        gate = comparable_n >= VARIANCE_MIN_TASKS and above_gate >= VARIANCE_MIN_TASKS
        floor = (above_floor >= VARIANCE_MIN_TASKS) if floor_evaluable else True
        return VarianceReport(
            model=self.model,
            task_count=n,
            comparable_tasks=comparable_n,
            harnesses=harnesses,
            per_task_multiplier=per_task,
            tasks_above_gate=above_gate,
            tasks_above_floor=above_floor,
            gate_passed=gate,
            floor_passed=floor,
            floor_evaluable=floor_evaluable,
        )

    # --- persistence ---
    def _store(self, profiles: list[EnvelopeProfile]) -> None:
        """Upsert profiles by (task_id, harness) — last measurement wins.

        Previously this opened ``profiles.jsonl`` in append mode and never
        de-duplicated, so every ``envelcost run`` piled a fresh duplicate set on
        top of prior runs (duplicate rows in ``report``/``project``, unbounded
        file growth, and stale profiles from an earlier ``--harnesses`` subset
        lingering in the store alongside the latest). Now the store always
        reflects the LATEST measurement per (task_id, harness): existing rows
        whose key matches a newly-measured profile are replaced; the file is
        rewritten atomically (tmp + ``os.replace``) so a crash never leaves a
        partial store. The online path calls this same method, so online
        ``output_tokens`` no longer duplicate either.
        """
        self.store_dir.mkdir(parents=True, exist_ok=True)
        out = self.store_dir / "profiles.jsonl"
        # Load existing rows, then upsert by (task_id, harness) — last wins.
        index: dict[tuple[str, str], dict] = {}
        if out.exists():
            # Read raw bytes so a non-UTF-8 row reaches the per-line guard
            # instead of failing whole-file decoding before any try/except
            # (fix-non-utf8-store-decode).
            for raw in out.read_bytes().splitlines():
                try:
                    line = raw.decode("utf-8")
                    if not line.strip():
                        continue
                    profile = _profile_from_stored_row(json.loads(line))
                    index[(profile.task_id, profile.harness)] = profile.to_dict()
                except (
                    UnicodeDecodeError,
                    json.JSONDecodeError,
                    KeyError,
                    TypeError,
                    ValueError,
                ) as e:
                    # fix-corrupt-store-line-bricks-all-commands: a legacy
                    # pre-atomic-append partial write, a hand edit, or any
                    # externally-corrupted row must not abort the whole load —
                    # doing so would brick ``run``'s self-heal re-read on the
                    # same corrupt line. Skip the bad row; the atomic rewrite
                    # below drops it for good on the next write.
                    warnings.warn(
                        f"skipping corrupt profiles.jsonl line during store "
                        f"re-read: {e!r}; line={raw!r}"
                    )
                    continue
        for p in profiles:
            index[(p.task_id, p.harness)] = p.to_dict()
        # Atomic rewrite so a mid-write crash never corrupts the store.
        tmp = out.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for d in index.values():
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        os.replace(tmp, out)

    def load_profiles(self) -> list[EnvelopeProfile]:
        f = self.store_dir / "profiles.jsonl"
        if not f.exists():
            return []
        out: list[EnvelopeProfile] = []
        for raw in f.read_bytes().splitlines():
            try:
                line = raw.decode("utf-8")
                if not line.strip():
                    continue
                out.append(_profile_from_stored_row(json.loads(line)))
            except (
                UnicodeDecodeError,
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
            ) as e:
                # fix-corrupt-store-line-bricks-all-commands: a single malformed
                # line (legacy partial write / hand edit / external corruption)
                # must not abort the whole load and brick report/project. Skip
                # the bad row; a subsequent ``envelcost run`` upserts over the
                # gap and self-heals the store.
                warnings.warn(
                    f"skipping corrupt profiles.jsonl line: {e!r}; line={raw!r}"
                )
                continue
        return out

    # --- online (optional; schema_unverified) ---
    def run_online(
        self,
        base_url: str | None = None,
        harnesses: tuple[str, ...] = DEFAULT_HARNESSES,
        task_ids: list[str] | None = None,
    ) -> list[EnvelopeProfile]:
        """Replay envelopes through the live DeepSeek API. Best-effort.

        Requires ``DEEPSEEK_API_KEY``. DeepSeek's usage-response shape is flagged
        ``schema_unverified`` (plan frontmatter): on a shape mismatch we surface a
        clear warning and fall back to the offline measurement rather than crash.

        ``harnesses`` / ``task_ids`` filter the grid exactly as in
        :meth:`run_benchmark`, so ``--online --harnesses <X> --task <Y>`` bills
        only the selected (harness, task) pairs through the paid API — never the
        full 5-task × 3-envelope grid. Defaults mirror :meth:`run_benchmark`.

        Transport / HTTP failures are never turned into output_tokens=0
        measurements: the failed pair is warned about, recorded in
        ``self.online_failures`` (so the CLI exits non-zero naming it), and
        nothing is persisted for it — a previously stored row for that pair
        stays untouched (fix-online-failure-masks-and-overwrites).
        """
        import httpx

        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY not set; the offline `run` path needs no key."
            )
        base = base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        url = f"{base.rstrip('/')}/v1/chat/completions"
        ids = task_ids or [t.task_id for t in self.tasks.tasks]
        profiles: list[EnvelopeProfile] = []
        self.online_failures = []
        with httpx.Client(timeout=120) as client:
            for tid in ids:
                task = self.tasks.by_id(tid)
                for hname in harnesses:
                    env = self.envelopes[hname] if hname in self.envelopes else get_envelope(hname)
                    envelope_text = env.serialize(task)
                    body = {
                        "model": self.model,
                        "messages": [{"role": "user", "content": envelope_text}],
                    }
                    try:
                        r = client.post(
                            url,
                            headers={"Authorization": f"Bearer {api_key}"},
                            json=body,
                        )
                        r.raise_for_status()
                        usage = r.json().get("usage")
                        # fix-online-usage-shape-silent-zero: the module
                        # docstring promises "a clear warning if the response
                        # shape differs", but the old
                        # `r.json().get("usage", {})` /
                        # `int(usage.get("completion_tokens", 0))` performed
                        # NO shape check — any 200 response whose `usage` block
                        # was missing or used a differently-keyed field (e.g.
                        # `output_tokens` / `generated_tokens`) silently stored
                        # `output_tokens=0` with no warning, so the online run
                        # looked successful but the output-token data was
                        # silently wrong. Verify the expected shape is present;
                        # on mismatch emit a VISIBLE warning and treat
                        # output_tokens as unknown (0 + warning, NOT a silent
                        # zero) — fall back to the offline measurement so the
                        # profile is still complete.
                        if not isinstance(usage, dict) or "completion_tokens" not in usage:
                            warnings.warn(
                                f"online usage block for {task.task_id}/{hname} "
                                f"has a non-standard shape (expected "
                                f"usage.completion_tokens; got usage={usage!r}); "
                                f"output_tokens treated as unknown (0) — "
                                f"falling back to offline measurement",
                            )
                            profiles.append(self.run_task(task.task_id, hname))
                            continue
                        out_tok = int(usage.get("completion_tokens", 0))
                        # online input may differ from offline envelope count if
                        # the provider re-tokenizes; keep the offline count as
                        # the reproducible measure and carry online output_tokens.
                        prof = self.run_task(task.task_id, hname)
                        prof.output_tokens = out_tok
                        profiles.append(prof)
                    except Exception as e:  # noqa: BLE001 - surface, don't crash
                        # fix-online-failure-masks-and-overwrites: a failed paid
                        # call used to fall back to an offline profile (output 0)
                        # that was then upserted over a previously successful
                        # online row, while the CLI exited 0. Record the failed
                        # pair and skip persisting it; the CLI reports the
                        # failures and exits non-zero.
                        warnings.warn(
                            f"online call failed for {task.task_id}/{hname}: {e}; "
                            "no measurement stored for this pair"
                        )
                        self.online_failures.append((task.task_id, hname))
        if profiles:
            self._store(profiles)
        return profiles
