"""envelcost CLI — typer entrypoint: run / report / project.

Three commands map to the m1/m2/m3 milestones:

* ``envelcost run`` (m1+m2) — replay the 5-task benchmark through N envelope
  configs and store :class:`~envelcost.envelope.EnvelopeProfile` records to
  ``.envelcost/``. Offline + reproducible by default; the m1 variance gate is
  asserted on the printed table.
* ``envelcost report`` (m2) — read the stored profiles and print the per-envelope
  token-cost table + write ``envelcost-report.{json,md}``.
* ``envelcost project`` (m3) — read the measured multipliers and project a fixed
  GPU cluster's per-harness seat-capacity + cost/seat. The commercial hook.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer

from . import __version__
from .envelope import ENVELOPE_NAMES
from .projector import AMORTIZATION_YEARS, Projector
from .report import Reporter, render_table
from .runner import (
    DEFAULT_HARNESSES,
    VARIANCE_MIN_HARNESSES,
    VARIANCE_MIN_TASKS,
    Runner,
)

app = typer.Typer(
    name="envelcost",
    help="Per-harness DeepSeek tool-call-envelope token-cost profiler.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Print the envelcost version and exit.",
    ),
) -> None:
    """Per-harness DeepSeek tool-call-envelope token-cost profiler."""


def _parse_harnesses(raw: str) -> tuple[str, ...]:
    parts = [h.strip() for h in raw.split(",") if h.strip()]
    if not parts:
        # An explicitly empty list (an unset shell var, a stray comma) is a user
        # error like any other invalid harness value. It previously fell through
        # `tuple(parts) or DEFAULT_HARNESSES` to the default two-envelope grid —
        # silently running (and, with --online, billing) harnesses the caller
        # thought they had excluded.
        raise typer.BadParameter(
            f"empty harness list. valid: {', '.join(ENVELOPE_NAMES)}"
        )
    bad = [h for h in parts if h not in ENVELOPE_NAMES]
    if bad:
        raise typer.BadParameter(
            f"unknown harness(es): {', '.join(bad)}. valid: {', '.join(ENVELOPE_NAMES)}"
        )
    # Deduplicate while preserving first-seen order: repeated names previously
    # measured/reported/billed each (task, harness) pair twice while the store
    # kept one row per pair (fix-duplicate-harness-names).
    return tuple(dict.fromkeys(parts))


def _resolve_task_ids(all_ids: list[str], task: str) -> list[str]:
    """Resolve a ``--task`` value into concrete task ids for the online path.

    The default ``swe-bench-mini`` is the shared set prefix of all 5 canonical
    tasks, so it resolves to the full set; a specific id like
    ``swe-bench-mini-001`` resolves to just that task. Comma-separated lists are
    accepted. Each part matches either an exact id or a prefix. Raises
    :class:`typer.BadParameter` if nothing matches, so a typoed ``--task`` is
    surfaced before any API call is billed.
    """
    parts = [p.strip() for p in task.split(",") if p.strip()]
    selected: list[str] = []
    for p in parts:
        # Per-part match tracking: a comma-list part that matches NO task id
        # (a typo, or a too-short second id like `swe-bench-mini-001,002`) must
        # surface as BadParameter before any measurement or paid API call —
        # not be silently truncated to the subset that did match
        # (fix-task-resolver-silently-drops-nonmatching-list-parts). The old
        # aggregate-only `if not selected` guard fired only when NO part
        # matched anything, so `--task swe-bench-mini-001,foo` quietly ran a
        # one-task subset and --online billed an incomplete grid. The hit flag
        # is set on the id match independent of the dedup guard, so a part
        # that only re-matches an already-selected id still counts as matched.
        matched_this_part = False
        for tid in all_ids:
            if tid == p or tid.startswith(p):
                matched_this_part = True
                if tid not in selected:
                    selected.append(tid)
        if not matched_this_part:
            raise typer.BadParameter(
                f"no tasks match --task part '{p}'. available: {', '.join(all_ids)}"
            )
    if not selected:
        raise typer.BadParameter(
            f"no tasks match --task '{task}'. available: {', '.join(all_ids)}"
        )
    return selected


def _same_profile_set(a, b) -> bool:
    """True when two profile lists hold identical rows (ignoring order)."""
    def signature(profiles):
        return sorted(json.dumps(p.to_dict(), sort_keys=True) for p in profiles)

    return signature(a) == signature(b)


@app.command()
def run(
    task: str = typer.Option(
        "swe-bench-mini", "--task", "-t", help="Benchmark task set id."
    ),
    harnesses: str = typer.Option(
        ",".join(DEFAULT_HARNESSES),
        "--harnesses", "-H",
        help=f"Comma-separated envelope configs. valid: {', '.join(ENVELOPE_NAMES)}",
    ),
    online: bool = typer.Option(
        False, "--online", help="Replay through the live DeepSeek API (needs DEEPSEEK_API_KEY)."
    ),
    store: Optional[Path] = typer.Option(
        None, "--store", help="Override the .envelcost store directory."
    ),
) -> None:
    """Replay the benchmark through N envelope configs and assert the m1 gate."""
    harness_list = _parse_harnesses(harnesses)
    runner = Runner(store_dir=store) if store else Runner()
    # Resolve --task once and forward it into BOTH the online and offline paths
    # so `envelcost run --task swe-bench-mini-001` measures only that task in
    # either mode (fix-offline-run-ignores-task-filter: previously the offline /
    # default branch called run_benchmark with no task_ids, so --task was a dead
    # option in offline mode — the v0.2.0 fix only closed the online half).
    task_ids = _resolve_task_ids(
        [t.task_id for t in runner.tasks.tasks], task
    )
    if online:
        try:
            profiles = runner.run_online(harnesses=harness_list, task_ids=task_ids)
        except RuntimeError as e:
            # The only RuntimeError run_online raises is the missing-API-key
            # guard (runner.py) — surface it as a clean one-line CLI error
            # with a non-zero exit, not a Python traceback. Every other
            # user-input error in this CLI already reports this way
            # (fix-run-online-missing-key-traceback).
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(1)
    else:
        profiles = runner.run_benchmark(harnesses=harness_list, task_ids=task_ids)
    if runner.online_failures:
        # fix-online-failure-masks-and-overwrites: failed paid calls are not
        # persisted or overwritten with output_tokens=0 fallbacks, and the run
        # exits non-zero naming every failed (task, harness) pair.
        failed = ", ".join(f"{tid}/{h}" for tid, h in runner.online_failures)
        if profiles:
            typer.echo(render_table(profiles))
            typer.echo("")
        typer.echo(f"error: online call(s) failed: {failed}", err=True)
        raise typer.Exit(1)
    # Compute the variance report ONCE for stdout, then render the PERSISTED
    # report from the merged store so a supported subset run (`run --task ...`)
    # does not overwrite the full-store report with a contradictory subset
    # (fix-run-renders-report-from-store). When the store matches the current
    # run (fresh store / full run) the already-computed report is reused.
    vr = runner.variance_report(profiles)
    merged = runner.load_profiles()
    if _same_profile_set(merged, profiles):
        report_profiles, report_vr = profiles, vr
    else:
        report_profiles = merged
        report_vr = runner.variance_report(merged)
    Reporter(store_dir=runner.store_dir).render(report_profiles, report_vr.to_dict())
    typer.echo(render_table(profiles))
    typer.echo("")
    if vr.floor_evaluable:
        floor_status = "HELD" if vr.floor_passed else "BROKEN — halt"
    else:
        floor_status = "SKIPPED (<2 harnesses or <3 comparable tasks)"
    typer.echo(
        f"m1 variance gate: {vr.tasks_above_gate}/{vr.comparable_tasks} comparable "
        f"tasks above 2.0x (done bar {'PASSED' if vr.gate_passed else 'NOT YET'}); "
        f"kill floor (1.5x) {floor_status}"
    )
    if not vr.floor_evaluable:
        # mvp_plan §8 kill #1 is about cross-envelope variance over >=3/5 tasks;
        # a smaller comparable sample (one harness, or a `--task` subset) cannot
        # evaluate it — surface both counts and do NOT report a HELD/BROKEN
        # verdict.
        typer.echo(
            f"insufficient sample for cross-variance evaluation "
            f"(harnesses: {len(vr.harnesses)}/{VARIANCE_MIN_HARNESSES}, "
            f"tasks: {vr.comparable_tasks}/{VARIANCE_MIN_TASKS} comparable of "
            f"{vr.task_count} measured); skipping kill gate"
        )
    elif not vr.floor_passed:
        typer.echo(
            "WARNING: cross-envelope variance below 1.5x on >=3/5 tasks — "
            "core thesis falsified (mvp_plan §8 kill #1). Halt.",
            err=True,
        )
        sys.exit(1)


@app.command()
def report(
    store: Optional[Path] = typer.Option(
        None, "--store", help="Override the .envelcost store directory."
    ),
) -> None:
    """Render the per-envelope token-cost table + write JSON/MD to the store."""
    runner = Runner(store_dir=store) if store else Runner()
    profiles = runner.load_profiles()
    if not profiles:
        typer.echo(
            "no profiles found — run `envelcost run` first.", err=True
        )
        raise typer.Exit(1)
    table = Reporter(store_dir=runner.store_dir).render(
        profiles, runner.variance_report(profiles).to_dict()
    )
    typer.echo(table)
    typer.echo(
        f"\nwrote: {runner.store_dir / 'envelcost-report.md'} "
        f"+ {runner.store_dir / 'envelcost-report.json'}"
    )


def _fit_verdict(projection, harness: str) -> str:
    """Render one harness's fit verdict, keeping "unmeasured" distinct.

    `fits_harness` returns None when there is no row (no measurement), and the
    old truthiness check printed that as "does NOT fit" — a false verdict
    (fix-project-summary-false-not-fit). The opposite collapse — projecting an
    unmeasured harness at 1.0x so it "fits" — is now also impossible, because
    `project` omits such rows (fix-project-fabricates-parity-for-unmeasured-harness).
    """
    fits = projection.fits_harness(harness)
    if fits is None:
        return f"{harness} unmeasured"
    return f"{harness} {'fits' if fits else 'does NOT fit'}"


@app.command()
def project(
    gpus: str = typer.Option(
        "8xH100", "--gpus", "-g", help="GPU cluster spec, e.g. 8xH100 / 4xH200 / 2xH3."
    ),
    seats: int = typer.Option(
        50, "--seats", "-s", help="Target concurrent coding-agent seats."
    ),
    store: Optional[Path] = typer.Option(
        None, "--store", help="Override the .envelcost store directory."
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help=(
            "Print the projection as JSON to stdout (machine-readable) and skip "
            "the text table + summary line. Mirrors the JSON output `report` "
            "already ships; enables CI/scripting integration that gates a deploy "
            "on whether deepseek-native fits the target seats."
        ),
    ),
) -> None:
    """Project per-harness seat-capacity + cost/seat onto a fixed GPU cluster."""
    projector = Projector.from_store(store) if store else Projector.from_store()
    try:
        projection = projector.project(gpus, seats)
    except ValueError as e:
        # parse_gpu_spec / resolve_gpu (config.py) raise ValueError with the
        # friendly message for every bad --gpus input (no-'x' spec, reversed
        # 'H100x8', 0/negative count, unknown chip). Left uncaught, typer's
        # pretty-exceptions handler dumps a full rich traceback in a real
        # terminal — the last main-path error that did so, contradicting the
        # v0.5.0 changelog claim. Surface the same clean one-line error +
        # non-zero exit the other user-input paths use
        # (fix-project-gpus-spec-traceback), mirroring the run --online
        # missing-key guard above.
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    if json_output:
        # Machine-readable path: print Projection.to_dict() as JSON and skip the
        # human text table + summary line. No new deps; to_dict() already
        # exists and is tested for serializability.
        typer.echo(json.dumps(projection.to_dict(), ensure_ascii=False))
        return
    typer.echo(
        f"cluster: {projection.gpu_count}×{projection.gpu.label}  "
        f"target seats: {projection.target_seats}  "
        f"total capex: ¥{projection.total_capex_cny:,.0f}"
    )
    typer.echo("")
    typer.echo(
        f"{'harness':<20} {'mult':>6} {'raw':>5} {'eff':>5} "
        f"{'fits':>6} {'deficit':>8} {'¥/seat':>12} {'¥/seat/yr':>11}"
    )
    typer.echo("-" * 82)
    for r in projection.rows:
        fits = "yes" if r.fits_target else "NO"
        typer.echo(
            f"{r.harness:<20} {r.multiplier:>5.2f}x {r.raw_seats:>5} "
            f"{r.effective_seats:>5} {fits:>6} {r.deficit:>+8} "
            f"¥{r.capex_per_seat_cny:>10,.0f} ¥{r.annual_cost_per_seat_cny:>9,.0f}"
        )
    typer.echo("")
    typer.echo(
        f"on {projection.gpu_count}×{projection.gpu.name} / {seats} seats: "
        f"{_fit_verdict(projection, 'deepseek-native')}, "
        f"{_fit_verdict(projection, 'openai-shape')} "
        f"(capex amortized over {AMORTIZATION_YEARS}y)"
    )
    if projection.unmeasured:
        typer.echo(
            "unmeasured (no profiles in the store): "
            + ", ".join(projection.unmeasured)
            + " — run `envelcost run --harnesses <name>` to project them"
        )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
