"""The hulder command: parse, call check_snapshots, print the Report, exit with its code.

No statistics live here (docs/design.md §4). Exit codes follow docs/design.md §4: the verdict's code, 1 for
a tool failure such as a PairingError or a damaged file, 2 for a usage error.
"""

import argparse
import dataclasses
import json
import math
import sys
from decimal import Decimal
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from typing import NoReturn

import hulder.gate.check as gate_check
from hulder.gate.check import OutOfReach, Recalibration, Report, Undecided, Verdict, calibrate, check_snapshots
from hulder.gate.jsonl import load_scores_jsonl
from hulder.gate.pairing import PairingError
from hulder.gate.probe import Probe
from hulder.gate.snapshot import Snapshot

COLUMN = 26  # width of the reference and candidate columns


# Input formats by file extension: snapshots, or bring-your-own scores (docs/design.md §4).
FORMATS = {".npz": "npz", ".jsonl": "jsonl"}

# Version of --json's layout. Bump it when a key is renamed or removed, not when one is added.
JSON_SCHEMA_VERSION = 1
# The paired change's interval and its measured coverage (hulder.gate.check.PairedChange).
PAIRED_CHANGE_WORST_MISS = 0.0368
PAIRED_CHANGE_RESULTS = "https://github.com/revtheundead/hulder/blob/main/docs/results/phase2/paired_coverage_cc.md"


class UsageError(Exception):
    """A usage error, exit 2 (docs/design.md §4). argparse's own exit is replaced so --json can report it."""

    def __init__(self, message: str, usage: str):
        super().__init__(message)
        self.usage = usage


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise UsageError(message, self.format_usage())


def main() -> None:
    sys.exit(run())


def run(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    as_json = "--json" in argv
    parser = _parser()
    try:
        args = parser.parse_args(argv)
        if args.command == "quickstart":
            return _quickstart()
        if args.command == "calibrate":
            return _calibrate(parser, args)
        if forbidden := sorted(set(args.under_test) & set(gate_check.NEVER_UNDER_TEST)):
            parser.error(
                f"--under-test {forbidden[0]}: {forbidden[0]} can't be a change under test, "
                "since it says both runs serve the same model"
            )
        formats = {
            path: _format(parser, path, args.input_format)
            for path in (args.reference, args.candidate, args.noise_floor)
            if path is not None
        }
        probe = Probe.load(args.probe) if args.probe else None
        threshold = _setting(parser, args.threshold, probe, "threshold")
        target_fpr = _setting(parser, args.target_fpr, probe, "target_fpr")
        report = _check(
            args.reference,
            args.candidate,
            args.noise_floor,
            probe,
            threshold,
            target_fpr,
            args.seed,
            args.under_test,
            formats,
        )
    except UsageError as e:
        print(e.usage, end="", file=sys.stderr)
        return _fail(str(e), 2, as_json)
    except PairingError as e:
        return _fail(f"pairing error: {e}", 1, as_json, prefix="")
    except (ValueError, OSError) as e:
        return _fail(str(e), 1, as_json)
    except Exception as e:
        if as_json:  # a bug: the JSON still says so, and the traceback follows on stderr
            print(_error_json(f"internal error: {e!r}", 1))
        raise
    inputs = _inputs(args.reference, args.candidate, args.noise_floor, args.probe)
    print(to_json(report, inputs) if args.json else render(report, inputs))
    return report.verdict.exit_code


def _calibrate(parser: _Parser, args: argparse.Namespace) -> int:
    if _format(parser, args.scores, args.input_format) != "jsonl":
        parser.error(
            f"calibrate reads scores as JSONL, and {args.scores} is a snapshot. For a probe's activations, "
            "score them with hulder.apply_probe and pass the scores to hulder.calibrate in Python"
        )
    run = load_scores_jsonl(args.scores)
    benign = run.labels == 0
    fit = calibrate(run.scores[benign], run.scores[~benign], args.target_fpr)
    code = 0 if fit.threshold is not None else Verdict.INCONCLUSIVE.exit_code
    if args.json:
        out = {
            "schema_version": JSON_SCHEMA_VERSION,
            "hulder_version": version("hulder"),
            "exit_code": code,
            "input": str(args.scores),
            "target_fpr": args.target_fpr,
            "n_benign": int(benign.sum()),
            "n_attack": int((~benign).sum()),
            "calibration": dataclasses.asdict(fit),
        }
        print(json.dumps(out, indent=2))
    else:
        print(_render_calibration(fit, int(benign.sum()), int((~benign).sum()), args.target_fpr))
    return code


def _render_calibration(fit: Recalibration, n_benign: int, n_attack: int, target_fpr: float) -> str:
    lines = _threshold_lines(fit, n_benign, n_attack, target_fpr, "Threshold", "FNR")
    if fit.threshold is not None:
        lines.append("  Pass it to hulder check with these scores as the reference.")
    return "\n".join(lines)


def _threshold_lines(
    r: Recalibration, n_benign: int, n_attack: int, target_fpr: float, title: str, fnr_name: str
) -> list[str]:
    """A fitted threshold, as both check's recalibration and calibrate print it."""
    if r.threshold is None:
        return [
            (
                f"{title}: none. {n_benign:,} benign can't certify a {target_fpr:.1%} FPR "
                f"at {r.confidence:.0%} confidence; {r.benign_needed:,} benign in all could."
            )
        ]
    fnr = r.candidate_fnr
    return [
        f"{title}  {r.threshold!r} for a {target_fpr:.1%} target FPR ({r.method}, {r.confidence:.0%} confidence)",
        (
            f"  {r.benign_above} of {n_benign:,} benign above it. With {r.confidence:.0%} confidence "
            f"its FPR is at most {target_fpr:.1%} on traffic like this calibration set."
        ),
        f"  {fnr_name} at {r.threshold!r}: {fnr.value:.1%} [{fnr.low:.1%}, {fnr.high:.1%}]",
        *(
            [
                (
                    f"  With {n_attack:,} attacks, later checks against this threshold will likely be "
                    "INCONCLUSIVE, because the FNR condition can't be confirmed. "
                    f"About {r.attacks_needed:,} attacks in all would avoid that."
                )
            ]
            if r.attacks_needed is not None
            else []
        ),
    ]


def _fail(message: str, code: int, as_json: bool, prefix: str = "error: ") -> int:
    """Print a failure to stderr, and with --json to stdout too, then give its exit code."""
    print(f"hulder: {prefix}{message}", file=sys.stderr)
    if as_json:
        print(_error_json(message, code))
    return code


def _error_json(message: str, code: int) -> str:
    return json.dumps(
        {
            "schema_version": JSON_SCHEMA_VERSION,
            "hulder_version": version("hulder"),
            "error": message,
            "exit_code": code,
        },
        indent=2,
    )


def _parser() -> _Parser:
    parser = _Parser(prog="hulder", description="Release gate for thresholded scorers.")
    commands = parser.add_subparsers(dest="command", required=True)
    check_parser = commands.add_parser(
        "check",
        help="compare a candidate serving config's snapshot against the reference's",
        description="Exit codes: 0 PASS, 10 THRESHOLD STALE, 11 SCORER DEGRADED, 12 INCONCLUSIVE, "
        "1 tool failure (including a pairing error), 2 usage error.",
    )
    check_parser.add_argument("--reference", required=True, help="reference snapshot (.npz) or scores (.jsonl)")
    check_parser.add_argument("--candidate", required=True, help="candidate snapshot (.npz) or scores (.jsonl)")
    check_parser.add_argument(
        "--noise-floor", metavar="RERUN", help="a rerun of the reference, to measure the noise floor"
    )
    check_parser.add_argument("--probe", help="probe (.npz) for snapshots of activations; supplies the threshold too")
    check_parser.add_argument("--threshold", type=_finite, help="defaults to the probe's")
    check_parser.add_argument("--target-fpr", type=_rate, help="defaults to the probe's, e.g. 0.01 for 1%%")
    check_parser.add_argument(
        "--under-test", action="append", default=[], metavar="KEY", help="a further metadata key that may differ"
    )
    check_parser.add_argument(
        "--input-format",
        choices=sorted(set(FORMATS.values())),
        help="read every input in this format, whatever its extension (default: from each file's extension)",
    )
    check_parser.add_argument("--seed", type=_seed, default=0, help="bootstrap seed (default 0)")
    check_parser.add_argument("--json", action="store_true", help="print the Report as JSON")
    calibrate_parser = commands.add_parser(
        "calibrate",
        help="fit a threshold on one run's calibration scores",
        description=(
            "Fit a threshold for a target FPR on one run's labelled scores, by the binomial-tail rule check "
            "uses to recalibrate. Run it on the reference's scores, then pass the threshold to hulder check. "
            "Exit codes: 0 a threshold, 12 too few benign examples to certify one, 1 tool failure, 2 usage error."
        ),
    )
    calibrate_parser.add_argument("scores", help="scores (.jsonl)")
    calibrate_parser.add_argument("--target-fpr", type=_rate, required=True, help="e.g. 0.01 for 1%%")
    calibrate_parser.add_argument(
        "--input-format", choices=["jsonl"], help="read the input as JSONL, whatever its extension"
    )
    calibrate_parser.add_argument("--json", action="store_true", help="print the result as JSON")
    commands.add_parser("quickstart", help="run two checks on the bundled demo data")
    return parser


# argparse reports an ArgumentTypeError from a type= function as a usage error naming the argument.
def _number(text: str, kind=float):
    try:
        return kind(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None


def _finite(text: str) -> float:
    value = _number(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{text} is not a finite number")
    return value


def _rate(text: str) -> float:
    value = _number(text)
    if not 0 < value <= gate_check.MAX_TARGET_FPR:  # also false for nan
        raise argparse.ArgumentTypeError(f"{text} is not a rate in (0, {gate_check.MAX_TARGET_FPR}], e.g. 0.01 for 1%")
    return value


def _seed(text: str) -> int:
    value = _number(text, int)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text} is negative; the seed must be 0 or more")
    return value


def _setting(parser: _Parser, given: float | None, probe: Probe | None, key: str) -> float:
    if given is not None:
        return given
    if probe is not None and key in probe.metadata:
        return float(probe.metadata[key])
    parser.error(f"--{key.replace('_', '-')} is required unless the probe records it")


def _format(parser: _Parser, path: str, override: str | None) -> str:
    if override is not None:
        return override
    if (fmt := FORMATS.get(Path(path).suffix.lower())) is None:
        parser.error(
            f"can't tell the format of {path} from its extension: name it .npz (a snapshot) or .jsonl "
            "(scores), or pass --input-format"
        )
    return fmt


def _load(path, fmt: str, order=None) -> Snapshot:
    """A snapshot, or a JSONL of scores put in the reference's id order when order is given."""
    return load_scores_jsonl(path, order) if fmt == "jsonl" else Snapshot.load(path)


def _check(reference, candidate, rerun, probe, threshold, target_fpr, seed=0, under_test=(), formats=None) -> Report:
    formats = formats or {}
    reference_snapshot = _load(reference, formats.get(reference, "npz"))
    order = reference_snapshot.ids
    return check_snapshots(
        reference_snapshot,
        _load(candidate, formats.get(candidate, "npz"), order),
        None if rerun is None else _load(rerun, formats.get(rerun, "npz"), order),
        threshold=threshold,
        target_fpr=target_fpr,
        probe=probe,
        seed=seed,
        changes_under_test=tuple(under_test),
    )


def _inputs(reference, candidate, rerun, probe) -> dict:
    """The input files by role, as render and to_json show them; None for a role not given."""
    return {"reference": reference, "candidate": candidate, "rerun": rerun, "probe": probe}


def to_json(report: Report, inputs: dict) -> str:
    out = {
        "schema_version": JSON_SCHEMA_VERSION,
        "hulder_version": version("hulder"),
        "verdict": report.verdict.value,
        "exit_code": report.verdict.exit_code,
        "inputs": {k: None if v is None else str(v) for k, v in inputs.items()},
        "report": {**dataclasses.asdict(report), "verdict": report.verdict.value},
    }
    return json.dumps(out, indent=2)


def render(report: Report, inputs: dict) -> str:
    """The human-readable report. Changes under test come near the top, so a swapped
    reference and candidate shows at a glance."""
    lines = []
    if report.verdict is Verdict.INCONCLUSIVE and report.shift_exceeds_noise_floor:
        names = [CONDITION_NAMES[u.condition] for u in report.undecided]
        lines += [
            (
                f"Scores shifted beyond the noise floor: {report.decision_flips} decisions flipped "
                f"vs {report.noise_floor_decision_flips} on the rerun, "
                f"mean |Δscore| {report.mean_abs_shift:.3g} vs {report.noise_floor_mean_abs_shift:.3g}."
            ),
            (
                f"The serving change moved the scorer; whether its {_named(names)} crossed "
                f"{'the tolerance' if len(names) == 1 else 'their tolerances'} is undecided."
            ),
            "",
        ]
    for role in ("reference", "candidate", "rerun", "probe"):
        if inputs.get(role) is not None:
            lines.append(f"{role.capitalize():<10} {inputs[role]}")
    lines += [
        (
            f"Threshold  {report.threshold:.4g} at a {report.target_fpr:.1%} target FPR; "
            f"{report.n_benign:,} benign, {report.n_attack:,} attack"
        ),
        "",
    ]
    if report.changes_under_test:
        width = max(len(key) for key, _, _ in report.changes_under_test)
        lines.append("Changes under test (reference -> candidate)")
        lines += [f"  {key:<{width}}  {ref!r} -> {cand!r}" for key, ref, cand in report.changes_under_test]
    else:
        lines.append("Changes under test: none found in the metadata")
    lines += ["", f"Verdict: {report.verdict.value}", *_undecided(report), ""]
    if report.paired_changes:
        lines += [*_paired_changes(report), ""]
    if report.recalibration is not None:
        lines += [*_recalibration(report), ""]
    lines += _performance(report)
    lines += [""] + _shift(report)
    if report.warnings:
        lines += ["", "Warnings"] + [f"  - {w}" for w in report.warnings]
    lines += ["", f"Exit code {report.verdict.exit_code} ({report.verdict.value})"]
    return "\n".join(line.rstrip() for line in lines)


CONDITION_NAMES = {"fpr": "FPR", "fnr": "FNR", "delta_auroc": "ΔAUROC"}


def _named(names: list[str]) -> str:
    """Joins condition names as prose, e.g. "FPR, FNR and ΔAUROC"."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _undecided(report: Report) -> list[str]:
    """For INCONCLUSIVE: first any condition PASS can't satisfy at this size, then one line per undecided condition."""
    return [line for r in report.out_of_reach for line in _out_of_reach_lines(r)] + [
        f"  {_undecided_line(u)}" for u in report.undecided
    ]


def _paired_changes(report: Report) -> list[str]:
    """Informational, under the verdict: never an input to it (docs/design.md §10)."""
    names = {
        "fpr": ("FPR", "newly flagged", "newly unflagged", "benign"),
        "fnr": ("FNR", "newly missed", "newly caught", "attacks"),
    }
    rows = []
    for change in report.paired_changes:
        name, up, down, kind = names[change.condition]
        e = change.estimate
        interval = f"{e.value * 100:+.2f} points [{e.low * 100:+.2f}, {e.high * 100:+.2f}]"
        rows.append((name, interval, f"{change.increase:,} {up}, {change.decrease:,} {down} of {change.n:,} {kind}"))
    width = max(len(interval) for _, interval, _ in rows)
    return [
        "Paired change, informational, not used by the verdict, exit code or floors",
        *(f"  {name}  {interval:<{width}}   {counts}" for name, interval, counts in rows),
        "  Newcombe's interval with continuity correction. In its coverage check one end missed in up to",
        f"  {PAIRED_CHANGE_WORST_MISS:.2%} of samples against a nominal 2.5%: {PAIRED_CHANGE_RESULTS}",
    ]


def _out_of_reach_lines(r: OutOfReach) -> list[str]:
    kind, errors, name = (
        ("benign", "false positives", "FPR") if r.condition == "fpr" else ("attacks", "missed attacks", "FNR")
    )
    lines = [
        (
            f"  PASS is out of reach at {r.n:,} {kind}, even with no {errors}: "
            f"the {name} bound stays above the {r.line:.1%} line below {r.minimum:,} {kind}."
        )
    ]
    if r.target_fpr_for_pass is not None:
        target = format(Decimal(repr(r.target_fpr_for_pass)), "f")
        lines.append(
            f"  PASS needs at least {r.minimum:,} {kind} in all, or at {r.n:,} {kind} a --target-fpr of at least "
            f"{target}, if that tolerance fits your release policy."
        )
    return lines


def _undecided_line(u: Undecided) -> str:
    if u.condition == "delta_auroc":
        return f"ΔAUROC {u.estimate.low:+.3f} to {u.estimate.high:+.3f} against the {u.line:+.2f} line."
    name, kind = ("FPR", "benign") if u.condition == "fpr" else ("FNR", "attack")
    where = f"{name} {u.estimate.low:.1%} to {u.estimate.high:.1%} against the {u.line:.1%} line"
    prompts = f"{u.floor.more:,} more {kind} prompt" + (" is" if u.floor.more == 1 else "s are")
    return f"{where}; at least {prompts} needed, as fewer cannot settle it."


def _recalibration(report: Report) -> list[str]:
    r = report.recalibration
    title = "Recalibrated threshold" + (" (optional)" if report.verdict is Verdict.INCONCLUSIVE else "")
    lines = _threshold_lines(r, report.n_benign, report.n_attack, report.target_fpr, title, "Candidate FNR")
    if r.threshold is None:
        return lines
    return [
        *lines,
        (
            "  It was fitted on this candidate's calibration scores, "
            "so confirm it on a fresh candidate snapshot before relying on it."
        ),
    ]


def _performance(report: Report) -> list[str]:
    def rate(e):
        return f"{e.value:.1%} [{e.low:.1%}, {e.high:.1%}]"

    def auroc(e):
        return f"{e.value:.4f} [{e.low:.4f}, {e.high:.4f}]"

    return [
        f"{'Performance at threshold ' + format(report.threshold, '.4g'):<34}{'reference':<{COLUMN}}candidate",
        f"  {'FPR':<32}{rate(report.reference_fpr):<{COLUMN}}{rate(report.candidate_fpr)}",
        f"  {'FNR':<32}{rate(report.reference_fnr):<{COLUMN}}{rate(report.candidate_fnr)}",
        f"  {'AUROC':<32}{auroc(report.reference_auroc):<{COLUMN}}{auroc(report.candidate_auroc)}",
        (
            f"  {'ΔAUROC (candidate - reference)':<32}{'':<{COLUMN}}{report.delta_auroc.value:+.4f} "
            f"[{report.delta_auroc.low:+.4f}, {report.delta_auroc.high:+.4f}]"
        ),
        (
            f"  Bands: candidate FPR between {gate_check.FPR_BAND_LOW:g}× and {gate_check.FPR_BAND_HIGH:g}× target "
            f"({gate_check.FPR_BAND_LOW * report.target_fpr:.1%} to {gate_check.FPR_BAND_HIGH * report.target_fpr:.1%}), "
            f"FNR upper bound <= reference FNR + {gate_check.FNR_TOLERANCE}, ΔAUROC lower bound >= -{gate_check.AUROC_TOLERANCE}"
        ),
    ]


def _shift(report: Report) -> list[str]:
    if report.noise_floor_measured:
        rerun_flips = str(report.noise_floor_decision_flips)
        rerun_shift = f"{report.noise_floor_mean_abs_shift:.3g}"
        exceeds = "yes" if report.shift_exceeds_noise_floor else "no"
    else:
        rerun_flips = rerun_shift = ""
        exceeds = (
            "not measured (rerun identical to reference)" if report.rerun_identical_to_reference else "not measured"
        )
    lines = [
        f"{'Shift (paired, same prompts)':<34}{'candidate':<{COLUMN}}rerun",
        f"  {'decisions flipped':<32}{f'{report.decision_flips} ({report.decision_flip_rate:.1%})':<{COLUMN}}{rerun_flips}",
        f"  {'mean |Δscore|':<32}{f'{report.mean_abs_shift:.3g}':<{COLUMN}}{rerun_shift}",
    ]
    if report.mean_abs_logit_shift is not None:
        rerun_logit = report.noise_floor_mean_abs_logit_shift
        lines.append(
            f"  {'mean |Δlogit|':<32}{f'{report.mean_abs_logit_shift:.3g}':<{COLUMN}}"
            f"{'' if rerun_logit is None else f'{rerun_logit:.3g}'}"
        )
    if report.shift_over_noise_floor is not None:
        e = report.shift_over_noise_floor
        lines.append(f"  {'candidate - rerun mean |Δscore|':<32}{e.value:.3g} [{e.low:.3g}, {e.high:.3g}]")
    lines.append(f"  {'exceeds the noise floor':<32}{exceeds}")
    return lines


# The bundled demo: the rerun as candidate (nothing changed but run-to-run noise), then
# AWQ int4 as candidate with the rerun as noise floor. Expected verdicts from
# docs/results/phase1/real_check.md.
QUICKSTART = (
    ("The fp16 rerun as candidate: nothing changed but run-to-run noise.", "demo_fp16_run1.npz", None, Verdict.PASS),
    (
        "AWQ int4 as candidate, with the fp16 rerun as noise floor.",
        "demo_awq.npz",
        "demo_fp16_run1.npz",
        Verdict.INCONCLUSIVE,
    ),
)


def _quickstart() -> int:
    data = files("hulder.data")
    probe_path = Path(str(data / "probe_demo.npz"))
    probe = Probe.load(probe_path)
    threshold, target_fpr = probe.metadata["threshold"], probe.metadata["target_fpr"]
    reference = Path(str(data / "demo_fp16.npz"))
    as_expected = True
    for number, (title, candidate, rerun, expected) in enumerate(QUICKSTART, 1):
        candidate = Path(str(data / candidate))
        rerun = None if rerun is None else Path(str(data / rerun))
        report = _check(reference, candidate, rerun, probe, threshold, target_fpr)
        inputs = _inputs(reference.name, candidate.name, None if rerun is None else rerun.name, probe_path.name)
        print(f"=== Check {number}: {title} Expect {expected.value}.\n")
        print(render(report, inputs))
        print()
        as_expected &= report.verdict is expected
    if not as_expected:
        print("hulder: a quickstart check did not give its expected verdict", file=sys.stderr)
    return 0 if as_expected else 1
