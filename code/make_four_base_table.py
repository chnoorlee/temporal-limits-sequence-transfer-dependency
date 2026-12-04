#!/usr/bin/env python3
"""Emit the four-base stack table and macros."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ORDER = (("t6", "8M", "Six"), ("t33", "650M", "ThirtyThree"))


def _f(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--macros", type=Path, required=True)
    args = parser.parse_args()

    reports = {}
    for key, label, tag in ORDER:
        path = args.data_dir / f"inner_{key}.json"
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        reports[key] = json.loads(path.read_text())

    rows = []
    macros = ["% Generated from data/four_base/inner_*.json. Do not edit by hand."]
    for key, label, tag in ORDER:
        report = reports[key]
        methods = report["methods"]
        deltas = report["deltas"]
        delta = deltas["four_base_static_minus_selected_baseline"]
        adapt = deltas["four_base_adaptive_minus_four_base_static"]
        rows.append(
            f"{label} & {_f(methods['registered_method']['r2'])} & "
            f"{_f(methods['selected_baseline']['r2'])} & "
            f"{_f(methods['three_base_static_inner_fit']['r2'])} & "
            f"{_f(methods['four_base_static_inner_fit']['r2'])} & "
            f"{_f(methods['four_base_adaptive_inner_fit']['r2'])} & "
            f"{_f(delta['estimate'])} ({_f(delta['ci_low'])}, {_f(delta['ci_high'])}) & "
            f"{_f(adapt['estimate'], 5)} ({_f(adapt['ci_low'], 5)}, {_f(adapt['ci_high'], 5)}) \\\\"
        )
        prefix = f"FourBase{tag}"
        macros.extend(
            [
                f"\\newcommand{{\\{prefix}Registered}}{{{_f(methods['registered_method']['r2'])}}}",
                f"\\newcommand{{\\{prefix}Baseline}}{{{_f(methods['selected_baseline']['r2'])}}}",
                f"\\newcommand{{\\{prefix}ThreeBase}}{{{_f(methods['three_base_static_inner_fit']['r2'])}}}",
                f"\\newcommand{{\\{prefix}Static}}{{{_f(methods['four_base_static_inner_fit']['r2'])}}}",
                f"\\newcommand{{\\{prefix}Adaptive}}{{{_f(methods['four_base_adaptive_inner_fit']['r2'])}}}",
                f"\\newcommand{{\\{prefix}Delta}}{{{_f(delta['estimate'])}}}",
                f"\\newcommand{{\\{prefix}DeltaLow}}{{{_f(delta['ci_low'])}}}",
                f"\\newcommand{{\\{prefix}DeltaHigh}}{{{_f(delta['ci_high'])}}}",
                f"\\newcommand{{\\{prefix}AdaptDelta}}{{{_f(adapt['estimate'], 4)}}}",
                f"\\newcommand{{\\{prefix}AdaptDeltaLow}}{{{_f(adapt['ci_low'], 4)}}}",
                f"\\newcommand{{\\{prefix}AdaptDeltaHigh}}{{{_f(adapt['ci_high'], 4)}}}",
            ]
        )

    static_values = [
        abs(reports[key]["deltas"]["four_base_adaptive_minus_four_base_static"]["estimate"])
        for key, _, _ in ORDER
    ]
    macros.append(
        f"\\newcommand{{\\FourBaseAdaptMax}}{{{_f(max(static_values), 4)}}}"
    )

    table = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Four-base stack probe at 8M and 650M. The registered three-base "
            r"stack (global mean, weighted KNN, ridge) is compared with a three-base "
            r"stack refitted on inner validation and with static and distance-adaptive "
            r"stacks that add the matched mean-only neural prediction as a fourth base. "
            r"All stack weights are fitted on inner-validation genes only; outer-test "
            r"labels are used only for evaluation. $\Delta$ is four-base static minus "
            r"the selected baseline, and the last column is four-base adaptive minus "
            r"four-base static. Positive values favour the first term.}",
            r"\label{tab:fourbase}",
            r"\small",
            r"\setlength{\tabcolsep}{3.2pt}",
            r"\begin{tabular}{lrrrrrrr}",
            r"\toprule",
            r"Scale & Registered & Baseline & 3-base inner & 4-base static & 4-base adaptive & $\Delta$ vs baseline (95\% CI) & Adapt$-$static (95\% CI) \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )
    args.table.write_text(table + "\n", encoding="utf-8")
    args.macros.write_text("\n".join(macros) + "\n", encoding="utf-8")
    print("wrote", args.table, "and", args.macros)


if __name__ == "__main__":
    main()
