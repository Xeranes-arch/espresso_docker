# Cues up multiple parameter combination making a plot of each.
# With waaaay too much blatant AI code for neat output rendering.

# region: functions and such
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import math

_report_height = 0


def progress_bar(current, total, width=20):
    filled = int(width * current / total)
    return f"[{'#' * filled}{'-' * (width - filled)}] {current}/{total}"


def format_duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


def render_progress(
    timestep_index, ratio_index, lambda_index, kv_index,
    timestep, ratio, lam, KV, started_at, completed_sweeps, total_sweeps,
):
    elapsed = time.monotonic() - started_at
    if completed_sweeps:
        remaining = elapsed / completed_sweeps * (
            total_sweeps - completed_sweeps
        )
        eta = format_duration(max(0, remaining))
    else:
        eta = "--:--"

    rows = [
        f"Timestep {progress_bar(timestep_index, len(ts))} ({timestep:g})",
        f"Ratio    {progress_bar(ratio_index, len(ratios))} ({ratio})",
        f"Lambda   {progress_bar(lambda_index, len(lams))} ({lam:g})",
        f"KV       {progress_bar(kv_index, len(KVs))} ({KV:g})",
        f"Elapsed  {format_duration(elapsed)}",
        f"ETA      {eta}",
    ]
    content_width = max(map(len, rows))
    border = f"+{'-' * (content_width + 2)}+"
    report = [
        border,
        f"| {'Parameter sweep':<{content_width}} |",
        border,
        *(f"| {row:<{content_width}} |" for row in rows),
        border,
    ]
    global _report_height
    if _report_height:
        sys.stdout.write(f"\033[{_report_height}A\r")
    for line in report:
        sys.stdout.write(f"\033[2K{line}\n")
    sys.stdout.flush()
    _report_height = len(report)


def run_with_progress(command, progress_args):
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        while True:
            try:
                stdout, stderr = process.communicate(timeout=1)
                break
            except subprocess.TimeoutExpired:
                render_progress(*progress_args)

    if process.returncode:
        if stderr:
            sys.stderr.write(stderr)
        raise subprocess.CalledProcessError(
            process.returncode, command, output=stdout, stderr=stderr
        )
    return stdout


def append_zero_scores(json_path, lambda_value, kv_values):
    with json_path.open(encoding="utf-8") as json_file:
        records = json.load(json_file)

    entry_index = 1
    for kv_value in kv_values:
        while f"entry_{entry_index:03d}" in records:
            entry_index += 1
        records[f"entry_{entry_index:03d}"] = {
            "Lambda": float(lambda_value),
            "KV": float(kv_value),
            "score": 0.0,
        }
        entry_index += 1

    with json_path.open("w", encoding="utf-8") as json_file:
        json.dump(records, json_file, indent=4)


# endregion

########################## Params ##########################


lams = np.linspace(1, 5, 50, dtype=float)
KVs = np.linspace(3, 13, 50, dtype=float)

ratios = [6, 2]
ts = [1, 1e-3, 1e-6, 1e-9]

############################################################
# Folder path
osz_dir = Path(__file__).resolve().parent.parent / "_data" / "osz_with_xi5"
osz_dir.mkdir(parents=True, exist_ok=True)

total_sweeps = len(ts) * len(ratios) * len(lams)
completed_sweeps = 0
started_at = time.monotonic()
timestep_index = 0
for timestep in ts:
    ratio_index = 0
    for ratio in ratios:

        jsonname = f"t_{timestep}_r_{ratio}"
        json_path = osz_dir / f"{jsonname}.json"
        with json_path.open("w", encoding="utf-8") as json_file:
            json.dump({}, json_file, indent=4)

        lambda_index = 0
        for lam in lams:
            kv_index = 0
            for KV in KVs:

                progress_args = (
                    timestep_index, ratio_index, lambda_index, kv_index,
                    timestep, ratio, lam, KV, started_at,
                    completed_sweeps, total_sweeps,
                )
                render_progress(*progress_args)
                stdout = run_with_progress(
                    [
                        "/home/xeranes/espresso/build/pypresso",
                        "/workspace/_scripts/OSZ_detection_field5_working_copy.py",
                        str(ratio), str(lam), str(KV), str(timestep),
                        json_path,
                    ],
                    progress_args,
                )
                output = float(stdout)
                kv_index += 1
                render_progress(
                    timestep_index, ratio_index, lambda_index, kv_index,
                    timestep, ratio, lam, KV, started_at,
                    completed_sweeps, total_sweeps,
                )
                if output <= 0.01:
                    append_zero_scores(json_path, lam, KVs[kv_index:])
                    kv_index = len(KVs)
                    break
            lambda_index += 1
            completed_sweeps += 1
            render_progress(
                timestep_index, ratio_index, lambda_index, kv_index,
                timestep, ratio, lam, KV, started_at,
                completed_sweeps, total_sweeps,
            )

        subprocess.run(
            [
                "/home/xeranes/espresso/build/pypresso",
                "/workspace/_scripts/OSZ_plot_working_copy.py",
                str(json_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        ratio_index += 1
        render_progress(
            timestep_index, ratio_index, lambda_index, kv_index,
            timestep, ratio, lam, KV, started_at,
            completed_sweeps, total_sweeps,
        )
    timestep_index += 1
    render_progress(
        timestep_index, ratio_index, lambda_index, kv_index,
        timestep, ratio, lam, KV, started_at,
        completed_sweeps, total_sweeps,
    )
