# Copyright 2026 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Runs repeated Dune benchmark/self-play commands and records perf medians."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

from absl import app
from absl import flags


FLAGS = flags.FLAGS

flags.DEFINE_enum(
    "mode",
    "benchmark",
    ["benchmark", "selfplay"],
    "Target entrypoint to execute repeatedly.",
)
flags.DEFINE_integer("repeat", 3, "Number of measured runs to execute.")
flags.DEFINE_integer(
    "warmup_runs",
    0,
    "Warm-up runs executed before the measured repetitions.",
)
flags.DEFINE_string(
    "output_json",
    "",
    "Optional JSON report path written after the repeated runs finish.",
)
flags.DEFINE_string(
    "output_markdown",
    "",
    "Optional Markdown report path written after the repeated runs finish.",
)
flags.DEFINE_string(
    "history_jsonl",
    "",
    "Optional JSONL file appended with the aggregate report for each invocation.",
)
flags.DEFINE_string(
    "python_executable",
    sys.executable,
    "Python executable used to launch the benchmark subprocesses.",
)
flags.DEFINE_string(
    "pythonpath",
    "",
    "Optional PYTHONPATH override for spawned subprocesses.",
)

_TARGET_SCRIPTS = {
    "benchmark": "dune_imperium_benchmark.py",
    "selfplay": "dune_imperium_ismcts_selfplay.py",
}


def _pop_flag(argv: list[str], flag_name: str) -> tuple[str | None, list[str]]:
  consumed = False
  value = None
  result = []
  index = 0
  flag_prefix = f"--{flag_name}="
  while index < len(argv):
    arg = argv[index]
    if arg.startswith(flag_prefix):
      value = arg[len(flag_prefix):]
      consumed = True
      index += 1
      continue
    if arg == f"--{flag_name}":
      if index + 1 >= len(argv):
        raise ValueError(f"Expected a value after --{flag_name}.")
      value = argv[index + 1]
      consumed = True
      index += 2
      continue
    result.append(arg)
    index += 1
  if not consumed:
    return None, argv
  return value, result


def _median(values: list[float]) -> float:
  return float(statistics.median(values)) if values else 0.0


def _aggregate_dune_perf(run_summaries: list[dict[str, object]]) -> dict[str, object]:
  perf_runs = [
      summary.get("dune_perf_stats", {})
      for summary in run_summaries
      if summary.get("dune_perf_stats")
  ]
  if not perf_runs:
    return {}

  metric_names = list(perf_runs[0].get("metrics", {}).keys())
  metrics = {}
  hotspots = []
  for metric_name in metric_names:
    metric_samples = [
        perf_run.get("metrics", {}).get(metric_name, {}) for perf_run in perf_runs
    ]
    aggregated = {
        "calls_median": _median(
            [float(sample.get("calls", 0.0)) for sample in metric_samples]
        ),
        "total_seconds_median": _median(
            [float(sample.get("total_seconds", 0.0)) for sample in metric_samples]
        ),
        "average_microseconds_median": _median(
            [
                float(sample.get("average_microseconds", 0.0))
                for sample in metric_samples
            ]
        ),
    }
    wall_fraction_samples = [
        float(sample.get("wall_fraction", 0.0))
        for sample in metric_samples
        if "wall_fraction" in sample
    ]
    if wall_fraction_samples:
      aggregated["wall_fraction_median"] = _median(wall_fraction_samples)
    metrics[metric_name] = aggregated
    hotspots.append({"name": metric_name, **aggregated})

  hotspots.sort(key=lambda item: item["total_seconds_median"], reverse=True)
  result = {
      "metrics": metrics,
      "hotspots": hotspots,
      "total_accounted_seconds_median": _median(
          [
              float(perf_run.get("total_accounted_seconds", 0.0))
              for perf_run in perf_runs
          ]
      ),
  }
  accounted_samples = [
      float(perf_run.get("accounted_wall_fraction", 0.0))
      for perf_run in perf_runs
      if "accounted_wall_fraction" in perf_run
  ]
  if accounted_samples:
    result["accounted_wall_fraction_median"] = _median(accounted_samples)
  return result


def _render_markdown(report: dict[str, object]) -> str:
  lines = [
      "# Dune Imperium Perf Report",
      "",
      f"- Generated at: {report['generated_at_unix']:.3f}",
      f"- Mode: {report['mode']}",
      f"- Repeat: {report['repeat']}",
      f"- Warm-up runs: {report['warmup_runs']}",
      f"- Target script: `{report['target_script']}`",
      f"- Forwarded args: `{shlex.join(report['forwarded_args'])}`",
      "",
      "## Throughput",
      "",
      "| Metric | Median |",
      "| --- | ---: |",
      f"| Games/s | {report['games_per_second_median']:.3f} |",
      f"| Decisions/s | {report['decisions_per_second_median']:.3f} |",
      f"| Simulations/s | {report['simulations_per_second_median']:.3f} |",
      f"| Wall time (s) | {report['wall_time_seconds_median']:.3f} |",
  ]
  dune_perf = report.get("dune_perf_stats", {})
  hotspots = dune_perf.get("hotspots", [])
  if hotspots:
    lines.extend(
        [
            "",
            "## Dune Hotspots",
            "",
            "| Metric | Median total s | Median us/call | Median wall % | Median calls |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for hotspot in hotspots:
      lines.append(
          "| {name} | {total:.6f} | {avg:.3f} | {wall:.3%} | {calls:.1f} |".format(
              name=hotspot["name"],
              total=float(hotspot["total_seconds_median"]),
              avg=float(hotspot["average_microseconds_median"]),
              wall=float(hotspot.get("wall_fraction_median", 0.0)),
              calls=float(hotspot["calls_median"]),
          )
      )
  return "\n".join(lines) + "\n"


def _write_text(path: str, content: str) -> None:
  if not path:
    return
  output_path = Path(path)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_text(content, encoding="utf-8")


def _write_json(path: str, payload: dict[str, object]) -> None:
  if not path:
    return
  output_path = Path(path)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_text(
      json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
  )


def _append_jsonl(path: str, payload: dict[str, object]) -> None:
  if not path:
    return
  output_path = Path(path)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  with output_path.open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(payload, sort_keys=True) + "\n")


def _prepare_target_args(
    forwarded_args: list[str], mode: str, run_root: Path, run_index: int
) -> list[str]:
  profile_arg, forwarded_args = _pop_flag(forwarded_args, "profile_dune")
  prepared_args = list(forwarded_args)
  prepared_args.append(f"--profile_dune={profile_arg or 'true'}")
  if mode != "selfplay":
    return prepared_args

  output_dir_arg, stripped_args = _pop_flag(prepared_args, "output_dir")
  base_output_dir = (
      Path(output_dir_arg) if output_dir_arg is not None else run_root / "selfplay"
  )
  run_output_dir = base_output_dir / f"run_{run_index:02d}"
  run_output_dir.mkdir(parents=True, exist_ok=True)
  return [*stripped_args, f"--output_dir={run_output_dir}"]


def _run_once(
    *,
    target_script: Path,
    mode: str,
    forwarded_args: list[str],
    run_root: Path,
    run_index: int,
) -> dict[str, object]:
  command = [
      FLAGS.python_executable,
      str(target_script),
      *_prepare_target_args(forwarded_args, mode, run_root, run_index),
  ]
  env = dict(os.environ)
  if FLAGS.pythonpath:
    env["PYTHONPATH"] = FLAGS.pythonpath
  completed = subprocess.run(
      command,
      check=True,
      capture_output=True,
      text=True,
      env=env,
  )
  try:
    return json.loads(completed.stdout)
  except json.JSONDecodeError as exc:
    raise ValueError(
        "Target script did not emit JSON. Stdout was:\n"
        f"{completed.stdout}\nStderr was:\n{completed.stderr}"
    ) from exc


def main(argv: list[str]) -> None:
  forwarded_args = list(argv[1:])
  target_script = Path(__file__).with_name(_TARGET_SCRIPTS[FLAGS.mode])
  if FLAGS.repeat <= 0:
    raise ValueError("--repeat must be positive.")
  if FLAGS.warmup_runs < 0:
    raise ValueError("--warmup_runs must be non-negative.")

  with tempfile.TemporaryDirectory(prefix="dune_perf_report_") as tmp:
    run_root = Path(tmp)
    for warmup_index in range(FLAGS.warmup_runs):
      _run_once(
          target_script=target_script,
          mode=FLAGS.mode,
          forwarded_args=forwarded_args,
          run_root=run_root / "warmup",
          run_index=warmup_index,
      )

    run_summaries = []
    for run_index in range(FLAGS.repeat):
      run_summaries.append(
          _run_once(
              target_script=target_script,
              mode=FLAGS.mode,
              forwarded_args=forwarded_args,
              run_root=run_root / "runs",
              run_index=run_index,
          )
      )

  report = {
      "generated_at_unix": time.time(),
      "mode": FLAGS.mode,
      "repeat": FLAGS.repeat,
      "warmup_runs": FLAGS.warmup_runs,
      "target_script": str(target_script),
      "forwarded_args": forwarded_args,
      "wall_time_seconds_median": _median(
          [float(summary["wall_time_seconds"]) for summary in run_summaries]
      ),
      "games_per_second_median": _median(
          [float(summary["games_per_second"]) for summary in run_summaries]
      ),
      "decisions_per_second_median": _median(
          [float(summary["decisions_per_second"]) for summary in run_summaries]
      ),
      "simulations_per_second_median": _median(
          [float(summary["simulations_per_second"]) for summary in run_summaries]
      ),
      "dune_perf_stats": _aggregate_dune_perf(run_summaries),
      "runs": run_summaries,
  }
  _write_json(FLAGS.output_json, report)
  _write_text(FLAGS.output_markdown, _render_markdown(report))
  _append_jsonl(FLAGS.history_jsonl, report)
  print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
  app.run(main)
