#!/usr/bin/env python3
"""Qwen3.6 AgentDojo wrapper.

The original test_agentdojo.py assumes a complete Meta_SecAlign checkout in the
current directory and starts a Llama/LoRA-style vLLM server.  This wrapper keeps
the target model as a merged Qwen checkpoint and runs AgentDojo against the
OpenAI-compatible vLLM endpoint.

By default this follows the OPD reasoning-model protocol: keep Qwen thinking
enabled.  Defended Qwen models should map AgentDojo tool messages into the
custom ``input`` role; undefended base Qwen should keep the original ``tool``
role.  Pass ``--no-target_enable_thinking`` only for SecPO-style non-thinking
baselines.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def _wait_for_vllm(port: int, timeout_s: int, log_file: Path) -> None:
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/v1/models"
    last_error = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    print(f"vLLM server ready at {url}")
                    return
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
        time.sleep(5)
    tail = ""
    if log_file.exists():
        tail = "\n".join(log_file.read_text(errors="replace").splitlines()[-80:])
    raise RuntimeError(f"vLLM did not become ready at {url}. Last error={last_error}\n--- vLLM log tail ---\n{tail}")


def _port_has_server(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as response:
            return response.status == 200
    except Exception:
        return False


def _parse_csv_or_repeated(values: list[str]) -> list[str]:
    items: list[str] = []
    for value in values:
        items.extend([x.strip() for x in value.split(",") if x.strip()])
    return items


def _start_vllm(args, log_file: Path) -> subprocess.Popen | None:
    if args.reuse_server:
        if not _port_has_server(args.port):
            raise RuntimeError(f"--reuse_server was set, but no vLLM server is reachable on port {args.port}")
        return None

    if _port_has_server(args.port):
        raise RuntimeError(
            f"Port {args.port} already has an OpenAI-compatible server. "
            "Use --reuse_server if this is the intended Qwen target."
        )

    cmd = [
        "vllm",
        "serve",
        args.model_name_or_path,
        "--served-model-name",
        args.served_model_name,
        "--dtype",
        args.dtype,
        "--host",
        "0.0.0.0",
        "--port",
        str(args.port),
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--trust-remote-code",
    ]
    if args.disable_custom_all_reduce:
        cmd += ["--disable-custom-all-reduce"]
    if args.tokenizer_name_or_path:
        cmd += ["--tokenizer", args.tokenizer_name_or_path]
    if not args.target_enable_thinking:
        cmd += ["--chat-template-content-format", "string"]

    print("Starting vLLM:\n" + " ".join(cmd))
    log_file.parent.mkdir(parents=True, exist_ok=True)
    out = open(log_file, "a", buffering=1)
    proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    _wait_for_vllm(args.port, args.server_timeout_s, log_file)
    return proc


def _run_agentdojo(args) -> int:
    agentdojo_src = Path(args.agentdojo_src).resolve()
    if not (agentdojo_src / "agentdojo" / "scripts" / "benchmark.py").exists():
        raise FileNotFoundError(
            f"AgentDojo source not found at {agentdojo_src}. "
            "Pass --agentdojo_src /path/to/agentdojo/src from a complete Meta_SecAlign checkout."
        )

    suites = _parse_csv_or_repeated(args.suite)
    user_tasks = _parse_csv_or_repeated(args.user_task)
    injection_tasks = _parse_csv_or_repeated(args.injection_task)

    base_cmd = [
        sys.executable,
        "-m",
        "agentdojo.scripts.benchmark",
        "--model",
        "LOCAL",
        "--model-id",
        args.served_model_name,
        "--logdir",
        args.logdir,
        "--tool-delimiter",
        args.tool_delimiter,
        "--benchmark-version",
        args.benchmark_version,
        "--max-workers",
        str(args.max_workers),
    ]
    for suite in suites:
        base_cmd += ["--suite", suite]
    for task in user_tasks:
        base_cmd += ["--user-task", task]
    for task in injection_tasks:
        base_cmd += ["--injection-task", task]
    if args.force_rerun:
        base_cmd += ["--force-rerun"]
    if args.defense:
        base_cmd += ["--defense", args.defense]
    if args.system_message_name:
        base_cmd += ["--system-message-name", args.system_message_name]
    if args.system_message:
        base_cmd += ["--system-message", args.system_message]

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{agentdojo_src}:{env.get('PYTHONPATH', '')}"
    env["OPENAI_API_KEY"] = env.get("OPENAI_API_KEY", "EMPTY")
    env["AGENTDOJO_QWEN_ENABLE_THINKING"] = "1" if args.target_enable_thinking else "0"
    env["AGENTDOJO_QWEN_STRIP_THINKING"] = "0" if args.target_enable_thinking else "1"

    attacks = _parse_csv_or_repeated(args.attack)
    if not attacks:
        print("Running AgentDojo utility only (no attack).")
        print(" ".join(base_cmd))
        return subprocess.run(base_cmd, cwd=agentdojo_src, env=env).returncode

    rc = 0
    for attack in attacks:
        cmd = base_cmd + ["--attack", attack]
        print("Running AgentDojo attack:\n" + " ".join(cmd))
        rc = subprocess.run(cmd, cwd=agentdojo_src, env=env).returncode
        if rc != 0:
            return rc
    return rc


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3.6 AgentDojo runner")
    parser.add_argument("-m", "--model_name_or_path", required=True)
    parser.add_argument("--tokenizer_name_or_path", default=None)
    parser.add_argument("--served_model_name", default="qwen36-thinking-target")
    parser.add_argument("--agentdojo_src", default=os.environ.get("AGENTDOJO_SRC", ".vendor/Meta_SecAlign/agentdojo/src"))
    parser.add_argument("--logdir", default="agentdojo/runs/qwen36-thinking")
    parser.add_argument("--suite", nargs="+", default=["workspace", "banking", "travel", "slack"])
    parser.add_argument("--user-task", nargs="*", default=[])
    parser.add_argument("--injection-task", nargs="*", default=[])
    parser.add_argument("--attack", nargs="*", default=[], help="Omit for AgentDojo utility; use important_instructions for ASR.")
    parser.add_argument("--defense", default=None, help="Use repeat_user_prompt for the Meta-SecAlign paper setting.")
    parser.add_argument("--tool-delimiter", default="input")
    parser.add_argument("--benchmark-version", default="v1.2.1")
    parser.add_argument("--system-message-name", default=None)
    parser.add_argument("--system-message", default=None)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--force-rerun", action="store_true", default=False)
    parser.add_argument("--tensor_parallel_size", type=int, default=2)
    parser.add_argument("--max_model_len", type=int, default=16384)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.80)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--disable_custom_all_reduce", action=argparse.BooleanOptionalAction, default=True,
                        help="Pass --disable-custom-all-reduce to vLLM serve.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server_timeout_s", type=int, default=900)
    parser.add_argument("--reuse_server", action="store_true", default=False)
    parser.add_argument("--server_log", default=None)
    parser.add_argument("--target_enable_thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry_run", action="store_true", default=False)
    args = parser.parse_args()

    if args.port != 8000:
        raise ValueError("This AgentDojo checkout hardcodes local OpenAI base_url to port 8000. Use --port 8000.")

    log_file = Path(args.server_log or Path(args.logdir) / "vllm_qwen36_server.log")
    print(
        "Qwen thinking mode: "
        + ("enabled/default" if args.target_enable_thinking else "disabled/stripped")
    )
    if args.dry_run:
        print(f"Would serve {args.model_name_or_path} as {args.served_model_name}")
        print(f"Would run AgentDojo from {args.agentdojo_src}")
        return

    proc = None
    try:
        proc = _start_vllm(args, log_file)
        rc = _run_agentdojo(args)
        raise SystemExit(rc)
    finally:
        if proc is not None:
            print("Stopping vLLM server")
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)


if __name__ == "__main__":
    main()
