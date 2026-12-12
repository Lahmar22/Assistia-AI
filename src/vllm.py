from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable


DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER = "./lora_finetuned_model"
DEFAULT_PROMPTS = (
    "Ou est ma commande?",
    "Je souhaite demander un remboursement.",
    "Comment changer mon adresse de livraison?",
)


def serve(args: argparse.Namespace) -> int:
    """Start vLLM's OpenAI-compatible API server."""
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--dtype",
        args.dtype,
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
    ]
    if args.adapter:
        adapter = Path(args.adapter)
        if not adapter.exists():
            raise FileNotFoundError(
                f"Adapter directory not found: {adapter}. "
                "Use --adapter '' to deploy only the base model."
            )
        command.extend(["--enable-lora", "--lora-modules", f"assistia={adapter}"])
    if args.tensor_parallel_size > 1:
        command.extend(["--tensor-parallel-size", str(args.tensor_parallel_size)])

    print("Starting vLLM:")
    print(" ".join(str(part) for part in command), flush=True)
    return subprocess.call(command)


def load_prompts(path: str | None) -> tuple[str, ...]:
    if not path:
        return DEFAULT_PROMPTS
    prompts = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not prompts:
        raise ValueError("The prompts file is empty.")
    return tuple(prompts)


def gpu_memory_bytes() -> int:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return sum(int(value.strip()) for value in output.splitlines()) * 1024 * 1024
    except (FileNotFoundError, subprocess.SubprocessError, ValueError):
        return 0


def openai_request(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> tuple[float, float, int]:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    first_token = None
    output_tokens = 0
    with urllib.request.urlopen(request, timeout=120) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = event.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if content:
                if first_token is None:
                    first_token = time.perf_counter()
                output_tokens += len(content.split())
    finished = time.perf_counter()
    return (
        0.0 if first_token is None else first_token - started,
        finished - started,
        output_tokens,
    )


def benchmark_vllm(args: argparse.Namespace) -> dict:
    prompts = load_prompts(args.prompts)
    latencies: list[float] = []
    ttfts: list[float] = []
    output_tokens = 0
    started = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.concurrency
    ) as executor:
        futures = [
            executor.submit(
                openai_request,
                args.vllm_url,
                args.vllm_model,
                prompt,
                args.max_tokens,
            )
            for prompt in prompts
        ]
        for future in concurrent.futures.as_completed(futures):
            ttft, latency, tokens = future.result()
            ttfts.append(ttft)
            latencies.append(latency)
            output_tokens += max(tokens, 1)

    elapsed = time.perf_counter() - started
    return {
        "engine": "vLLM",
        "requests": len(prompts),
        "concurrency": args.concurrency,
        "mean_ttft_seconds": sum(ttfts) / len(ttfts),
        "mean_response_seconds": sum(latencies) / len(latencies),
        "throughput_tokens_per_second": output_tokens / elapsed,
        "gpu_memory_bytes": gpu_memory_bytes(),
    }


def benchmark_transformers(args: argparse.Namespace) -> dict:
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.generation.streamers import TextIteratorStreamer
    except ImportError as exc:
        raise SystemExit(
            "Transformers benchmark dependencies are missing. "
            "Install torch and transformers."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map="auto",
    )
    if args.adapter:
        adapter = Path(args.adapter)
        if adapter.exists():
            model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    prompts = load_prompts(args.prompts)
    latencies: list[float] = []
    ttfts: list[float] = []
    output_tokens = 0
    peak_memory_before = gpu_memory_bytes()
    started = time.perf_counter()

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        first_token = threading.Event()
        first_token_time: list[float] = []

        def watch_stream() -> None:
            for _ in streamer:
                if not first_token.is_set():
                    first_token_time.append(time.perf_counter())
                    first_token.set()

        thread = threading.Thread(target=watch_stream)
        request_started = time.perf_counter()
        thread.start()
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_tokens,
                do_sample=False,
                streamer=streamer,
            )
        thread.join()
        finished = time.perf_counter()
        latencies.append(finished - request_started)
        ttfts.append(
            first_token_time[0] - request_started
            if first_token_time
            else finished - request_started
        )
        output_tokens += int(generated.shape[-1] - inputs["input_ids"].shape[-1])

    elapsed = time.perf_counter() - started
    peak_memory_after = gpu_memory_bytes()
    return {
        "engine": "Transformers",
        "requests": len(prompts),
        "concurrency": 1,
        "mean_ttft_seconds": sum(ttfts) / len(ttfts),
        "mean_response_seconds": sum(latencies) / len(latencies),
        "throughput_tokens_per_second": output_tokens / elapsed,
        "gpu_memory_bytes": max(peak_memory_after, peak_memory_before),
    }


def write_benchmark(results: Iterable[dict], output: str | None) -> None:
    rows = list(results)
    fieldnames = list(rows[0].keys()) if rows else []
    if output:
        with open(output, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Benchmark written to {output}")
    print(json.dumps(rows, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deploy and benchmark the Assistia AI model with vLLM."
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    serve_parser = subcommands.add_parser("serve", help="Start vLLM API server")
    serve_parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    serve_parser.add_argument("--adapter", default=DEFAULT_ADAPTER)
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--dtype", default="auto")
    serve_parser.add_argument("--max-model-len", type=int, default=4096)
    serve_parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
    )
    serve_parser.add_argument("--tensor-parallel-size", type=int, default=1)
    serve_parser.set_defaults(handler=serve)

    benchmark_parser = subcommands.add_parser(
        "benchmark",
        help="Compare Transformers and a running vLLM OpenAI API",
    )
    benchmark_parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    benchmark_parser.add_argument("--adapter", default=DEFAULT_ADAPTER)
    benchmark_parser.add_argument(
        "--vllm-url",
        default="http://localhost:8000/v1/chat/completions",
    )
    benchmark_parser.add_argument("--vllm-model", default="assistia")
    benchmark_parser.add_argument("--prompts", help="Text file with one prompt per line")
    benchmark_parser.add_argument("--max-tokens", type=int, default=128)
    benchmark_parser.add_argument("--concurrency", type=int, default=4)
    benchmark_parser.add_argument("--skip-transformers", action="store_true")
    benchmark_parser.add_argument("--skip-vllm", action="store_true")
    benchmark_parser.add_argument("--output", help="Optional CSV output path")
    benchmark_parser.set_defaults(handler=None)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "serve":
        return args.handler(args)

    results: list[dict] = []
    if not args.skip_transformers:
        print("Benchmarking Transformers...", flush=True)
        results.append(benchmark_transformers(args))
    if not args.skip_vllm:
        print("Benchmarking vLLM...", flush=True)
        try:
            results.append(benchmark_vllm(args))
        except urllib.error.URLError as exc:
            raise SystemExit(
                f"Cannot reach vLLM at {args.vllm_url}. Start it with "
                "`python src/vllm.py serve`. Details: {exc}"
            ) from exc
    write_benchmark(results, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())