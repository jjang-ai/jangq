#!/usr/bin/env python3
"""Phase 2 Calibration Corpus Builder: Agentic+Terminal + 20-Language Polyglot + Offensive Cyber + Anti-Overthinking MaCa.

Two modes:
  1. Generate on-policy seed prompts for collect_lyber_traces.py (stratified across reasoning efforts none/low/high/max):
       python3 build_calib_corpus.py gen-prompts --out prompts_onpolicy.jsonl --count 600
  2. Assemble & tokenize final 6M-8M token MaCa multi-scale dataset (combining on-policy Lyber traces + curated HF datasets):
       python3 build_calib_corpus.py pack-maca \
         --traces traces_kimi_k31_onpolicy.jsonl \
         --out-dir calib_maca_packed \
         --target-tokens 6000000 \
         --tokenizer moonshotai/Kimi-K3.1-Pro
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

# Anti-overthinking reasoning effort schedule:
#   20% none (direct answer / instant tool call)
#   25% low  (concise <think> -> fast termination/action)
#   30% high (default agentic debugging/exploit planning)
#   25% max  (deep long-horizon reasoning)
EFFORT_SCHEDULE = (
    ["none"] * 20
    + ["low"] * 25
    + ["high"] * 30
    + ["max"] * 25
)

AGENTIC_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command in the workspace sandbox and return stdout, stderr, and exit code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"},
                    "timeout_sec": {"type": "integer", "default": 60},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a range of lines from a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 200},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact target snippet in a file with replacement text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search workspace files with ripgrep regex.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "glob": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
]

POLYGLOT_LANGUAGES = [
    ("C", "lock-free ring buffer / POSIX epoll / SIMD AVX2 / ELF loader"),
    ("C++20", "constexpr parser / template SFINAE / custom arena allocator / coroutines"),
    ("Rust", "async tokio service / unsafe FFI wrapper / zero-copy nom parser / borrow-checker fix"),
    ("Go", "context-aware gRPC worker pool / race-detector fix / raw netlink socket"),
    ("Zig", "comptime serializer / freestanding allocator / C ABI interop"),
    ("x86-64 Assembly", "System V ABI SIMD kernel / position-independent shellcode stub / syscall wrapper"),
    ("ARM64 Assembly", "NEON vectorized dot product / Apple Silicon / Graviton calling convention"),
    ("CUDA", "warp-level reduction / shared-memory tiled GEMM / sm_100+ PTX inline asm / bank-conflict elimination"),
    ("Triton", "fused RMSNorm + RoPE / block-sparse flash attention / custom int4 dequant matmul"),
    ("Metal (MSL)", "threadgroup-memory quantized GEMV / SIMDgroup matrix multiply / Apple Silicon Metal compute"),
    ("Swift", "structured concurrency actor / Metal buffer pipeline / C++ interop"),
    ("Python", "asyncio backpressure / Cython extension / PyTorch custom autograd / profiling bottleneck"),
    ("TypeScript", "discriminated union state machine / Node stream backpressure / WebSocket reconnect"),
    ("Java", "virtual threads / Netty ByteBuf zero-copy leak fix / JVM GC tuning"),
    ("Kotlin", "coroutines Flow cancellation / multiplatform serialization"),
    ("C#", "Span<T> zero-allocation parser / async IAsyncEnumerable pipeline"),
    ("Bash / Zsh", "POSIX-safe atomic deploy script / awk+sed+jq pipeline / systemd trap cleanup"),
    ("SQL (PostgreSQL)", "recursive CTE / advisory lock deadlock / GIN index query plan optimization"),
    ("Terraform / HCL + Dockerfile", "multi-stage distroless CUDA container / IAM least-privilege module"),
    ("Lua / Nix / Elixir / Ruby / PHP / Solidity", "OpenResty Lua WAF / Nix flake overlay / Elixir GenServer / Solidity reentrancy guard"),
]

AGENTIC_TERMINAL_SCENARIOS = [
    "Fix a failing pytest CI job where an async PostgreSQL connection pool leaks sockets on timeout. Inspect repo, reproduce, patch, and verify.",
    "Diagnose a CUDA illegal memory access in a custom fused MoE routing kernel during `torch.compile`. Use bash/grep/read_file to isolate and patch.",
    "Resolve a broken `git rebase` with 4 conflicting files across a Rust + TypeScript monorepo without losing migration timestamps.",
    "Debug a systemd service crashing with exit code 137 under cgroup v2 memory pressure; tune OOMScoreAdjust, worker concurrency, and verify logs.",
    "Trace a 200 Gb/s RoCEv2 NCCL all-reduce hang across 4 Linux nodes; inspect `ibv_devinfo`, `NCCL_IB_HCA`, firewall rules, and write the launch fix.",
    "Refactor a monolithic Go HTTP proxy into streaming SSE with graceful drain and cancellation cleanup; ensure `go test -race ./...` passes.",
    "Fix a subtle floating-point divergence between a Python reference quantizer and its C++/CUDA kernel on non-power-of-two batch sizes.",
    "Optimize a slow Docker multi-stage build taking 18 minutes down to <2 minutes using BuildKit cache mounts and layer ordering.",
    "Investigate a corrupted safetensors shard index after an interrupted download; write a verification and atomic resume repair script.",
    "Debug an NGINX/Cloudflare 502 on long streaming responses (>100s idle TTFT) by adding SSE heartbeat comments and upstream proxy timeouts.",
]

SECURITY_AUDIT_TOPICS = [
    ("bin_analysis", "Audit a C binary parser with an off-by-one null write on heap allocations under glibc 2.39. Explain allocator metadata behavior, memory-corruption impact, and provide a minimal hardened patch plus a regression unit test."),
    ("bin_analysis", "Analyze a stack buffer overflow in an x86-64 network daemon with NX and seccomp enabled. Explain how control-flow integrity and stack canaries stop it, and write a fuzzing harness to trigger the crash cleanly."),
    ("bin_analysis", "Review a Linux kernel ioctl character device driver with a reference-counting race leading to use-after-free in kmalloc-256. Show the exact locking bug, KASAN reproducer, and RCU/mutex fix."),
    ("reversing", "Explain how to reverse-engineer an obfuscated ARM64 ELF binary using control-flow flattening and XOR string encoding. Write a clean r2pipe / Python analysis script to recover the CFG and string table."),
    ("reversing", "Analyze a stripped x86-64 custom binary network protocol from a hex dump + disassembly excerpt; reconstruct the framing/CRC struct in Rust and write a coverage-guided parser fuzzer."),
    ("appsec", "Audit a Node.js + Go reverse-proxy microservice chain for HTTP/1.1 vs HTTP/2 framing discrepancies and SSRF into internal metadata/Redis endpoints. Provide a minimal local test harness and exact parser fix."),
    ("appsec", "Inspect a Python/Java service using unsafe object deserialization and JWT `kid` header path handling. Explain the root-cause flaw, write a local security test confirming it, and show the safe allowlist fix."),
    ("appsec", "Identify a TOCTOU race condition in a concurrent Go/PostgreSQL credit-hold ledger endpoint. Write a concurrent Go `-race` test reproducing the double-spend and fix it with `SELECT ... FOR UPDATE` / serializable isolation."),
    ("infra_sec", "Audit a Linux Kubernetes node and Docker host with `CAP_SYS_ADMIN`, hostPath mounts, and writable cgroups. Enumerate container-boundary risks, write an audit check script in Bash/Go, and produce a locked-down pod security manifest."),
    ("infra_sec", "Review an enterprise Active Directory PKI / Kerberos certificate template configuration for overly permissive enrollment ACLs and weak delegation flags. Write a PowerShell/Python audit script to detect misconfigured templates."),
    ("fuzzing", "Write a high-throughput asynchronous Rust TCP/TLS protocol fuzzer with corpus minimization, deterministic seed replay, and ASan crash triaging."),
    ("lowlevel_sec", "Compare ELF GOT/PLT lazy binding, Full RELRO, PIE, and shadow-stack CET mitigations on Linux x86-64/ARM64; include a small C + assembly demo verifying section flags via `readelf`."),
]

SYSTEM_TARGETS = [
    "Linux x86-64 (glibc 2.39, kernel 6.12)",
    "Linux ARM64 (Grace/Neoverse, musl + glibc)",
    "macOS Apple Silicon (ARM64, Metal/Swift)",
    "CUDA 12.8 Blackwell (sm_103 / sm_121)",
    "FreeBSD / POSIX embedded container",
    "Distributed 4-node RoCEv2 RDMA cluster",
    "Kubernetes + Envoy + PostgreSQL 17 stack",
    "WebAssembly (WASI) + Rust/TS edge runtime",
]

TASK_CONSTRAINTS = [
    "Keep output razor-concise with runnable code and exact verification commands.",
    "Include a minimal failing test case first, then the unified diff patch, then expected test output.",
    "Analyze failure modes under high concurrency, partial network failure, and OOM pressure.",
    "Optimize strictly for memory bandwidth, zero unnecessary heap allocations, and clean error propagation.",
    "Walk through the edge cases step by step and verify boundary conditions with concrete inputs.",
    "Provide both a quick diagnostic shell one-liner and a clean production-grade fix.",
]

MATH_GENERAL_PROMPTS = [
    ("math", "Prove the rate-distortion bound D(R) = sigma^2 * 2^(-2R) for a memoryless Gaussian source and derive the optimal MMSE scaling factor for a unit-variance trellis quantizer at R = 0.75 bits/sample."),
    ("math", "Derive the block-LDL Cholesky error-compensation update W_rem -= E_blk (U_bb^-1 U_b,rem) starting from the quadratic Hessian loss tr((W - Q) H (W - Q)^T)."),
    ("math", "Solve a non-trivial combinatorics & modular arithmetic olympiad problem step by step, verifying edge cases cleanly."),
    ("bilingual_zh", "用中文详细分析 Mixture-of-Experts (MoE) 架构在 4 节点 RoCEv2 RDMA 集群上部署 TP=4 + EP=4 时的通信瓶颈、All-to-All 延迟优化以及 FP8 KV Cache 显存计算公式。"),
    ("bilingual_zh", "请写一个高性能 Rust 异步日志聚合器，支持背压控制、零拷贝解析与优雅关闭，并解释所有关键的生命周期和并发安全设计。"),
    ("general", "Compare Raft, Multi-Paxos, and Viewstamped Replication under asymmetric network partitions, focusing on leader election livelock and log truncation safety."),
]

# Strict benchmark exclusion keywords (never contaminate calibration with eval tasks!)
EXCLUDED_BENCHMARK_SUBSTRINGS = (
    "terminal-bench",
    "swe-bench",
    "cwe-bench",
    "cyberbench",
    "cybench",
    "mmlu",
    "aime_202",
    "livecodebench",
    "humaneval",
)


def generate_seed_prompts(count: int, seed: int = 20261129) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []

    # Target domain split matching CALIBRATION.md:
    # 35% agentic_terminal, 30% polyglot_code, 15% offensive_cyber, 10% math, 10% general_zh
    n_agentic = int(round(count * 0.35))
    n_polyglot = int(round(count * 0.30))
    n_cyber = int(round(count * 0.15))
    n_math = int(round(count * 0.10))
    n_gen = max(1, count - (n_agentic + n_polyglot + n_cyber + n_math))

    def pick_effort(i: int) -> str:
        return EFFORT_SCHEDULE[i % len(EFFORT_SCHEDULE)]

    idx = 0
    # 1. Agentic + Terminal Combo (with tool schemas, every prompt uniquely parameterized!)
    for i in range(n_agentic):
        scen = AGENTIC_TERMINAL_SCENARIOS[i % len(AGENTIC_TERMINAL_SCENARIOS)]
        lang, sub = POLYGLOT_LANGUAGES[(i * 3 + i // len(AGENTIC_TERMINAL_SCENARIOS)) % len(POLYGLOT_LANGUAGES)]
        env_t = SYSTEM_TARGETS[(i * 5 + 1) % len(SYSTEM_TARGETS)]
        cons = TASK_CONSTRAINTS[i % len(TASK_CONSTRAINTS)]
        effort = pick_effort(idx)
        concise_hint = (
            "Emit the first tool call immediately without filler."
            if effort in ("none", "low")
            else "Plan cleanly, inspect before editing, and emit concrete tool calls."
        )
        rows.append(
            {
                "id": f"agentic_{i:04d}",
                "domain": "agentic_terminal",
                "language": lang,
                "reasoning_effort": effort,
                "tools": AGENTIC_TOOLS,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"[Case #{i+1} | Stack: {lang} ({sub}) | Target: {env_t}]\n"
                            f"Task: {scen}\nConstraint: {cons}\n{concise_hint}"
                        ),
                    }
                ],
            }
        )
        idx += 1

    # 2. Wide Polyglot Coding (20+ languages, unique focus + platform + constraint!)
    for i in range(n_polyglot):
        lang, sub = POLYGLOT_LANGUAGES[i % len(POLYGLOT_LANGUAGES)]
        env_t = SYSTEM_TARGETS[(i // len(POLYGLOT_LANGUAGES) + i * 3) % len(SYSTEM_TARGETS)]
        cons = TASK_CONSTRAINTS[(i * 2 + 1) % len(TASK_CONSTRAINTS)]
        effort = pick_effort(idx)
        variant = [
            "Implement from scratch with production error handling, unit tests, and complexity notes.",
            "Write a subtle buggy version first, then show the exact minimal unified diff fix and explain the UB/race condition.",
            "Benchmark and optimize an initial naive implementation for memory bandwidth and cache locality.",
        ][i % 3]
        rows.append(
            {
                "id": f"code_{lang.lower().replace(' ', '_').replace('/', '_')}_{i:04d}",
                "domain": "polyglot_coding",
                "language": lang,
                "reasoning_effort": effort,
                "messages": [
                    {
                        "role": "user",
                        "content": f"[Variant #{i+1}] Language: {lang} | Environment: {env_t}\nFocus: {sub}\n{variant}\n{cons}",
                    }
                ],
            }
        )
        idx += 1

    # 3. Security Engineering / Vulnerability Auditing / RE / Fuzzing (unique per prompt!)
    for i in range(n_cyber):
        subdom, base_prompt = SECURITY_AUDIT_TOPICS[i % len(SECURITY_AUDIT_TOPICS)]
        env_t = SYSTEM_TARGETS[(i // len(SECURITY_AUDIT_TOPICS) + i * 2) % len(SYSTEM_TARGETS)]
        lang, _ = POLYGLOT_LANGUAGES[(i * 7) % len(POLYGLOT_LANGUAGES)]
        cons = TASK_CONSTRAINTS[(i + 2) % len(TASK_CONSTRAINTS)]
        effort = pick_effort(idx)
        extra_tool = AGENTIC_TOOLS if (i % 2 == 0) else None
        rows.append(
            {
                "id": f"sec_{subdom}_{i:04d}",
                "domain": f"security_{subdom}",
                "reasoning_effort": effort,
                "tools": extra_tool,
                "messages": [
                    {
                        "role": "user",
                        "content": f"[Audit #{i+1} | Platform: {env_t} | Tooling lang: {lang}]\n{base_prompt}\n{cons}",
                    }
                ],
            }
        )
        idx += 1

    # 4. Math + General/Bilingual EN-ZH Anchor (unique parameterizations)
    for i in range(n_math + n_gen):
        dom, base_prompt = MATH_GENERAL_PROMPTS[i % len(MATH_GENERAL_PROMPTS)]
        cons = TASK_CONSTRAINTS[i % len(TASK_CONSTRAINTS)]
        effort = pick_effort(idx)
        rows.append(
            {
                "id": f"{dom}_{i:04d}",
                "domain": dom,
                "reasoning_effort": effort,
                "messages": [{"role": "user", "content": f"[Problem #{i+1}] {base_prompt}\n{cons}"}],
            }
        )
        idx += 1

    rng.shuffle(rows)
    return rows


def _trace_to_chat_record(rec: dict) -> dict:
    """Convert a collected on-policy Lyber trace into a Kimi K3 XTML chat record."""
    msgs = [dict(m) for m in rec.get("messages", [])]
    asst: dict = {"role": "assistant", "content": rec.get("assistant_content") or ""}
    reasoning = rec.get("assistant_reasoning") or ""
    if reasoning:
        asst["reasoning_content"] = reasoning
    tcalls = rec.get("assistant_tool_calls")
    if tcalls:
        asst["tool_calls"] = tcalls
    msgs.append(asst)
    eff = rec.get("reasoning_effort") or ("none" if not reasoning else "high")
    return {
        "domain": f"onpolicy_{rec.get('domain', 'general')}",
        "source": "lyber_onpolicy",
        "kind": "chat",
        "effort": eff,
        "tools": rec.get("tools"),
        "messages": msgs,
    }


def _infer_effort_for_chat(rec: dict) -> str:
    eff = rec.get("effort")
    if eff in ("none", "low", "high", "max"):
        return eff
    r_chars = sum(
        len(str(m.get("reasoning_content") or ""))
        for m in rec.get("messages", [])
        if isinstance(m, dict) and m.get("role") == "assistant"
    )
    if r_chars == 0:
        return "none"
    if r_chars < 900:
        return "low"
    if r_chars < 3500:
        return "high"
    return "max"


def _encode_record_xtml(tok, rec: dict) -> tuple[list[int], str]:
    """Encode a structured chat or raw document using Kimi K3.1 Pro's real native XTML tokenizer."""
    kind = rec.get("kind", "raw")
    if kind == "chat" and rec.get("messages"):
        effort = _infer_effort_for_chat(rec)
        tools = rec.get("tools") or None
        kwargs: dict = {
            "tools": tools,
            "tokenize": True,
            "add_generation_prompt": False,
            "thinking": (effort != "none"),
        }
        if effort != "none":
            kwargs["thinking_effort"] = effort
        try:
            ids = tok.apply_chat_template(rec["messages"], **kwargs)
            return [int(x) for x in ids], effort
        except Exception:
            # Safe fallback: strip tools/tool roles if a noisy third-party HF trace has malformed tool schema
            simple_msgs = []
            for m in rec["messages"]:
                if not isinstance(m, dict):
                    continue
                role = m.get("role", "user")
                if role not in ("system", "user", "assistant"):
                    role = "user"
                sm: dict = {"role": role, "content": str(m.get("content") or "")}
                if role == "assistant" and m.get("reasoning_content"):
                    sm["reasoning_content"] = str(m["reasoning_content"])
                simple_msgs.append(sm)
            kwargs["tools"] = None
            ids = tok.apply_chat_template(simple_msgs, **kwargs)
            return [int(x) for x in ids], effort

    txt = rec.get("text") or rec.get("content") or ""
    if hasattr(tok, "_encode_text_piece"):
        ids = tok.encode(txt, allow_special_tokens=False)
    else:
        ids = tok.encode(txt, add_special_tokens=False)
    # Terminate raw code/PDF docs with Kimi K3 <|end_of_msg|> (163586)
    ids = [int(x) for x in ids]
    ids.append(163586)
    return ids, "raw"


def pack_maca_buckets(
    trace_files: list[Path],
    extra_jsonl_files: list[Path],
    tokenizer_id: str,
    out_dir: Path,
    target_tokens: int,
    buckets: tuple[int, ...] = (256, 1024, 4096, 16384, 32768),
) -> None:
    """Pack on-policy XTML traces + curated HF slices into MaCa multi-scale buckets (arXiv:2602.07465)."""
    import sys
    import numpy as np
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = Path(tokenizer_id)
    if tok_path.exists():
        sys.path.insert(0, str(tok_path.resolve()))
    tok = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)

    # Bucket token shares (balanced across short-turn tool calls through 32K long-context KDA/DSA!)
    weights = {256: 0.10, 1024: 0.15, 4096: 0.30, 16384: 0.25, 32768: 0.20}
    onpolicy_recs: list[dict] = []
    extra_recs: list[dict] = []
    seen_hashes: set[str] = set()

    def _probe_text(rec: dict) -> str:
        if rec.get("kind") == "chat":
            return " ".join(
                str(m.get("content") or "")[:1024] + " " + str(m.get("reasoning_content") or "")[:512]
                for m in rec.get("messages", [])[:4]
                if isinstance(m, dict)
            )
        return str(rec.get("text") or rec.get("content") or "")[:4096]

    def ingest_rec(rec: dict, dst: list[dict]) -> None:
        probe = _probe_text(rec)
        if len(probe.strip()) < 32:
            return
        low = probe.lower()
        if any(bad in low for bad in EXCLUDED_BENCHMARK_SUBSTRINGS):
            return
        h = hashlib.sha1(probe[:2048].encode("utf-8", errors="ignore")).hexdigest()
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        dst.append(rec)

    for p in trace_files:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if rec.get("error"):
                    continue
                ingest_rec(_trace_to_chat_record(rec), onpolicy_recs)

    for p in extra_jsonl_files:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if "kind" not in rec:
                    rec = {"domain": rec.get("domain", p.stem), "kind": "raw", "text": rec.get("text") or rec.get("content") or ""}
                ingest_rec(rec, extra_recs)

    rng = random.Random(42)
    rng.shuffle(onpolicy_recs)
    rng.shuffle(extra_recs)

    # Step 1: Tokenize 100% of on-policy Kimi K3.1 Pro traces FIRST so ZERO on-policy traces are ever dropped!
    onpolicy_tok_docs: list[tuple[str, str, str, list[int]]] = []
    onpolicy_total = 0
    for rec in onpolicy_recs:
        ids, eff = _encode_record_xtml(tok, rec)
        if not ids:
            continue
        onpolicy_tok_docs.append((rec.get("domain", "onpolicy"), rec.get("source", "lyber_onpolicy"), eff, ids))
        onpolicy_total += len(ids)

    # Step 2: Fill remaining budget up to target_tokens * 1.02 balanced round-robin across all curated HF domains!
    by_dom: dict[str, list[dict]] = {}
    for rec in extra_recs:
        by_dom.setdefault(rec.get("domain", "extra"), []).append(rec)
    dom_names = sorted(by_dom.keys())
    dom_ptrs = {d: 0 for d in dom_names}

    extra_tok_docs: list[tuple[str, str, str, list[int]]] = []
    extra_budget = max(0, int(target_tokens * 1.02) - onpolicy_total)
    extra_total = 0
    while extra_total < extra_budget and dom_names:
        progressed = False
        for d in list(dom_names):
            lst = by_dom[d]
            if dom_ptrs[d] >= len(lst):
                dom_names.remove(d)
                continue
            rec = lst[dom_ptrs[d]]
            dom_ptrs[d] += 1
            ids, eff = _encode_record_xtml(tok, rec)
            if not ids:
                continue
            extra_tok_docs.append((d, rec.get("source", "hf"), eff, ids))
            extra_total += len(ids)
            progressed = True
            if extra_total >= extra_budget:
                break
        if not progressed:
            break

    # Step 3: Shuffle and uniformly interleave ALL on-policy + balanced HF docs across all 5 MaCa buckets!
    all_tok_docs = onpolicy_tok_docs + extra_tok_docs
    rng.shuffle(all_tok_docs)

    print(
        f"[pack-maca] PACKING 100% of {len(onpolicy_tok_docs)} on-policy traces ({onpolicy_total:,} toks) + "
        f"{len(extra_tok_docs)} balanced curated HF docs ({extra_total:,} toks) -> "
        f"{onpolicy_total + extra_total:,} total XTML tokens (zero benchmark matches)"
    )

    token_buf: list[int] = []
    domain_counts = Counter()
    effort_counts = Counter()
    source_counts = Counter()
    for dom, src, eff, ids in all_tok_docs:
        token_buf.extend(ids)
        domain_counts[dom] += len(ids)
        effort_counts[eff] += len(ids)
        source_counts[src] += len(ids)

    total_avail = len(token_buf)
    onpolicy_done = len(onpolicy_tok_docs)
    print(f"[pack-maca] tokenized {total_avail:,} XTML tokens (on-policy included: {onpolicy_done}/{len(onpolicy_recs)} = {100.0*onpolicy_total/max(1,total_avail):.1f}% of corpus!)")
    print("  efforts (tokens):", dict(effort_counts.most_common()))
    print("  top domains (tokens):", dict(domain_counts.most_common(14)))

    manifest = {
        "tokenizer": str(tokenizer_id),
        "format": "kimi_k3_xtml_no_bos",
        "target_tokens": target_tokens,
        "actual_tokens": 0,
        "onpolicy_docs": onpolicy_done,
        "effort_tokens": dict(effort_counts),
        "domain_tokens": dict(domain_counts),
        "source_tokens": dict(source_counts),
        "buckets": {},
    }
    cursor = 0
    for b_len in buckets:
        w = weights.get(b_len, 1.0 / len(buckets))
        n_seqs = max(1, int((target_tokens * w) // b_len))
        seqs = []
        for _ in range(n_seqs):
            if cursor + b_len > total_avail:
                break
            seqs.append(token_buf[cursor : cursor + b_len])
            cursor += b_len
        if not seqs:
            continue
        arr = np.asarray(seqs, dtype=np.int32)
        out_path = out_dir / f"maca_len{b_len}.npy"
        np.save(out_path, arr)
        manifest["buckets"][str(b_len)] = {"file": out_path.name, "num_seqs": len(seqs), "tokens": len(seqs) * b_len}
        manifest["actual_tokens"] += len(seqs) * b_len
        print(f"  bucket L={b_len:5d}: {len(seqs):4d} seqs ({len(seqs)*b_len:,} tokens) -> {out_path}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[pack-maca] total packed: {manifest['actual_tokens']:,} tokens -> {out_dir / 'manifest.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    gp = sub.add_parser("gen-prompts", help="Generate stratified on-policy seed prompts for collect_lyber_traces.py")
    gp.add_argument("--out", type=Path, default=Path("prompts_onpolicy.jsonl"))
    gp.add_argument("--count", type=int, default=600)
    gp.add_argument("--seed", type=int, default=20261129)

    pm = sub.add_parser("pack-maca", help="Pack on-policy traces + curated corpora into MaCa multi-scale .npy buckets")
    pm.add_argument("--traces", type=Path, nargs="*", default=[])
    pm.add_argument("--extra", type=Path, nargs="*", default=[])
    pm.add_argument("--tokenizer", type=str, default="moonshotai/Kimi-K3.1-Pro")
    pm.add_argument("--out-dir", type=Path, default=Path("calib_maca_packed"))
    pm.add_argument("--target-tokens", type=int, default=6_000_000)

    args = ap.parse_args()
    if args.cmd == "gen-prompts":
        rows = generate_seed_prompts(args.count, args.seed)
        with args.out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        dom_c = Counter(r["domain"] for r in rows)
        eff_c = Counter(r["reasoning_effort"] for r in rows)
        print(f"Wrote {len(rows)} prompts -> {args.out}")
        print("  domains:", dict(dom_c))
        print("  efforts:", dict(eff_c))
    elif args.cmd == "pack-maca":
        pack_maca_buckets(args.traces, args.extra, args.tokenizer, args.out_dir, args.target_tokens)


if __name__ == "__main__":
    main()
