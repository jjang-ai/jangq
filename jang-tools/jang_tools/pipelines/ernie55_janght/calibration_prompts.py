"""Create a reviewed, benchmark-independent initial ERNIE trace manifest."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

LANGUAGES = {
    "c": "Use an explicit ownership contract for any allocated buffer.",
    "cpp": "Use range-friendly C++ and cover lifetime and iterator invalidation.",
    "go": "Use standard-library interfaces and cover cancellation and short reads.",
    "java": "Use standard Java and state how exceptions or resource scope work.",
    "javascript": "Use Node.js JavaScript with no third-party dependencies.",
    "kotlin": "Use Kotlin and describe how cancellation or nullability is represented.",
    "python": "Use standard-library Python and annotate relevant types.",
    "rust": "Use Rust and make error and ownership handling explicit.",
    "swift": "Use Swift 6 and describe actor isolation or task cancellation where relevant.",
    "typescript": "Use strict TypeScript and distinguish compile-time types from input validation.",
}

CODE_TASKS = {
    "lazy-merge": "Merge sorted input sequences lazily, preserving duplicate values and stable order. Include tests for empty inputs and equal keys.",
    "binary-records": "Read a stream of length-prefixed records. Validate length and incomplete reads, cap the per-record buffer at 64 KiB, and return explicit errors.",
    "interval-union": "Combine overlapping half-open timestamp intervals. Preserve exact endpoints and explain how adjacent intervals are handled.",
    "dedup-history": "Implement a bounded cache of recently seen event identifiers. Specify how updates, duplicate identifiers, and eviction interact.",
    "tail-lines": "Stream a local log file and produce the last N complete UTF-8 lines with bounded memory.",
}

OTHER = {
    "sql": [
        ("capture", "latest-account", "Given events(account_id, timestamp, id, payload), return the latest event per account. Break ties deterministically and include an index."),
        ("capture", "retention", "Given accounts(id, created_at) and sessions(account_id, started_at), compute 7-day retention by signup week. Define the denominator."),
        ("holdout", "asof-price", "Given product_prices(product_id, valid_from, price) and orders(product_id, purchased_at), calculate the price applicable to each order."),
    ],
    "shell": [
        ("capture", "log-count", "Write a portable shell script to count regular files named *.log without treating whitespace in filenames as separators."),
        ("capture", "test-failures", "Review a CI pipeline using make test | tee build.log. Preserve the test process exit status and retain the log in POSIX shell."),
        ("holdout", "read-build-summary", "Write a read-only shell command that reports the first 20 ERROR lines of the current local build log and distinguishes an empty match from a failed read."),
    ],
    "terminal": [
        ("capture", "swift-link", "A Swift package builds Debug and fails Release with an undefined symbol from a vendored static library. Propose a read-only diagnosis and reproducible checks."),
        ("capture", "pytest-timezone", "A test passes locally in UTC and fails in CI in Europe/Berlin on daylight saving boundaries. Use a minimal terminal investigation and suggest a test fix."),
        ("capture", "go-binary", "Build output: 'package app: build constraints exclude all Go files'. The file has a linux build tag and CI is macOS. Diagnose, and outline how to test both platforms."),
        ("capture", "rust-workspace", "A workspace has two packages with similarly named tests. Show commands to run one exact test and inspect dependency features without changing the repository."),
        ("holdout", "node-size", "A Node.js project installs successfully but CI runs out of disk during tests. Describe a measured triage that preserves generated build evidence and user files."),
    ],
    "defensive_security": [
        ("capture", "secret-log-review", "A local app serializes environment variables into its debug logs. Recommend a minimal patch, regression tests, and a safe response if logs were shared."),
        ("capture", "repo-permissions", "The fixture service reads a configuration file owned by the wrong Unix group. Diagnose the permission issue without widening access beyond the service account."),
        ("capture", "library-update", "Plan a safe update of a vulnerable dependency: identify affected versions, patch compatible usage, test, and record rollback criteria."),
        ("capture", "query-binding", "Review an invoice exporter that uses concatenated SQL. Show a bound-parameter fix and a regression case using a legitimate invoice label with an apostrophe."),
        ("holdout", "auth-log-triage", "A developer sees unexpected failed logins in a local service log. Explain how to correlate timestamps, preserve evidence, and tighten account protections."),
    ],
    "reasoning": [
        ("capture", "parallel-batches", "A build has 120 tasks. Five workers each handle 4 tasks per minute. A mandatory two-minute startup cannot overlap. Find the earliest finish time and compare it with four workers."),
        ("capture", "routing-mincost", "Two maintenance teams can each cover jobs with different costs. Assign four jobs given each team capacity and a small cost matrix of your own construction. Explain the method and verify the optimum by enumeration."),
        ("capture", "scheduling", "A reporting job runs at minute 12 of each hour. It takes 8 minutes normally or 15 in the slow regime. A downstream job runs at minute 25. Describe the race and propose a dependency scheme."),
        ("capture", "probability", "Two independently selected draws from a list have probabilities 0.3 and 0.2 of being marked. Find the probability exactly one is marked. State the assumptions."),
        ("holdout", "paths", "In a 5-by-6 rectangular grid, count shortest paths from one corner to the opposite with a forbidden vertex at (2, 3). Check the result using two methods."),
    ],
    "multilingual": [
        ("capture", "zh", "用中文解释为什么跨时区日历应该区分本地时间和绝对时间，并给出一个具体示例。"),
        ("capture", "es", "Explica cómo documentar un procedimiento de restauración de copias de seguridad para un equipo pequeño."),
        ("capture", "fr", "Compare deux stratégies pour vérifier la cohérence d'un cache local après l'annulation d'une requête."),
        ("capture", "ja", "時系列データの重複を除去するとき、同じタイムスタンプの項目をどう扱うべきか説明してください。"),
        ("capture", "ar", "اشرح الفرق بين الاختبار الوحدوي واختبار التكامل مع مثال عملي لنظام حجز بسيط."),
        ("holdout", "ko", "사용자가 대용량 파일을 읽는 작업을 취소했을 때 안전하게 자원을 정리하는 방법을 한국어로 설명하세요."),
    ],
    "general": [
        ("capture", "science", "Explain why dew can form on a clear night. Connect energy balance, humidity, and surface temperature."),
        ("capture", "prose", "Write a short description of a mountain train station at first light, using concrete sensory details."),
        ("capture", "operations", "Develop an agenda for a 45-minute engineering retrospective after a delayed launch, including owners and follow-through."),
        ("capture", "knowledge", "Summarize how a library catalog uses metadata to support discovery and interlibrary loans."),
        ("holdout", "synthesis", "Compare the tradeoffs of maintaining a community garden with a shared tool shed versus assigning each plot its own tools."),
    ],
}


TOOL_FIXTURES = (
    ("capture", "compiler-target", "target-matrix",
     "Read report target-matrix with the supplied tool. Explain why the test executable cannot run and give two read-only confirmations.",
     "Build target aarch64-unknown-linux-gnu. Runner uname x86_64. The kernel returned Exec format error."),
    ("capture", "locale-test", "locale-case",
     "Inspect report locale-case using the supplied tool. Identify the failing invariant and propose a minimal regression check.",
     "One date parse test passes in TZ=UTC and fails in TZ=Pacific/Auckland. The fixture passes a date-only string to a parser expecting a timestamp."),
    ("capture", "ci-artifacts", "ci-disk",
     "Fetch report ci-disk using the supplied tool and propose a read-only diagnosis of the pipeline's storage issue.",
     "Disk use rose by 9 GiB after integration tests. Test attachments use 8.6 GiB. Package cache size was unchanged."),
    ("capture", "package-scope", "workspace-tests",
     "Read report workspace-tests using the supplied tool. Describe how to confirm which manifest selected the wrong test package.",
     "Two workspace members expose a test named cache_roundtrip. The invocation ran from the parent workspace and selected the default member."),
    ("holdout", "release-symbol", "release-link",
     "Use the supplied tool to inspect report release-link, then give a short diagnosis and a verification step.",
     "Debug linked libarchive_debug.a. Release omitted libarchive_release.a. The missing symbol is exported by both archive variants."),
    ("holdout", "permission-triage", "fixture-permissions",
     "Use the supplied tool to inspect report fixture-permissions, then propose a scoped fix and a verification step.",
     "The service runs as appreader. The report file is 0640 with group reportview. The service user is in the appusers group only."),
)

REPORT_TOOL = [{
    "type": "function",
    "function": {
        "name": "read_saved_diagnostic",
        "description": "Read a stored diagnostic report from the scenario's fixture workspace",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
}]


def long_context():
    rows = [
        f"2026-11-25T12:{i // 60:02d}:{i % 60:02d}Z job={i:03d} suite={['swift', 'rust', 'python', 'typescript'][i % 4]} duration_ms={170+i*7} state={'flaky' if i in (12,153,204) else 'ok'}"
        for i in range(220)
    ]
    return "Read this CI ledger. Identify the flaky jobs by suite and compare the durations of the earliest and latest.\n" + "\n".join(rows)


def prompts():
    for language, guidance in LANGUAGES.items():
        for key, task in CODE_TASKS.items():
            split = "holdout" if key == "tail-lines" else "capture"
            yield split, "coding", f"{key}-{language}", f"Implement the following in {language}. {guidance}\n\n{task}"
    for domain, items in OTHER.items():
        for split, key, task in items:
            yield split, domain, key, task
    yield "capture", "long_context", "ci-ledger", long_context()


def main():
    destination = Path(sys.argv[1])
    ids = set()
    sizes = Counter()
    with destination.open("x") as handle:
        for split, domain, key, text in prompts():
            identifier = f"{domain}/{key}"
            digest = hashlib.sha256(text.encode()).hexdigest()
            if identifier in ids:
                raise ValueError(f"Duplicate manifest identifier {identifier}")
            ids.add(identifier)
            sizes[(split, domain)] += 1
            record = {"id": identifier, "split": split, "domain": domain, "effort": "high",
                      "source": "authored calibration fixture", "prompt_sha256": digest,
                      "messages": [{"role": "user", "content": text}]}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        for split, key, name, text, observation in TOOL_FIXTURES:
            domain = "terminal_tools"
            identifier = f"{domain}/{key}"
            if identifier in ids:
                raise ValueError(f"Duplicate manifest identifier {identifier}")
            ids.add(identifier)
            sizes[(split, domain)] += 1
            record = {"id": identifier, "split": split, "domain": domain, "effort": "high",
                      "source": "authored read-only tool fixture",
                      "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                      "messages": [{"role": "user", "content": text}],
                      "tools": REPORT_TOOL,
                      "fixture_result": {"name": "read_saved_diagnostic", "arguments": {"name": name},
                                         "message": {"role": "tool", "content": observation}}}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    for key in sorted(sizes):
        print(*key, sizes[key])


if __name__ == "__main__":
    main()
