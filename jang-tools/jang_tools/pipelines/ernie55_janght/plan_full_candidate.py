"""Choose an exact-byte target plan using only measured full-depth holdout scores."""

import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path

from assemble_candidate import ASSETS
from candidate_budget import inventory, jangh_bytes, jangt_bytes
from score_profile import FORMATS
from source_audit import NATIVE_REVISION, save


def packed_bytes(fmt, dims):
    if fmt == "JANGT2":
        return jangt_bytes(*dims, 2, n_out_max=8)
    return jangh_bytes(*dims, int(fmt[-1]))


def measure_options(directory, layer, sizes):
    path = directory / f"L{layer:02d}-format-scores.json"
    data = path.read_bytes()
    report = json.loads(data)
    experts = report["experts"]
    if (report["revision"] != NATIVE_REVISION or report["layer"] != layer
            or not report["expert_fp8"] or not experts):
        raise ValueError(f"No valid disjoint native held-out scores for layer {layer}")
    energy = sum(expert["reference_energy"] for expert in experts.values())
    if not math.isfinite(energy) or energy <= 0:
        raise ValueError(f"Invalid held-out reference energy at layer {layer}")
    options = []
    for gate, down in product(FORMATS, repeat=2):
        name = f"{gate}/{down}"
        cost = sum(packed_bytes(fmt, dims) for fmt, dims in zip((gate, down, gate), sizes))
        error = sum(expert["scores"][name]["weighted_sse"] for expert in experts.values()) / energy
        if not math.isfinite(error) or error < 0:
            raise ValueError(f"Invalid holdout score for {name} at layer {layer}")
        options.append((cost, error, {"layer": layer, "gate_up": gate, "down": down,
                                     "payload_bytes": cost, "holdout_nmse": error,
                                     "scored_experts": len(experts), "scores_sha256": hashlib.sha256(data).hexdigest()}))
    return options


def choose(rows, available_bytes):
    # Sorted cost plus strictly improving error preserves every nondominated partial plan.
    states = {(0, False): (0.0, ())}
    for options in rows:
        extended = {}
        for (old_cost, hadamard), (old_error, plan) in states.items():
            for size, error, item in options:
                cost = old_cost + size
                if cost > available_bytes:
                    continue
                key = (cost, hadamard or "JANGH" in item["gate_up"] or "JANGH" in item["down"])
                score = old_error + error
                if key not in extended or score < extended[key][0]:
                    extended[key] = (score, (*plan, item))
        states = {}
        best = {False: math.inf, True: math.inf}
        for key, value in sorted(extended.items()):
            has_hadamard = key[1]
            if value[0] < best[has_hadamard]:
                best[has_hadamard] = value[0]
                states[key] = value
    valid = [(error, cost, plan) for (cost, has_hadamard), (error, plan) in states.items() if has_hadamard]
    if not valid:
        raise ValueError("The measured JANGH and JANGHT options exceed the byte budget")
    error, cost, selection = min(valid, key=lambda item: (item[0], item[1]))
    return cost, error / len(rows), selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("trunk", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cap-bytes", type=int, default=85_000_000_000)
    args = parser.parse_args()
    source_config = json.loads((args.source / "config.json").read_text())
    shape = inventory(json.loads((args.receipts / "source-headers.json").read_text()), source_config)
    stage = json.loads((args.trunk / "trunk-verification.json").read_text())
    if stage["revision"] != NATIVE_REVISION:
        raise ValueError("The trunk does not belong to the native expert weights")
    fixed = sum((args.trunk / name).stat().st_size for name in stage["shards"])
    fixed += sum((args.source / name).stat().st_size for name in (*ASSETS, "config.json"))
    reserve = 16 * 2**20
    layers = range(source_config["first_k_dense_replace"], source_config["num_hidden_layers"])
    options = [measure_options(args.profile, layer, [shape[layer, key] for key in ("w1", "w2", "w3")])
               for layer in layers]
    selected_bytes, objective, plan = choose(options, args.cap_bytes - fixed - reserve)
    report = {"revision": NATIVE_REVISION, "cap_bytes": args.cap_bytes, "header_reserve_bytes": reserve,
              "projected_target_bytes": fixed + selected_bytes, "mean_layer_holdout_nmse": objective,
              "objective": "Minimize mean layer normalized routed output error on disjoint native held-out rows",
              "calibration_trace_manifest_sha256": hashlib.sha256(
                  (args.profile / "calibration-traces.json").read_bytes()).hexdigest(),
              "units": plan}
    save(args.output, report)
    print(f"Planned {len(plan)} banks, {fixed + selected_bytes:,} bytes before final framing", flush=True)


if __name__ == "__main__":
    main()
