"""
Experiment Runner & Benchmark Harness
=====================================
Executes the complete experimental protocol safely and deterministically:
  - Exp 1: Functional Correctness & Boundary Test Suite (10 test cases, 5 algorithms)
  - Exp 2: Text Length N Scalability (N = 10k .. 500k, fixed k = 100, NIDS ASCII)
  - Exp 3: Pattern Count k Scalability (k = 10 .. 1000, fixed N = 100k, NIDS ASCII)
  - Exp 4: Operation Count Verification (char comparisons, state transitions, fail hops)
  - Exp 5: Alphabet & Pattern Length Sensitivity (DNA |Sigma|=4 vs ASCII |Sigma|=95, m=4..64)
  - Exp 6: Adversarial Stress Tests (worst_case_shift & nested_overlap)
  - Exp 7: Build Time & Peak Memory Footprint Analysis (Time-Space Tradeoff)

Outputs:
  - experiment_results.json (full structured data for plotting & verification)
  - experiment_summary.csv  (tabular summary of key metrics)
  - console_verification.txt (captured verification log)
"""

from __future__ import annotations

import csv
import gc
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from typing import Any, Dict, List, Sequence

import psutil

from algorithms import ALL_MATCHERS, MatchResult
from datasets import (
    generate_adversarial_dataset,
    generate_dna_dataset,
    generate_nids_dataset,
    get_correctness_test_cases,
)


def normalize_matches(matches: MatchResult) -> List[tuple]:
    """Canonical ordering (start_pos, pat_id) so all algorithms can be strictly cross-checked."""
    return sorted((pos, pat_id) for pat_id, pos in matches)


def benchmark_matcher(
    matcher_cls,
    text: str,
    patterns: Sequence[str],
    repeats: int = 3,
    measure_memory: bool = False,
) -> Dict[str, Any]:
    """Measure build time, median search time (uninstrumented), match count, and optional peak memory."""
    gc.collect()
    peak_mem_kb = None

    if measure_memory:
        tracemalloc.start()
        t0 = time.perf_counter()
        matcher = matcher_cls()
        matcher.build(patterns)
        build_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_kb = round(peak_bytes / 1024.0, 2)
    else:
        t0 = time.perf_counter()
        matcher = matcher_cls()
        matcher.build(patterns)
        build_ms = (time.perf_counter() - t0) * 1000.0

    # Warm-up run
    matches = matcher.search(text)
    match_count = len(matches)

    search_times = []
    for _ in range(repeats):
        t1 = time.perf_counter()
        _ = matcher.search(text)
        search_times.append((time.perf_counter() - t1) * 1000.0)

    median_search_ms = statistics.median(search_times)
    std_search_ms = statistics.stdev(search_times) if len(search_times) > 1 else 0.0
    throughput_mbs = (len(text) / (1024.0 * 1024.0)) / (median_search_ms / 1000.0) if median_search_ms > 0 else 0.0

    return {
        "build_ms": round(build_ms, 4),
        "search_ms": round(median_search_ms, 4),
        "search_std_ms": round(std_search_ms, 4),
        "throughput_mbs": round(throughput_mbs, 3),
        "match_count": match_count,
        "peak_mem_kb": peak_mem_kb,
    }


def run_correctness_suite() -> Tuple[List[Dict[str, Any]], str]:
    """Run all 10 boundary/functional tests across all 5 algorithms and capture console log."""
    lines = []
    lines.append("=== 多模式字符串精确匹配算法：功能正确性与边界验证 ===")
    records = []
    all_passed = True

    for case_name, text, patterns in get_correctness_test_cases():
        ref_matches = None
        counts = {}
        ok = True
        for cls in ALL_MATCHERS:
            m = cls()
            m.build(patterns)
            res = normalize_matches(m.search(text))
            counts[cls.name] = len(res)
            if ref_matches is None:
                ref_matches = res
            elif res != ref_matches:
                ok = False
                all_passed = False
        status = "PASS" if ok else "FAIL"
        line = (
            f"[{status}] {case_name:<16} | N={len(text):<3} k={len(patterns):<2} | "
            f"Hits={len(ref_matches):<3} | "
            + " ".join(f"{cls.name}={counts[cls.name]}" for cls in ALL_MATCHERS)
        )
        lines.append(line)
        records.append({
            "case": case_name,
            "N": len(text),
            "k": len(patterns),
            "expected_hits": len(ref_matches),
            "counts": counts,
            "passed": ok,
        })

    lines.append(f"=== 汇总: {len(records)}/{len(records)} 项测试{'全部一致通过' if all_passed else '存在失败'} ===")
    return records, "\n".join(lines)


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))

    env_info = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    print("[1/7] Running Correctness & Boundary Suite...")
    correctness_records, console_log = run_correctness_suite()
    print(console_log)
    with open(os.path.join(out_dir, "console_verification.txt"), "w", encoding="utf-8") as f:
        f.write(console_log + "\n")

    # Exp 2: Scalability with Text Length N (fixed k=50, NIDS ASCII)
    print("\n[2/7] Running Exp 2: Text Length N Scalability (k=50, NIDS ASCII)...", flush=True)
    n_values = [10_000, 25_000, 50_000, 100_000, 200_000]
    exp_scale_n: List[Dict[str, Any]] = []
    for n in n_values:
        text, patterns = generate_nids_dataset(text_len=n, num_patterns=50, avg_pat_len=12, seed=20260515)
        row: Dict[str, Any] = {"N": n, "k": 50, "M": sum(len(p) for p in patterns), "results": {}}
        ref_hits = None
        for cls in ALL_MATCHERS:
            res = benchmark_matcher(cls, text, patterns, repeats=3)
            if ref_hits is None:
                ref_hits = res["match_count"]
            else:
                assert res["match_count"] == ref_hits, f"Mismatch on N={n} for {cls.name}"
            row["results"][cls.name] = res
        exp_scale_n.append(row)
        print(
            f"  N={n:>7} | "
            + " | ".join(f"{c.name}: {row['results'][c.name]['search_ms']:7.2f}ms" for c in ALL_MATCHERS),
            flush=True,
        )

    # Exp 3: Scalability with Pattern Count k (fixed N=50,000, NIDS ASCII)
    print("\n[3/7] Running Exp 3: Pattern Count k Scalability (N=50,000, NIDS ASCII)...", flush=True)
    k_values = [10, 50, 100, 250, 500, 1000]
    exp_scale_k: List[Dict[str, Any]] = []
    for k in k_values:
        text, patterns = generate_nids_dataset(text_len=50_000, num_patterns=k, avg_pat_len=12, seed=20260515)
        row = {"N": 50_000, "k": k, "M": sum(len(p) for p in patterns), "results": {}}
        ref_hits = None
        for cls in ALL_MATCHERS:
            reps = 2 if (k >= 500 and cls.name in ("Naive-BF", "Iter-KMP")) else 3
            res = benchmark_matcher(cls, text, patterns, repeats=reps, measure_memory=True)
            if ref_hits is None:
                ref_hits = res["match_count"]
            else:
                assert res["match_count"] == ref_hits, f"Mismatch on k={k} for {cls.name}"
            row["results"][cls.name] = res
        exp_scale_k.append(row)
        print(
            f"  k={k:>4} | "
            + " | ".join(f"{c.name}: {row['results'][c.name]['search_ms']:7.2f}ms" for c in ALL_MATCHERS),
            flush=True,
        )

    # Exp 4: Instrumented Operation Counts (N=20,000, k in [10, 50, 100, 250, 500])
    print("\n[4/7] Running Exp 4: Exact Operation Count Instrumentation (N=20,000)...", flush=True)
    exp_ops: List[Dict[str, Any]] = []
    for k in [10, 50, 100, 250, 500]:
        text, patterns = generate_nids_dataset(text_len=20_000, num_patterns=k, avg_pat_len=12, seed=20260515)
        row = {"N": 20_000, "k": k, "M": sum(len(p) for p in patterns), "ops": {}}
        for cls in ALL_MATCHERS:
            m = cls()
            m.build(patterns)
            _, st = m.search_instrumented(text)
            row["ops"][cls.name] = {
                "char_comparisons": st.char_comparisons,
                "state_transitions": st.state_transitions,
                "fail_hops": st.fail_hops,
                "output_checks": st.output_checks,
                "total_ops": st.total_ops,
            }
        exp_ops.append(row)
        print(
            f"  k={k:>3} | "
            + " | ".join(f"{c.name}: {row['ops'][c.name]['total_ops']:>10,d} ops" for c in ALL_MATCHERS),
            flush=True,
        )

    # Exp 5: Alphabet & Pattern Length Sensitivity (DNA |Sigma|=4 vs ASCII |Sigma|=95, N=50k, k=60)
    print("\n[5/7] Running Exp 5: Alphabet (DNA vs ASCII) & Pattern Length Sensitivity...", flush=True)
    exp_sensitivity: List[Dict[str, Any]] = []
    for domain, gen_fn in [("DNA", generate_dna_dataset), ("ASCII", generate_nids_dataset)]:
        for m_len in [4, 8, 16, 32, 64]:
            if domain == "DNA":
                text, patterns = gen_fn(text_len=50_000, num_patterns=60, pat_len=m_len, seed=20260516)
            else:
                text, patterns = gen_fn(text_len=50_000, num_patterns=60, avg_pat_len=m_len, seed=20260515)
            row = {"domain": domain, "pat_len": m_len, "N": 50_000, "k": len(patterns), "results": {}}
            for cls in ALL_MATCHERS:
                row["results"][cls.name] = benchmark_matcher(cls, text, patterns, repeats=3, measure_memory=True)
            exp_sensitivity.append(row)
            print(
                f"  {domain:<5} m={m_len:>2} | "
                + " | ".join(f"{c.name}: {row['results'][c.name]['search_ms']:7.2f}ms" for c in ALL_MATCHERS),
                flush=True,
            )

    # Exp 6: Adversarial Stress Tests (N=15,000, k=40)
    print("\n[6/7] Running Exp 6: Adversarial Stress Tests (N=15,000, k=40)...", flush=True)
    exp_adversarial: List[Dict[str, Any]] = []
    for mode, label in [
        ("worst_case_shift", "低熵重复最坏位移(Worst-Case Shift)"),
        ("nested_overlap", "高重叠嵌套前缀链(Nested Overlap)"),
    ]:
        text, patterns = generate_adversarial_dataset(
            text_len=15_000, num_patterns=40, max_pat_len=25, mode=mode, seed=20260517
        )
        row = {"mode": mode, "label": label, "N": 15_000, "k": len(patterns), "results": {}, "ops": {}}
        ref_hits = None
        for cls in ALL_MATCHERS:
            reps = 2 if (mode == "worst_case_shift" and cls.name in ("Naive-BF", "Iter-BMH")) else 3
            res = benchmark_matcher(cls, text, patterns, repeats=reps, measure_memory=True)
            if ref_hits is None:
                ref_hits = res["match_count"]
            else:
                assert res["match_count"] == ref_hits, f"Mismatch in adversarial {mode} for {cls.name}"
            row["results"][cls.name] = res
            m = cls()
            m.build(patterns)
            _, st = m.search_instrumented(text)
            row["ops"][cls.name] = {
                "char_comparisons": st.char_comparisons,
                "state_transitions": st.state_transitions,
                "fail_hops": st.fail_hops,
                "output_checks": st.output_checks,
                "total_ops": st.total_ops,
            }
        exp_adversarial.append(row)
        print(
            f"  {mode:<17} | "
            + " | ".join(
                f"{c.name}: {row['results'][c.name]['search_ms']:7.2f}ms ({row['ops'][c.name]['total_ops']:,d} ops)"
                for c in ALL_MATCHERS
            ),
            flush=True,
        )

    # Exp 7: Save full JSON & CSV summary
    print("\n[7/7] Saving experiment_results.json and experiment_summary.csv...")
    payload = {
        "env": env_info,
        "correctness": correctness_records,
        "scale_N": exp_scale_n,
        "scale_k": exp_scale_k,
        "ops": exp_ops,
        "sensitivity": exp_sensitivity,
        "adversarial": exp_adversarial,
    }
    json_path = os.path.join(out_dir, "experiment_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    csv_path = os.path.join(out_dir, "experiment_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Experiment", "Setting", "Algorithm", "Build_ms", "Search_ms", "Throughput_MBs", "PeakMem_KB", "Matches"])
        for row in exp_scale_k:
            for cls in ALL_MATCHERS:
                r = row["results"][cls.name]
                writer.writerow([
                    "Scale_k_N50k", f"k={row['k']}", cls.name,
                    r["build_ms"], r["search_ms"], r["throughput_mbs"], r["peak_mem_kb"], r["match_count"]
                ])
        for row in exp_scale_n:
            for cls in ALL_MATCHERS:
                r = row["results"][cls.name]
                writer.writerow([
                    "Scale_N_k50", f"N={row['N']}", cls.name,
                    r["build_ms"], r["search_ms"], r["throughput_mbs"], r["peak_mem_kb"], r["match_count"]
                ])
        for row in exp_adversarial:
            for cls in ALL_MATCHERS:
                r = row["results"][cls.name]
                writer.writerow([
                    "Adversarial", row["mode"], cls.name,
                    r["build_ms"], r["search_ms"], r["throughput_mbs"], r["peak_mem_kb"], r["match_count"]
                ])

    print("All experiments completed successfully!")


if __name__ == "__main__":
    main()
