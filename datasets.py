"""
Benchmark Datasets & Test Case Generators
=========================================
Deterministic, reproducible dataset builders (fixed RNG seeds) covering three
real-world multi-pattern exact string matching domains:

1. NIDS / Security Log Dataset (ASCII printable, |Sigma| = 95)
   - Simulates HTTP/API traffic logs interleaved with Snort/Suricata-style
     attack signatures (SQL injection, XSS, path traversal, shellcode tokens).
2. Bioinformatics DNA Motif Dataset (DNA alphabet {A, C, G, T}, |Sigma| = 4)
   - Simulates genomic sequencing reads with biologically structured GC-content
     (~48% GC) and implanted conserved regulatory/pathogen motifs.
3. Adversarial / Degenerate Stress Dataset (Low-entropy {a, b}, |Sigma| = 2)
   - Stress-tests worst-case O(N*M) degeneration of Brute-Force & BMH and long
     failure/output-chain traversal of Classic AC-Trie using repetitive text and
     deeply nested overlapping patterns.
"""

from __future__ import annotations

import random
import string
from typing import List, Tuple

ASCII_ALPHABET = string.ascii_letters + string.digits + "/_-.?=&:%@:;[]{}()<>!+*#, "
DNA_ALPHABET = "ACGT"

# Realistic Snort/Suricata-inspired NIDS signature fragments (safe benign strings)
NIDS_SEED_SIGNATURES = [
    "UNION SELECT",
    "DROP TABLE",
    "<script>alert(",
    "../../etc/passwd",
    "cmd.exe /c",
    "/bin/sh -i",
    "OR 1=1--",
    "eval(base64_decode",
    "xp_cmdshell",
    "document.cookie",
    "SELECT * FROM",
    "INSERT INTO users",
    "chmod 777 /tmp",
    "wget http://",
    "curl -sSL",
    "Authorization: Basic",
    "X-Forwarded-For:",
    "javascript:void(0)",
    "onerror=fetch(",
    "WAITFOR DELAY",
]


def generate_nids_dataset(
    text_len: int,
    num_patterns: int,
    avg_pat_len: int = 12,
    implant_rate: float = 0.0005,
    seed: int = 20260515,
) -> Tuple[str, List[str]]:
    """Generate simulated NIDS HTTP/log stream and signature rule set."""
    rng = random.Random(seed)
    patterns: List[str] = []
    seen = set()

    # Include realistic seed signatures up to min(len, num_patterns)
    for sig in NIDS_SEED_SIGNATURES:
        if len(patterns) >= num_patterns:
            break
        if sig not in seen:
            patterns.append(sig)
            seen.add(sig)

    # Fill remaining patterns with structured token-like signatures of length around avg_pat_len
    min_l = max(4, avg_pat_len - 3)
    max_l = max(min_l, avg_pat_len + 3)
    while len(patterns) < num_patterns:
        plen = rng.randint(min_l, max_l)
        p = "".join(rng.choices(ASCII_ALPHABET, k=plen))
        if p not in seen:
            patterns.append(p)
            seen.add(p)

    # Generate background log stream
    chars = rng.choices(ASCII_ALPHABET, k=text_len)
    # Implant a controlled number of true matches so Z > 0 cleanly
    num_implants = max(5, int(text_len * implant_rate))
    for _ in range(num_implants):
        pat = rng.choice(patterns)
        if len(pat) < text_len:
            pos = rng.randint(0, text_len - len(pat))
            chars[pos : pos + len(pat)] = list(pat)

    return "".join(chars), patterns


def generate_dna_dataset(
    text_len: int,
    num_patterns: int,
    pat_len: int = 12,
    implant_rate: float = 0.0005,
    seed: int = 20260516,
) -> Tuple[str, List[str]]:
    """Generate genomic sequence (48% GC bias) and conserved DNA k-mer motifs."""
    rng = random.Random(seed)
    weights = [0.26, 0.24, 0.24, 0.26]  # A, C, G, T

    patterns: List[str] = []
    seen = set()
    max_possible = 4 ** pat_len
    target_k = min(num_patterns, max_possible)
    while len(patterns) < target_k:
        p = "".join(rng.choices(DNA_ALPHABET, weights=weights, k=pat_len))
        if p not in seen:
            patterns.append(p)
            seen.add(p)

    chars = rng.choices(DNA_ALPHABET, weights=weights, k=text_len)
    num_implants = max(5, int(text_len * implant_rate))
    for _ in range(num_implants):
        pat = rng.choice(patterns)
        if len(pat) < text_len:
            pos = rng.randint(0, text_len - len(pat))
            chars[pos : pos + len(pat)] = list(pat)

    return "".join(chars), patterns


def generate_adversarial_dataset(
    text_len: int,
    num_patterns: int = 60,
    max_pat_len: int = 25,
    mode: str = "worst_case_shift",
    seed: int = 20260517,
) -> Tuple[str, List[str]]:
    """
    Generate adversarial datasets:
      - 'worst_case_shift': text = 'a' * N (with periodic 'b'), patterns = 'a'*(m-1)+'b' or 'b'+'a'*(m-1)
        Triggers O(N * M) worst-case comparisons in BruteForce & BMH.
      - 'nested_overlap': text = 'a' * N with long shared-prefix patterns {'a'^L + 'b', 'a'^k}
        Triggers long failure-chain scanning in classic AC-Trie vs O(1) dict_fail hops in AC-DFA.
    """
    rng = random.Random(seed)
    if mode == "worst_case_shift":
        # Text is almost all 'a', patterns start with 'a'*(m-1)+'b' and 'b'+'a'*(m-1)
        chars = ["a"] * text_len
        for idx in range(500, text_len, 1000):
            chars[idx] = "b"
        text = "".join(chars)
        patterns = []
        seen = set()
        for i in range(num_patterns):
            length = max(6, min(max_pat_len, 6 + (i % (max_pat_len - 5))))
            # Mix 'a...ab' (hurts BF) and 'ba...a' (hurts BMH bad-character shift -> shift=1!)
            if i % 2 == 0:
                p = "b" + "a" * (length - 1)
            else:
                p = "a" * (length - 1) + "b"
            if p not in seen:
                patterns.append(p)
                seen.add(p)
        # Pad if needed with subtle variants near the end
        while len(patterns) < num_patterns:
            length = rng.randint(10, max_pat_len)
            pos_b = rng.randint(1, length - 2)
            p = "a" * pos_b + "b" + "a" * (length - pos_b - 1)
            if p not in seen:
                patterns.append(p)
                seen.add(p)
        return text, patterns

    # mode == 'nested_overlap': deep trie chain of 'a'*30 with only 1 short pattern 'a'*2
    # so AC-Trie walks 28 empty fail links at EVERY character, whereas AC-DFA jumps straight via dict_fail!
    text = "a" * text_len
    patterns = ["a" * 2]  # short match at every step
    for i in range(1, num_patterns):
        # Long dead-end prefix chains sharing 'a'*k + 'b' (and one long 'a'*max_pat_len + 'c')
        k = 4 + (i % (max_pat_len - 4))
        suffix = "b" if i % 2 == 0 else "c"
        p = "a" * k + suffix + ("a" * (i // (max_pat_len - 4)))
        patterns.append(p)
    # Add a long all-'a' non-matching prefix chain ending in 'b' to maximize trie depth reached on 'a'*N
    patterns[1] = "a" * max_pat_len + "b"
    return text, patterns


def get_correctness_test_cases() -> List[Tuple[str, str, List[str]]]:
    """Return 10 standardized functional & boundary test cases."""
    return [
        ("T01_空文本边界", "", ["abc", "a"]),
        ("T02_空模式集边界", "hello world", []),
        ("T03_单字符精确匹配", "ababa", ["a", "b"]),
        ("T04_模式长于文本", "abc", ["abcdef", "bcde"]),
        ("T05_零匹配无命中", "abcdefghij", ["xyz", "123", "klm"]),
        ("T06_全重叠嵌套模式", "aaaaab", ["a", "aa", "aaa", "ab", "aab", "aaab"]),
        ("T07_AC经典论文示例", "ushers", ["he", "she", "his", "hers"]),
        ("T08_DNA碱基保守基序", "ACGTACGTGCTAGCTACGTA", ["ACG", "CGTA", "GCTA", "TACG"]),
        ("T09_NIDS安全特征检测", "GET /index.php?id=1 UNION SELECT * FROM users; <script>alert(1)</script>",
         ["UNION SELECT", "SELECT * FROM", "<script>alert(", "DROP TABLE"]),
        ("T10_重复对抗串验证", "aaaaaaaaabaaaaaaaaab", ["baaaa", "aaaab", "aa"]),
    ]
