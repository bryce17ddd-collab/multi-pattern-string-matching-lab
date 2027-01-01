"""
Multi-Pattern Exact String Matching Algorithms
==============================================
Implements five progressive algorithms for multi-pattern exact string matching:
  1. BruteForceMatcher      : Naive baseline O(N * M)
  2. KMPMultiMatcher        : Iterative Knuth-Morris-Pratt O(k * N + M)
  3. BMHMultiMatcher        : Iterative Boyer-Moore-Horspool avg O(k * N / m_bar + M)
  4. AhoCorasickTrieMatcher : Classic Aho-Corasick Automaton (Trie + Fail Links) O(N + M + Z)
  5. AhoCorasickDFAMatcher  : Optimized AC Automaton (Full DFA Transition Table +
                              Dictionary Suffix Link Compression + Dense Int States)

Each matcher exposes:
  - build(patterns)         : Preprocess pattern set
  - search(text)            : Clean, uninstrumented search returning list[(pat_id, start_pos)]
  - search_instrumented(text): Search returning (matches, op_stats_dict) for exact operation counts
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


MatchResult = List[Tuple[int, int]]


@dataclass
class OpStats:
    """Operation statistics collected in instrumented mode."""
    char_comparisons: int = 0
    state_transitions: int = 0
    fail_hops: int = 0
    output_checks: int = 0

    @property
    def total_ops(self) -> int:
        return self.char_comparisons + self.state_transitions + self.fail_hops


class BruteForceMatcher:
    """1. Naive Multi-Pattern Brute-Force Matcher (朴素暴力匹配算法)."""

    name = "Naive-BF"
    cn_name = "朴素暴力匹配(BF)"

    def __init__(self) -> None:
        self.patterns: List[str] = []

    def build(self, patterns: Sequence[str]) -> None:
        self.patterns = list(patterns)

    def search(self, text: str) -> MatchResult:
        matches: MatchResult = []
        n = len(text)
        for pat_id, pat in enumerate(self.patterns):
            m = len(pat)
            if m == 0 or m > n:
                continue
            limit = n - m + 1
            first_c = pat[0]
            for i in range(limit):
                if text[i] == first_c:
                    j = 1
                    while j < m and text[i + j] == pat[j]:
                        j += 1
                    if j == m:
                        matches.append((pat_id, i))
        return matches

    def search_instrumented(self, text: str) -> Tuple[MatchResult, OpStats]:
        matches: MatchResult = []
        stats = OpStats()
        n = len(text)
        for pat_id, pat in enumerate(self.patterns):
            m = len(pat)
            if m == 0 or m > n:
                continue
            limit = n - m + 1
            for i in range(limit):
                j = 0
                while j < m:
                    stats.char_comparisons += 1
                    if text[i + j] != pat[j]:
                        break
                    j += 1
                if j == m:
                    matches.append((pat_id, i))
        return matches, stats


class KMPMultiMatcher:
    """2. Iterative KMP Multi-Pattern Matcher (基于 KMP 的循环单模式匹配)."""

    name = "Iter-KMP"
    cn_name = "循环KMP算法"

    def __init__(self) -> None:
        self.patterns: List[str] = []
        self.lps_list: List[List[int]] = []

    @staticmethod
    def _compute_lps(pattern: str) -> List[int]:
        m = len(pattern)
        lps = [0] * m
        length = 0
        i = 1
        while i < m:
            if pattern[i] == pattern[length]:
                length += 1
                lps[i] = length
                i += 1
            elif length > 0:
                length = lps[length - 1]
            else:
                lps[i] = 0
                i += 1
        return lps

    def build(self, patterns: Sequence[str]) -> None:
        self.patterns = list(patterns)
        self.lps_list = [self._compute_lps(p) for p in self.patterns]

    def search(self, text: str) -> MatchResult:
        matches: MatchResult = []
        n = len(text)
        for pat_id, (pat, lps) in enumerate(zip(self.patterns, self.lps_list)):
            m = len(pat)
            if m == 0 or m > n:
                continue
            j = 0
            for i in range(n):
                ch = text[i]
                while j > 0 and ch != pat[j]:
                    j = lps[j - 1]
                if ch == pat[j]:
                    j += 1
                    if j == m:
                        matches.append((pat_id, i - m + 1))
                        j = lps[j - 1]
        return matches

    def search_instrumented(self, text: str) -> Tuple[MatchResult, OpStats]:
        matches: MatchResult = []
        stats = OpStats()
        n = len(text)
        for pat_id, (pat, lps) in enumerate(zip(self.patterns, self.lps_list)):
            m = len(pat)
            if m == 0 or m > n:
                continue
            j = 0
            for i in range(n):
                ch = text[i]
                while j > 0:
                    stats.char_comparisons += 1
                    if ch == pat[j]:
                        break
                    j = lps[j - 1]
                    stats.fail_hops += 1
                else:
                    stats.char_comparisons += 1
                if ch == pat[j]:
                    j += 1
                    if j == m:
                        matches.append((pat_id, i - m + 1))
                        j = lps[j - 1]
        return matches, stats


class BMHMultiMatcher:
    """3. Iterative Boyer-Moore-Horspool Matcher (基于 BMH 坏字符跳跃的循环匹配)."""

    name = "Iter-BMH"
    cn_name = "循环BMH算法"

    def __init__(self) -> None:
        self.patterns: List[str] = []
        self.shift_tables: List[Dict[str, int]] = []

    def build(self, patterns: Sequence[str]) -> None:
        self.patterns = list(patterns)
        self.shift_tables = []
        for pat in self.patterns:
            m = len(pat)
            table: Dict[str, int] = {}
            for i in range(m - 1):
                table[pat[i]] = m - 1 - i
            self.shift_tables.append(table)

    def search(self, text: str) -> MatchResult:
        matches: MatchResult = []
        n = len(text)
        for pat_id, (pat, shift) in enumerate(zip(self.patterns, self.shift_tables)):
            m = len(pat)
            if m == 0 or m > n:
                continue
            m1 = m - 1
            last_ch = pat[m1]
            i = 0
            limit = n - m
            while i <= limit:
                tail = text[i + m1]
                if tail == last_ch:
                    j = m1 - 1
                    while j >= 0 and text[i + j] == pat[j]:
                        j -= 1
                    if j < 0:
                        matches.append((pat_id, i))
                i += shift.get(tail, m)
        return matches

    def search_instrumented(self, text: str) -> Tuple[MatchResult, OpStats]:
        matches: MatchResult = []
        stats = OpStats()
        n = len(text)
        for pat_id, (pat, shift) in enumerate(zip(self.patterns, self.shift_tables)):
            m = len(pat)
            if m == 0 or m > n:
                continue
            m1 = m - 1
            i = 0
            limit = n - m
            while i <= limit:
                j = m1
                while j >= 0:
                    stats.char_comparisons += 1
                    if text[i + j] != pat[j]:
                        break
                    j -= 1
                if j < 0:
                    matches.append((pat_id, i))
                tail = text[i + m1]
                i += shift.get(tail, m)
        return matches, stats


class AhoCorasickTrieMatcher:
    """
    4. Classic Aho-Corasick Automaton (经典 Aho-Corasick 自动机 - Trie + Fail 链).
    Uses dictionary-based Trie transitions and runtime failure-link traversal.
    """

    name = "AC-Trie"
    cn_name = "经典AC自动机(Trie)"

    def __init__(self) -> None:
        self.goto: List[Dict[str, int]] = []
        self.fail: List[int] = []
        self.out: List[List[Tuple[int, int]]] = []  # (pat_id, pat_len)

    def build(self, patterns: Sequence[str]) -> None:
        goto: List[Dict[str, int]] = [{}]
        fail: List[int] = [0]
        out: List[List[Tuple[int, int]]] = [[]]

        # Phase 1: Construct Trie
        for pat_id, pat in enumerate(patterns):
            if not pat:
                continue
            u = 0
            for ch in pat:
                nxt = goto[u].get(ch)
                if nxt is None:
                    nxt = len(goto)
                    goto[u][ch] = nxt
                    goto.append({})
                    fail.append(0)
                    out.append([])
                u = nxt
            out[u].append((pat_id, len(pat)))

        # Phase 2: BFS to build failure links (classic: traverse fail chain at search time)
        q: deque[int] = deque()
        for ch, nxt in goto[0].items():
            fail[nxt] = 0
            q.append(nxt)

        while q:
            u = q.popleft()
            for ch, v in goto[u].items():
                q.append(v)
                f = fail[u]
                while f != 0 and ch not in goto[f]:
                    f = fail[f]
                fail[v] = goto[f].get(ch, 0)

        self.goto = goto
        self.fail = fail
        self.out = out

    def search(self, text: str) -> MatchResult:
        matches: MatchResult = []
        goto = self.goto
        fail = self.fail
        out = self.out
        u = 0
        for pos, ch in enumerate(text):
            while u != 0 and ch not in goto[u]:
                u = fail[u]
            u = goto[u].get(ch, 0)
            # Walk fail chain to collect all suffix matches
            tmp = u
            while tmp != 0:
                if out[tmp]:
                    for pat_id, plen in out[tmp]:
                        matches.append((pat_id, pos - plen + 1))
                tmp = fail[tmp]
        return matches

    def search_instrumented(self, text: str) -> Tuple[MatchResult, OpStats]:
        matches: MatchResult = []
        stats = OpStats()
        goto = self.goto
        fail = self.fail
        out = self.out
        u = 0
        for pos, ch in enumerate(text):
            while u != 0 and ch not in goto[u]:
                u = fail[u]
                stats.fail_hops += 1
            stats.state_transitions += 1
            u = goto[u].get(ch, 0)
            tmp = u
            while tmp != 0:
                stats.output_checks += 1
                if out[tmp]:
                    for pat_id, plen in out[tmp]:
                        matches.append((pat_id, pos - plen + 1))
                tmp = fail[tmp]
                if tmp != 0:
                    stats.fail_hops += 1
        return matches, stats


class AhoCorasickDFAMatcher:
    """
    5. Optimized Aho-Corasick Automaton (优化版 AC-DFA 自动机):
       Optimization 1: Full DFA transition table completion (消除运行时失配跳转循环，每字符严格 O(1) 单次数组索引)
       Optimization 2: Compact alphabet mapping (按出现字符集紧凑编码为 0..sigma-1，大幅缩减 DFA 表宽)
       Optimization 3: Dictionary Suffix Link compression (dict_fail 跳过无输出中间节点，直接串联有效输出)
    """

    name = "AC-DFA-Opt"
    cn_name = "优化AC自动机(DFA+压缩链)"

    def __init__(self) -> None:
        self.char_to_id: Dict[str, int] = {}
        self.sigma: int = 0
        self.dfa: List[List[int]] = []
        self.direct_out: List[List[Tuple[int, int]]] = []
        self.dict_fail: List[int] = []
        self.has_any_out: List[bool] = []

    def build(self, patterns: Sequence[str]) -> None:
        # Compact alphabet indexing: only characters present in patterns need DFA columns;
        # any unseen character automatically transitions to state 0 (root).
        alphabet = sorted({ch for p in patterns for ch in p})
        char_to_id = {ch: idx for idx, ch in enumerate(alphabet)}
        sigma = len(alphabet)

        if sigma == 0:
            self.char_to_id = {}
            self.sigma = 0
            self.dfa = []
            self.direct_out = []
            self.dict_fail = []
            self.has_any_out = []
            return

        # Phase 1: Build compact Trie using integer-indexed transition rows
        dfa: List[List[int]] = [[0] * sigma]
        fail: List[int] = [0]
        direct_out: List[List[Tuple[int, int]]] = [[]]

        for pat_id, pat in enumerate(patterns):
            if not pat:
                continue
            u = 0
            for ch in pat:
                cid = char_to_id[ch]
                nxt = dfa[u][cid]
                if nxt == 0:
                    nxt = len(dfa)
                    dfa[u][cid] = nxt
                    dfa.append([0] * sigma)
                    fail.append(0)
                    direct_out.append([])
                u = nxt
            direct_out[u].append((pat_id, len(pat)))

        # Phase 2: BFS to complete full DFA transition matrix & build dict_fail links
        num_states = len(dfa)
        dict_fail: List[int] = [0] * num_states
        q: deque[int] = deque()

        for cid in range(sigma):
            nxt = dfa[0][cid]
            if nxt != 0:
                fail[nxt] = 0
                dict_fail[nxt] = 0
                q.append(nxt)

        while q:
            u = q.popleft()
            f_u = fail[u]
            row_u = dfa[u]
            row_f = dfa[f_u]
            for cid in range(sigma):
                v = row_u[cid]
                if v != 0:
                    f_v = row_f[cid]
                    fail[v] = f_v
                    # Dictionary suffix link: skip intermediate states with no direct output
                    dict_fail[v] = f_v if direct_out[f_v] else dict_fail[f_v]
                    q.append(v)
                else:
                    # DFA transition completion: direct single-hop transition
                    row_u[cid] = row_f[cid]

        has_any_out = [bool(direct_out[s] or dict_fail[s]) for s in range(num_states)]

        self.char_to_id = char_to_id
        self.sigma = sigma
        self.dfa = dfa
        self.direct_out = direct_out
        self.dict_fail = dict_fail
        self.has_any_out = has_any_out

    def search(self, text: str) -> MatchResult:
        if self.sigma == 0:
            return []
        matches: MatchResult = []
        char_get = self.char_to_id.get
        dfa = self.dfa
        direct_out = self.direct_out
        dict_fail = self.dict_fail
        has_any_out = self.has_any_out
        u = 0
        for pos, ch in enumerate(text):
            cid = char_get(ch)
            if cid is None:
                u = 0
                continue
            u = dfa[u][cid]
            if has_any_out[u]:
                tmp = u
                while tmp != 0:
                    if direct_out[tmp]:
                        for pat_id, plen in direct_out[tmp]:
                            matches.append((pat_id, pos - plen + 1))
                    tmp = dict_fail[tmp]
        return matches

    def search_instrumented(self, text: str) -> Tuple[MatchResult, OpStats]:
        if self.sigma == 0:
            return [], OpStats()
        matches: MatchResult = []
        stats = OpStats()
        char_get = self.char_to_id.get
        dfa = self.dfa
        direct_out = self.direct_out
        dict_fail = self.dict_fail
        has_any_out = self.has_any_out
        u = 0
        for pos, ch in enumerate(text):
            stats.state_transitions += 1
            cid = char_get(ch)
            if cid is None:
                u = 0
                continue
            u = dfa[u][cid]
            if has_any_out[u]:
                tmp = u
                while tmp != 0:
                    stats.output_checks += 1
                    if direct_out[tmp]:
                        for pat_id, plen in direct_out[tmp]:
                            matches.append((pat_id, pos - plen + 1))
                    tmp = dict_fail[tmp]
                    if tmp != 0:
                        stats.fail_hops += 1
        return matches, stats


ALL_MATCHERS = [
    BruteForceMatcher,
    KMPMultiMatcher,
    BMHMultiMatcher,
    AhoCorasickTrieMatcher,
    AhoCorasickDFAMatcher,
]
