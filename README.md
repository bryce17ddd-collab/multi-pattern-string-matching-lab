# 多模式字符串精确匹配算法设计与优化 — 实验源码说明

本目录包含《算法设计与分析》课程实验报告对应的完整可运行实验系统，基于 Python 3.11 标准库及 `matplotlib` / `numpy` / `psutil` 构建。

## 文件结构

| 文件名 | 功能说明 |
| :--- | :--- |
| `algorithms.py` | 5 种多模式字符串精确匹配算法的完整实现（含非插桩计时模式与插桩操作计数模式）：朴素暴力匹配 (`BruteForceMatcher`)、循环 KMP (`KMPMultiMatcher`)、循环 BMH (`BMHMultiMatcher`)、经典 AC 自动机 (`AhoCorasickTrieMatcher`)、优化 AC-DFA 自动机 (`AhoCorasickDFAMatcher`) |
| `datasets.py` | 固定随机种子、完全可复现的多场景数据集生成器：NIDS 安全日志（ASCII 95 字符）、DNA 基因组 Motif（4 字符）、极端对抗测试串（低熵最坏位移 & 高重叠嵌套链）以及 10 组功能与边界标准测试用例 |
| `run_experiments.py` | 自动化基准测试与验证主程序，输出 `experiment_results.json`、`experiment_summary.csv` 与 `console_verification.txt` |
| `generate_charts.py` | 基于实测数据绘制 8 幅 300 DPI 高清中文实验图表（输出至 `figures/` 子目录） |

## 复现步骤

```bash
# 1. 运行功能正确性验证与 7 组完整性能基准测试
python run_experiments.py

# 2. 基于实测数据生成全部 8 幅实验图表
python generate_charts.py
```
