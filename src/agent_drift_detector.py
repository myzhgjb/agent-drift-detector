"""agent-drift-detector —— Agent 行为漂移检测工具。

纯 Python 标准库实现，零第三方依赖。解决的问题：Agent 上线后行为会随
Prompt / 数据 / 工具变更而缓慢漂移，等用户投诉才发现就晚了。本工具把
Agent 行为抽象为"工具选择分布 + 输出质量统计"，用总体稳定性指数 PSI
（Population Stability Index）比较基线期与观测期分布，用 Z-score 检测
连续指标漂移，自动分级：STABLE / DRIFT / ALERT。

参考项目：
- openlit/openlit (https://github.com/openlit/openlit) Agent 可观测与评估
- whylabs/whylogs (https://github.com/whylabs/whylogs) 数据漂移检测
仅借鉴"分布对比 + 漂移告警"理念，代码完全独立重写。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class BehaviorSample:
    """一次 Agent 行为样本。"""

    tool: str
    latency_ms: float
    score: float  # 输出质量分 0~1
    error: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": self.tool, "latency_ms": self.latency_ms,
            "score": self.score, "error": self.error,
        }


class BehaviorWindow:
    """行为窗口：一批样本，可计算分布与统计量。"""

    def __init__(self, name: str, samples: Optional[List[BehaviorSample]] = None) -> None:
        self.name = name
        self.samples: List[BehaviorSample] = list(samples or [])

    def add(self, sample: BehaviorSample) -> None:
        self.samples.append(sample)

    def tool_distribution(self) -> Dict[str, float]:
        if not self.samples:
            return {}
        counts = Counter(s.tool for s in self.samples)
        total = len(self.samples)
        return {k: round(v / total, 6) for k, v in counts.items()}

    def mean_latency(self) -> float:
        if not self.samples:
            return 0.0
        return round(sum(s.latency_ms for s in self.samples) / len(self.samples), 4)

    def std_latency(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        m = self.mean_latency()
        var = sum((s.latency_ms - m) ** 2 for s in self.samples) / len(self.samples)
        return round(math.sqrt(var), 4)

    def mean_score(self) -> float:
        if not self.samples:
            return 0.0
        return round(sum(s.score for s in self.samples) / len(self.samples), 4)

    def error_rate(self) -> float:
        if not self.samples:
            return 0.0
        return round(sum(1 for s in self.samples if s.error) / len(self.samples), 4)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "count": len(self.samples),
            "tool_distribution": self.tool_distribution(),
            "mean_latency": self.mean_latency(),
            "mean_score": self.mean_score(),
            "error_rate": self.error_rate(),
        }


def population_stability_index(base: Dict[str, float],
                               curr: Dict[str, float],
                               eps: float = 0.0001) -> float:
    """计算总体稳定性指数 PSI。

    PSI < 0.1 通常认为稳定；0.1~0.25 轻度漂移；> 0.25 显著漂移。
    """
    keys = set(base) | set(curr)
    psi = 0.0
    for k in keys:
        b = max(base.get(k, 0.0), eps)
        c = max(curr.get(k, 0.0), eps)
        psi += (c - b) * math.log(c / b)
    return round(psi, 6)


def z_score(value: float, mean: float, std: float) -> float:
    """计算 Z-score，std 为 0 时返回 0。"""
    if std == 0:
        return 0.0
    return round((value - mean) / std, 4)


@dataclass
class DriftSignal:
    """单维度漂移信号。"""

    dimension: str
    value: float
    threshold: float
    triggered: bool
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dimension": self.dimension, "value": self.value,
            "threshold": self.threshold, "triggered": self.triggered,
            "detail": self.detail,
        }


@dataclass
class DriftReport:
    """漂移检测总报告。"""

    baseline: str
    observed: str
    signals: List[DriftSignal]
    level: str  # STABLE / DRIFT / ALERT
    advice: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline": self.baseline, "observed": self.observed,
            "level": self.level,
            "signals": [s.to_dict() for s in self.signals],
            "advice": self.advice,
        }

    def render_text(self) -> str:
        lines = [
            "============================================",
            "  Agent 行为漂移检测报告 (agent-drift-detector)",
            "============================================",
            f"基线窗口    : {self.baseline}",
            f"观测窗口    : {self.observed}",
            f"漂移等级    : {self.level}",
            "--------------------------------------------",
        ]
        for s in self.signals:
            flag = "!" if s.triggered else "."
            lines.append(f"  [{flag}] {s.dimension}: {s.detail}")
        if self.advice:
            lines.append("--------------------------------------------")
            for i, a in enumerate(self.advice, 1):
                lines.append(f"  建议{i}: {a}")
        lines.append("============================================")
        return "\n".join(lines)


@dataclass
class DriftPolicy:
    """漂移阈值策略。"""

    psi_warn: float = 0.1
    psi_alert: float = 0.25
    latency_z_threshold: float = 2.0
    score_drop_threshold: float = 0.1
    error_rate_jump: float = 0.1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "psi_warn": self.psi_warn, "psi_alert": self.psi_alert,
            "latency_z_threshold": self.latency_z_threshold,
            "score_drop_threshold": self.score_drop_threshold,
            "error_rate_jump": self.error_rate_jump,
        }


class DriftDetector:
    """漂移检测器：对比基线窗口与观测窗口。"""

    def __init__(self, baseline: BehaviorWindow, observed: BehaviorWindow) -> None:
        self.baseline = baseline
        self.observed = observed

    def detect(self, policy: Optional[DriftPolicy] = None) -> DriftReport:
        policy = policy or DriftPolicy()
        base_dist = self.baseline.tool_distribution()
        curr_dist = self.observed.tool_distribution()
        psi = population_stability_index(base_dist, curr_dist)

        base_lat = self.baseline.mean_latency()
        curr_lat = self.observed.mean_latency()
        lat_z = z_score(curr_lat, base_lat, self.baseline.std_latency())

        score_drop = round(self.baseline.mean_score() - self.observed.mean_score(), 4)
        err_jump = round(self.observed.error_rate() - self.baseline.error_rate(), 4)

        signals = [
            DriftSignal("工具分布PSI", psi, policy.psi_warn,
                        psi >= policy.psi_warn,
                        f"PSI={psi:.4f} (阈值 {policy.psi_warn})"),
            DriftSignal("延迟Z-score", lat_z, policy.latency_z_threshold,
                        abs(lat_z) >= policy.latency_z_threshold,
                        f"Z={lat_z:.2f}，基线 {base_lat:.0f}ms → 观测 {curr_lat:.0f}ms"),
            DriftSignal("质量分下降", score_drop, policy.score_drop_threshold,
                        score_drop >= policy.score_drop_threshold,
                        f"下降 {score_drop:.4f} (阈值 {policy.score_drop_threshold})"),
            DriftSignal("错误率上升", err_jump, policy.error_rate_jump,
                        err_jump >= policy.error_rate_jump,
                        f"上升 {err_jump:.4f} (阈值 {policy.error_rate_jump})"),
        ]

        alert = psi >= policy.psi_alert or score_drop >= policy.score_drop_threshold * 2
        drift = any(s.triggered for s in signals)
        level = "ALERT" if alert else ("DRIFT" if drift else "STABLE")

        advice: List[str] = []
        if level == "STABLE":
            advice.append("行为稳定，维持当前版本")
        else:
            if psi >= policy.psi_warn:
                top_changed = self._top_changed_tool(base_dist, curr_dist)
                advice.append(f"工具选择分布变化最大: {top_changed}，检查对应工具 Prompt/描述")
            if abs(lat_z) >= policy.latency_z_threshold:
                advice.append("延迟异常，检查工具超时与外部依赖")
            if score_drop >= policy.score_drop_threshold:
                advice.append("输出质量下降，建议回滚最近 Prompt 变更")
            if err_jump >= policy.error_rate_jump:
                advice.append("错误率上升，检查工具可用性与参数校验")
        return DriftReport(
            baseline=self.baseline.name, observed=self.observed.name,
            signals=signals, level=level, advice=advice,
        )

    @staticmethod
    def _top_changed_tool(base: Dict[str, float], curr: Dict[str, float]) -> str:
        keys = set(base) | set(curr)
        if not keys:
            return "(无数据)"
        return max(keys, key=lambda k: abs(curr.get(k, 0) - base.get(k, 0)))


class DriftHistory:
    """漂移历史：按时间累积多次检测结果，统计等级分布与连续漂移。"""

    def __init__(self) -> None:
        self._reports: List[DriftReport] = []

    def append(self, report: DriftReport) -> None:
        self._reports.append(report)

    @property
    def reports(self) -> List[DriftReport]:
        return list(self._reports)

    def level_counts(self) -> Dict[str, int]:
        counts = Counter(r.level for r in self._reports)
        return dict(sorted(counts.items()))

    def consecutive_drift(self) -> int:
        """末尾连续处于 DRIFT/ALERT 的次数。"""
        streak = 0
        for report in reversed(self._reports):
            if report.level in ("DRIFT", "ALERT"):
                streak += 1
            else:
                break
        return streak

    def should_escalate(self, threshold: int = 3) -> bool:
        """连续漂移达到阈值则升级告警。"""
        return self.consecutive_drift() >= threshold

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total": len(self._reports),
            "level_counts": self.level_counts(),
            "consecutive_drift": self.consecutive_drift(),
            "reports": [r.to_dict() for r in self._reports],
        }


def build_demo_windows() -> tuple:
    """构造基线窗口（稳定）与观测窗口（明显漂移）。"""
    baseline = BehaviorWindow("baseline-week")
    for i in range(100):
        baseline.add(BehaviorSample("search", 200 + i % 30, 0.9, error=(i % 50 == 0)))
    for i in range(100):
        baseline.add(BehaviorSample("summarize", 300 + i % 40, 0.88, error=False))
    observed = BehaviorWindow("observed-week")
    for i in range(100):
        observed.add(BehaviorSample("search", 210 + i % 30, 0.85, error=False))
    for i in range(100):
        observed.add(BehaviorSample("code_run", 900 + i % 80, 0.62, error=(i % 10 == 0)))
    return baseline, observed


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Agent 行为漂移检测")
    parser.add_argument("--psi-warn", type=float, default=0.1)
    args = parser.parse_args(list(argv) if argv is not None else None)

    baseline, observed = build_demo_windows()
    print("[1] 基线窗口统计")
    print(json.dumps(baseline.to_dict(), ensure_ascii=False, indent=2))
    print("[2] 观测窗口统计")
    print(json.dumps(observed.to_dict(), ensure_ascii=False, indent=2))
    report = DriftDetector(baseline, observed).detect(
        DriftPolicy(psi_warn=args.psi_warn))
    print("[3] 漂移检测报告")
    print(report.render_text())
    history = DriftHistory()
    history.append(report)
    history.append(report)
    history.append(report)
    print("[4] 漂移历史统计")
    print(json.dumps({
        "level_counts": history.level_counts(),
        "consecutive_drift": history.consecutive_drift(),
        "should_escalate": history.should_escalate(),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
