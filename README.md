# agent-drift-detector

> Agent 行为漂移检测 —— 用 PSI 与 Z-score 比较基线期/观测期行为分布，自动分级告警。

## 1. 项目介绍

Agent 上线后行为会随 Prompt、数据、工具变更而缓慢漂移，等用户投诉才发现就晚了。`agent-drift-detector` 把行为抽象为"工具选择分布 + 延迟 + 质量分 + 错误率"四类信号：用**总体稳定性指数 PSI** 比较两期的工具分布，用 **Z-score** 检测延迟异常，再加质量下降与错误率跳升检测，综合给出 `STABLE / DRIFT / ALERT`，并附可操作建议。还带漂移历史追踪（等级分布、连续漂移次数、升级判定）。纯 Python 标准库实现。

参考项目：
- openlit/openlit — https://github.com/openlit/openlit （Agent 可观测与评估）
- whylabs/whylogs — https://github.com/whylabs/whylogs （数据漂移检测）

出处：GitHub Trending AI Agents 榜单、HN「The political economy of multi-agent governance」与国内 Agent 治理/可观测报告。仅借鉴"分布对比 + 漂移告警"理念，代码完全独立重写。

## 2. 核心架构

```
BehaviorWindow(samples) ──> tool_distribution / mean_latency / mean_score / error_rate
        │
        ├── population_stability_index(base_dist, curr_dist)   # 工具分布漂移
        ├── z_score(curr_lat, base_mean, base_std)             # 延迟漂移
        ├── score_drop = base_score - curr_score               # 质量下降
        └── err_jump = curr_err - base_err                     # 错误率跳升
                    │
        DriftPolicy(阈值) ──> DriftReport(4 信号 + 等级 + 建议)
                    │
        DriftHistory(累积) ──> level_counts / consecutive_drift / should_escalate
```

- **PSI**：`Σ(c-b)·ln(c/b)`，用 eps 平滑零概率；经验阈值 <0.1 稳定，>0.25 显著漂移。
- **Z-score**：`(观测均值-基线均值)/基线标准差`，std=0 时返回 0 避免除零。
- **等级**：PSI≥alert 阈值或质量下降翻倍→ALERT；任一信号触发→DRIFT；否则 STABLE。
- **DriftHistory**：连续处于 DRIFT/ALERT 达阈值则 `should_escalate=True`，适合做升级告警。

## 3. 目录结构

```
agent-drift-detector/
├── src/agent_drift_detector.py      # 核心实现（338 行）
├── tests/
│   ├── test_agent_drift_detector.py # 30 项 unittest
│   └── make_screenshots.py
├── screenshots/                     # 01-demo.png / 02-tests.png
├── README.md
└── .gitignore
```

## 4. 运行过程（真实实测）

```bash
$ cd agent-drift-detector
$ python -m unittest discover -s tests
Ran 30 tests in 0.007s
OK

$ python src/agent_drift_detector.py
基线: search 50% + summarize 50%，均延迟 265ms，质量 0.89
观测: search 50% + code_run 50%，均延迟 578ms，质量 0.735
漂移等级    : ALERT
  [!] 工具分布PSI: PSI=8.5155 (阈值 0.1)      # code_run 顶替 summarize
  [!] 延迟Z-score: Z=5.91，基线 266ms → 观测 578ms
  [!] 质量分下降: 下降 0.1550 (阈值 0.1)
  [!] 错误率上升: 上升 0.0400 (阈值 0.1)
漂移历史: {"level_counts": {"ALERT": 3}, "consecutive_drift": 3, "should_escalate": true}
```

演示中观测期用高价慢工具 `code_run` 顶替了 `summarize`，PSI 高达 8.5、延迟翻倍、质量下滑，四信号全部触发，判定 ALERT。

## 5. 截图说明

- `screenshots/01-demo.png`：两期统计、漂移报告、历史统计四段真实输出。
- `screenshots/02-tests.png`：30 项 unittest 全过。
- 中文用 `C:/Windows/Fonts/msyh.ttc` 微软雅黑渲染。

## 6. 与参考项目的差距

- whylogs/openlit 支持高基数特征、分箱策略、季节性基线与在线学习；本项目是离线两窗口对比，基线静态。
- PSI 对低频类别敏感，未做合并/平滑分箱（仅 eps 平滑）。
- 无真实时序数据源，样本为内置演示数据。
- 无告警推送通道（邮件/webhook），`should_escalate` 需调用方接入。

## 许可

MIT License © myzhgjb
