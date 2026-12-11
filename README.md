# agentrl：面向智能体训练的环境虚拟化框架

把「真实环境」变成**可执行、可回放、可度量、可批量生成**的虚拟环境。

这不是一个环境集合，而是**一个能长出环境的框架**。判断它有没有成功的唯一标准：
加下一个环境时，`agentrl/` 里需要改几行——目标是 0 行，只新增 `adapters/<name>/`。

```
真实环境 ──record──▶ cassette ──replay──▶ 虚拟环境 ──diff──▶ 一致率报告
                          ▲                    │
                          └── 差分测试（oracle） ┘
```

## 快速开始

```powershell
$env:PYTHONUTF8="1"

# 1. 看 spec：字段、动作、覆盖率、证据分布
.\.venv\Scripts\python.exe -m agentrl validate adapters\medusa_order\spec.json

# 2. 保真度：用 3 条真实观测测虚拟环境（不需要 Medusa 在跑）
.\.venv\Scripts\python.exe -m agentrl replay adapters\medusa_order\spec.json adapters\medusa_order\cassette_observed.jsonl

# 3. 造题：从转移图反向 BFS 算难度
.\.venv\Scripts\python.exe -m agentrl generate adapters\medusa_order\spec.json --n 20 --seed 0

# 4. 吞吐：子进程并行跑一批
.\.venv\Scripts\python.exe -m agentrl bench adapters\medusa_order\spec.json --n 32 --workers 8

# 5. 自测
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

实测（这台机器，单实例）：6 局 / 0.58s @ 3 并发 ≈ **616 局/分钟**，平均 284ms/局。

## 目录

```
agentrl/
  spec.py      环境是数据：state_schema / actions / transitions / evidence / tasks
  runtime.py   确定性转移；未建模即抛 UnsupportedTransition；Env 给智能体用
  driver.py    Driver 协议 + 录放：RecordDriver / CassetteDriver（严格模式）
  oracle.py    差分测试器：一致率、差异归因、跨环境汇总
  generate.py  转移图 → 难度（反向 BFS）→ 可解任务
  policy.py    random / scripted / 外部模型
  pool.py      子进程并行、超时、吞吐统计、确定性 seed
  predicate.py 谓词 DSL（禁止 eval）
  state.py     规范化 / 观测投影 / 哈希
  cli.py       唯一入口：python -m agentrl <命令>
adapters/
  medusa_order/
    spec.json               实例 1：4 状态 × 4 动作，12/16 已建模
    cassette_observed.jsonl 3 条真实观测（来自 runs/20261207-114434-ac4109c7/report.json）
    live.py                 真实驱动（**未用真实服务验证**，见文件头）
tests/test_core.py          22 个测试，标准库 unittest
runs/                       实验输出
```

## 五个缝，对应五种工作

| 缝 | 文件 | 加新环境时 | 加新能力时 |
|---|---|---|---|
| spec | `spec.py` | 写一份 JSON | 加字段类型 / 动作前置条件 |
| runtime | `runtime.py` | 不动 | 加转移语义（现在是查表） |
| adapter | `adapters/*/live.py` | 唯一写领域代码的地方 | 换协议只改这里 |
| oracle | `oracle.py` | 不动 | 新的比对口径（轨迹级/任务级） |
| generator | `generate.py` | 不动 | 新的探索器 / 难度函数 |

**规则：adapter 只能依赖 `agentrl` 的公开 API，`agentrl` 不知道任何 adapter 的存在。**
违反这条就说明抽象错了，停下来改框架，不要在外面绕过去。

## 三个研究问题，框架各长一块肉

1. **保真度**（课题指标 b：一致率 ≥90%）
   `oracle.replay_cassette` 给数。关键是**观测投影**：只比 `observable: true` 的字段。
   现在实例 1 是 3/3 = 100%，但这 3 条就是建模依据——这是冒烟测试，不是结论。
   真正有意义的是 `inferred` 的 9 条转 live 之后还剩几条对。

2. **覆盖**（课题要求任务多样性 / 状态覆盖率）
   `spec.coverage()` 给 (状态×动作) 的已知/未知比例；`UnsupportedTransition` 是暴露缺口的探针，
   不是错误。当前 12/16 = 75%，缺的 4 条全在 `fulfill`。

3. **任务生成与难度**（课题指标 c）
   `generate.sample_tasks` 按图距离造题，`verify_task` 保证可解；`difficulty_histogram` 是课程表。
   下一步接失败轨迹：把策略失败的 (状态, 动作) 反哺成新目标状态，这是"难度自适应"的入口。

## 这个框架**还没**做的事（别当成已有）

- `live.py` 没连过真 Medusa（`VERIFIED = False`），`collect` / `fulfill` 故意不实现。
- 只有一类环境（电商订单）。第二类实例才检验抽象——**下一个环境是真正的考试**。
- 没有基础设施层（分布式 reset、轨迹存储、训练编排）。那是 verl / SkyRL / Harbor 的地盘，
  不要在这里重写；本框架只负责 env 的语义和度量。
- 没有模型接入（只有 `ModelPolicy` 这个接口）。

## 下一步

1. 起 Medusa，用 `record` 把 9 条 `inferred` 变成 `observed`，跑出第二个真实一致率（这是第一个能写进论文的数）。
2. 加第二类环境（选一个和订单毫无关系的：文件系统 / 日历 / 代码仓库），只写 adapter + spec，
   记录"花了几小时、改了几行 agentrl"。超过一天就说明抽象要重做。
3. 接一个策略（随机 → 简单规则 → 小模型），让 `bench` 的成功率变成学习曲线。
