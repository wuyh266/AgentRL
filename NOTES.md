# NOTES：踩过的坑与待办

> 用途：**每次卡住就记一行**，哪怕当时没解决。这份文件的价值在你第二次遇到同一个坑时体现。
> 格式：现象 → 原因 → 处置。不要写"学习了 XX"，写能照着做的事。

## 环境 / 工具

- `pip install pytest` 卡住 90 秒无输出 → 这台机器的 pip 走网络超时（未查证镜像）→ 测试全部用
  stdlib `unittest`，`python -m unittest discover -s tests -v`。除非哪天 pip 通了，不要回头换框架。
- PowerShell 里 Python 的中文输出是乱码 → 控制台编码是 GBK，文件本身是 UTF-8 → 不是 bug；
  要真看中文就 `$env:PYTHONUTF8="1"`，或者把结果写进文件再读。
- `tempfile.TemporaryDirectory()` 在这个沙箱里清理时报 `PermissionError: [WinError 5]` → 系统临时目录
  不允许删 → 子进程缓存目录改用仓库内 `.agentrl/tmp/`，`shutil.rmtree(ignore_errors=True)` 收尾。
- Windows 上 `open()` 默认编码不是 UTF-8（即使是 Python 3.14）→ 所有文件读写显式
  `encoding="utf-8"`，读外部文件用 `utf-8-sig`。
- `python -m agentrl` 在子进程里会重新执行 `__main__` → 不要用 multiprocessing / spawn；
  一局一个 `python -m agentrl _episode` 子进程，父进程只做调度。

## 框架本身的坑（已修）

- `predicate.get_field` 用 `_MISSING` 当默认值的哨兵，和调用方传进来的 `_MISSING` 是同一个对象，
  于是"字段缺失"变成抛 `KeyError` 而不是返回哨兵 → 加独立的 `_ABSENT` 哨兵。
  教训：哨兵对象只能有一个职责。
- `util.dump_json(path, obj)` 的参数顺序是 **path 在前**，我一开始写反了 5 处 → 报
  `TypeError: argument should be a str or an os.PathLike ... not 'dict'`。记住顺序，别再猜。
- spec 的转移键必须由 `state.state_key()` 生成（`sort_keys=True` + `separators=(",",":")`）。
  手写 JSON 时很容易漏掉这一点；校验器会以"转移键未规范化"报出来。**不要手工拼这个键**。
- `Env.step` 在 `done` 之后再调会抛 `EpisodeDone`——批量跑时先判 `done`，不要指望环境兜底。
- 任务级用例和生成器用 `initial_state` 覆盖起点时，`variant` 字段会留在 trajectory 里为 null → 无害，
  但统计"按 variant 分组成功率"时别拿它当依据。

## 设计上刻意不做的事

- **不做随机性**：runtime 没有随机源。要随机是策略的事，环境必须可复现。
- **不做宽松 mock**：cassette 严格模式对不上就抛 `CassetteMiss`。宽松的 mock 会让一致率变成
  自欺欺人的 100%。
- **不做"静默跳过"**：未建模转移一定抛异常。可以被 catch，但必须计数。
- **不做通用 DSL 求值器**：谓词只有固定几种形式，禁止 eval。

## 待办（按优先级）

1. [ ] 起 Medusa（`cd medusa-order-lab && npm run dev`），配 `AGENTRL_TEST_EMAIL/PASSWORD`，
       用 `record` 把 9 条 inferred 验证掉；更新 spec 的 evidence，重跑 `replay`。
2. [ ] `live.py` 的 `refund_count` 目前靠 `order.refunds` 或 `/admin/refunds?order_id=` 兜底，
       未验证哪个在 2.23 上真的返回 → 接上真实服务后先手工核对一次。
3. [ ] 第二类环境（要和电商毫无关系）：只写 adapter + spec，记录工时与 `agentrl/` 改动行数。
4. [ ] 失败轨迹反哺：`policy` 记录 (state, action) 失败 → 生成器把"该状态作为 goal"加权。
5. [ ] cassette 的 header 里 `spec_digest` 现在是空串 → record 时写入，replay 时校验，防止
       spec 改了但 cassette 没重录导致的假一致。
6. [ ] 多环境汇总报告（`oracle.merge_reports`）还没有 CLI 入口。
