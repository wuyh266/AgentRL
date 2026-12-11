"""agentrl：面向智能体训练的环境虚拟化 + 规模化生成框架。

分层（从下往上）：

    spec      环境是数据（字段/动作/转移/证据）
    runtime   确定性、可 fork、未建模即报错
    driver    真实环境接口（live / cassette）
    oracle    差分测试器：虚拟 vs 真实的一致率
    generate  从转移图造题、按距离分难度
    pool      子进程并行、超时可控、带吞吐统计
    cli       唯一入口

先跑 ``python -m agentrl validate adapters/medusa_order/spec.json``。
"""

from .errors import (
    AgentRLError,
    CassetteMiss,
    DriverError,
    EpisodeDone,
    InvariantViolation,
    SpecError,
    UnsupportedTransition,
)
from .runtime import Env, Runtime, Step
from .spec import SPEC_VERSION, EnvSpec, FieldSpec

__version__ = "0.1.0"

__all__ = [
    "AgentRLError",
    "CassetteMiss",
    "DriverError",
    "Env",
    "EnvSpec",
    "EpisodeDone",
    "FieldSpec",
    "InvariantViolation",
    "Runtime",
    "SPEC_VERSION",
    "SpecError",
    "Step",
    "UnsupportedTransition",
    "__version__",
]
