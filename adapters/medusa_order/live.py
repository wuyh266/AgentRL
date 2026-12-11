"""实例 1 的真实环境驱动：Medusa Admin API。

**状态：未用真实服务验证（VERIFIED = False）。** Medusa 当时没在跑，这份代码是
按 Medusa 2.x Admin API 的接口写的；第一次接上真实服务时，请先跑::

    python -m agentrl record adapters/medusa_order/spec.json \
        --driver adapters.medusa_order.live:MedusaLiveDriver \
        --driver-args '{"order_id": "order_xxx"}' \
        --out adapters/medusa_order/cassette_live.jsonl \
        --actions query,cancel,cancel

再把 `VERIFIED` 改成 True，并把新 cassette 加进 replay 测试。

账号从环境变量读（仓库里的 .env 没有 admin 账号）：
``AGENTRL_TEST_EMAIL`` / ``AGENTRL_TEST_PASSWORD``。
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from agentrl.errors import DriverError

STATE_FIELDS = ("status", "payment_status", "fulfillment_status")


class MedusaLiveDriver:
    """把 Medusa 的 HTTP 语义翻译成 spec 的状态 dict。

    刻意只实现 query / cancel：其余动作在真实服务上会改变外部资源（建支付会话、
    发货），在没有通过 cassette 校验之前不该由自动脚本随便触发。
    """

    name = "medusa-live"
    VERIFIED = False

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:9000",
        *,
        order_id: str | None = None,
        email: str | None = None,
        password: str | None = None,
        token: str | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.order_id = order_id
        self.email = email or os.environ.get("AGENTRL_TEST_EMAIL")
        self.password = password or os.environ.get("AGENTRL_TEST_PASSWORD")
        self.token = token
        self.timeout = timeout
        self._state: dict | None = None

    # ---------------------------------------------------------------- HTTP

    def _request(self, method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(url, data=data, method=method)
        request.add_header("Accept", "application/json")
        if data is not None:
            request.add_header("Content-Type", "application/json")
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8", "replace")
                return response.status, json.loads(body) if body else {}
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", "replace")
            try:
                payload_out = json.loads(body) if body else {}
            except ValueError:
                payload_out = {"raw": body}
            return error.code, payload_out
        except urllib.error.URLError as error:
            raise DriverError(
                f"连不上 {url}：{error.reason}。Medusa 没起？先 cd medusa-order-lab && npm run dev"
            ) from error

    def login(self) -> None:
        if self.token:
            return
        if not (self.email and self.password):
            raise DriverError(
                "缺少 admin 账号：设置 AGENTRL_TEST_EMAIL / AGENTRL_TEST_PASSWORD，"
                "或直接传 token="
            )
        status, payload = self._request(
            "POST", "/admin/auth/user", {"email": self.email, "password": self.password}
        )
        if status != 200 or "access_token" not in payload:
            raise DriverError(f"登录失败（HTTP {status}）：{payload}")
        self.token = payload["access_token"]

    # ---------------------------------------------------------------- 状态

    def _require_order(self) -> str:
        if not self.order_id:
            raise DriverError("需要 order_id：live 驱动必须绑定一个真实订单")
        return self.order_id

    def _refund_count(self, order: dict) -> int:
        refunds = order.get("refunds")
        if isinstance(refunds, list):
            return len(refunds)
        # Admin 单订单接口不一定带 refunds；退一步查一次（失败就报 0，并在 note 里明说）
        status, payload = self._request("GET", f"/admin/refunds?order_id={self.order_id}")
        if status == 200 and isinstance(payload.get("refunds"), list):
            return len(payload["refunds"])
        return 0

    def _state_from_order(self, order: dict) -> dict:
        state = {field: order.get(field) for field in STATE_FIELDS}
        state["refund_count"] = self._refund_count(order)
        return state

    def read_state(self) -> dict:
        self.login()
        status, payload = self._request(
            "GET",
            f"/admin/orders/{self._require_order()}?fields=id,status,payment_status,fulfillment_status,refunds",
        )
        if status != 200:
            raise DriverError(f"读取订单失败（HTTP {status}）：{payload}")
        order = payload.get("order", payload)
        self._state = self._state_from_order(order)
        return dict(self._state)

    # ---------------------------------------------------------------- Driver

    def reset(self, initial_state: dict) -> dict:
        """真实服务不能"重置到任意状态"——这里只做核对，不做构造。

        这是 live 驱动和虚拟环境的本质差别：虚拟环境可以 fork，真实环境不能。
        要真正构造起点，得走 infra 层的 seed 脚本（下单/收款），不在本驱动职责内。
        """
        actual = self.read_state()
        mismatch = {
            field: {"expected": initial_state.get(field), "actual": actual.get(field)}
            for field in initial_state
            if initial_state.get(field) != actual.get(field)
        }
        if mismatch:
            raise DriverError(
                "真实订单状态与期望起点不一致（live 不能重置外部状态）："
                + json.dumps(mismatch, ensure_ascii=False)
            )
        return actual

    def act(self, action: str, params: dict | None = None) -> dict:
        self.login()
        order_id = self._require_order()
        if action == "query":
            state = self.read_state()
            return {"state": state, "accepted": True, "http_status": 200, "message": ""}
        if action == "cancel":
            status, payload = self._request("POST", f"/admin/orders/{order_id}/cancel")
            state = self.read_state()
            message = payload.get("message", "") if isinstance(payload, dict) else ""
            return {
                "state": state,
                "accepted": status in (200, 201),
                "http_status": status,
                "message": message,
            }
        if action in ("collect", "fulfill"):
            raise DriverError(
                f"live 驱动尚未实现 {action!r}：需要先在真实服务上确认端点与副作用，"
                "再把确认结果写进 spec 的 evidence。先别自动跑这一步。"
            )
        raise DriverError(f"未知动作 {action!r}")

    def close(self) -> None:
        return None
