"""Explore a Medusa order sandbox, compile observed transitions, and replay a holdout."""

import argparse
from collections import deque
from datetime import datetime
from decimal import Decimal
from getpass import getpass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from uuid import uuid4
from urllib.parse import urlsplit

import requests

from run_experiment import ExperimentError, save_report, snapshot


# The connector supplies action contracts. The explorer learns their effects.
ACTIONS = ("collect", "fulfill", "cancel")
VARIANTS = {"unpaid": (), "paid": ("collect",), "fulfilled": ("collect", "fulfill")}


def state_key(state):
    return json.dumps(state, sort_keys=True, separators=(",", ":"))


class VirtualOrder:
    """An executable environment. Unknown transitions are reported as unsupported."""

    def __init__(self, definition, variant):
        self.transitions = definition["transitions"]
        self.initial = definition["variants"][variant]
        self.reset()

    def reset(self):
        self.state = self.initial.copy()
        return self.state.copy()

    def step(self, action):
        if action == "query":
            return {"accepted": True, "state": self.state.copy()}
        edge = self.transitions.get(state_key(self.state), {}).get(action)
        if edge is None:
            raise ExperimentError(f"未覆盖的状态转移 {action} {self.state}")
        self.state = edge["state"].copy()
        return {"accepted": edge["accepted"], "state": self.state.copy()}


class Medusa:
    def __init__(self, session, base, run_dir, order_limit):
        self.session = session
        self.base = base.rstrip("/")
        self.run_dir = run_dir
        self.order_limit = order_limit
        self.calls = 0
        self.created = 0

    def call(self, method, route, *, measure=False, **kwargs):
        self.calls += 1
        response = self.session.request(
            method, self.base + route, allow_redirects=False, timeout=(4, 30), **kwargs
        )
        if not (200 <= response.status_code < 300 or
                measure and response.status_code in {400, 409, 422}):
            detail = ""
            if route != "/auth/user/emailpass":
                try:
                    detail = str(response.json().get("message", ""))[:220]
                except (ValueError, AttributeError):
                    pass
            raise ExperimentError(f"{method} {route} HTTP {response.status_code} {detail}")
        return response

    def discover_catalog(self):
        regions = self.call("GET", "/admin/regions", params={"limit": 20}).json()["regions"]
        channels = self.call("GET", "/admin/sales-channels", params={"limit": 20}).json()["sales_channels"]
        options = self.call("GET", "/admin/shipping-options", params={
            "limit": 40, "fields": "+service_zone.geo_zones.*",
        }).json()["shipping_options"]
        if not channels:
            raise ExperimentError("Medusa 缺少销售渠道")
        for option in options:
            if option.get("provider_id") != "manual_manual":
                continue
            zone = option.get("service_zone") or {}
            countries = {z.get("country_code", "").lower() for z in zone.get("geo_zones", [])
                         if z.get("type") == "country"}
            for region in regions:
                for country in region.get("countries", []):
                    code = country["iso_2"].lower()
                    if countries and code not in countries:
                        continue
                    return {
                        "email": "agentrl-builder@example.com",
                        "region_id": region["id"], "sales_channel_id": channels[0]["id"],
                        "currency_code": region["currency_code"], "no_notification_order": True,
                        "items": [{"title": "AgentRL synthetic order item", "unit_price": 10, "quantity": 1}],
                        "shipping_methods": [{"shipping_option_id": option["id"], "name": option["name"], "amount": 0}],
                        "shipping_address": {"first_name": "AgentRL", "last_name": "Test",
                                             "address_1": "1 Test Street", "city": "Test City", "country_code": code},
                    }
        raise ExperimentError("未找到有国家配置的区域和 manual_manual 配送方式")

    def order(self, order_id):
        response = self.call("GET", f"/admin/orders/{order_id}")
        return response.json()["order"]

    def new_order(self):
        if self.created >= self.order_limit:
            raise ExperimentError(f"已达到 {self.order_limit} 张测试订单的上限")
        draft = self.call("POST", "/admin/draft-orders", json=self.payload).json()["draft_order"]
        draft_id = draft["id"]
        self.created += 1
        with (self.run_dir / "fixture_ids.txt").open("a", encoding="utf-8") as log:
            log.write(draft_id + "\n")
        order_id = self.call("POST", f"/admin/draft-orders/{draft_id}/convert-to-order", json={}).json()["order"]["id"]
        order = self.order(order_id)
        if not order["payment_collections"]:
            due = Decimal(str(order["summary"]["pending_difference"]))
            if not due.is_finite() or due <= 0:
                raise ExperimentError("测试订单待收款金额无效")
            self.call("POST", "/admin/payment-collections", json={"order_id": order_id, "amount": float(due)})
            order = self.order(order_id)
        return order

    def step(self, order, action):
        order_id = order["id"]
        if action == "query":
            return self.order(order_id), True, 200
        if action == "collect":
            collection, = order["payment_collections"]
            route = f"/admin/payment-collections/{collection['id']}/mark-as-paid"
            body = {"order_id": order_id, "provider_id": "pp_system_default"}
        elif action == "fulfill":
            route = f"/admin/orders/{order_id}/fulfillments"
            body = {"items": [{"id": item["id"], "quantity": item["quantity"]} for item in order["items"]],
                    "shipping_option_id": self.payload["shipping_methods"][0]["shipping_option_id"],
                    "no_notification": True}
        elif action == "cancel":
            route = f"/admin/orders/{order_id}/cancel"
            body = {}
        else:
            raise ExperimentError(f"未知动作 {action}")
        response = self.call("POST", route, measure=True, json=body)
        return self.order(order_id), 200 <= response.status_code < 300, response.status_code

    def restore(self, prefix, initial, transitions):
        order = self.new_order()
        if snapshot(order) != initial:
            raise ExperimentError("真实系统新订单的初始状态出现漂移")
        for action in prefix:
            expected = transitions[state_key(snapshot(order))][action]
            order, accepted, _ = self.step(order, action)
            if {"accepted": accepted, "state": snapshot(order)} != expected:
                raise ExperimentError(f"真实系统重建前缀时出现漂移 {prefix}")
        return order


def explore(reference):
    first = reference.new_order()
    initial = snapshot(first)
    queue = deque([(initial, ())])
    seen = {state_key(initial)}
    transitions = {}
    log_path = reference.run_dir / "exploration.jsonl"
    while queue:
        before, prefix = queue.popleft()
        key = state_key(before)
        transitions[key] = {}
        for action in ACTIONS:
            order = first if not prefix and action == ACTIONS[0] else reference.restore(prefix, initial, transitions)
            order, accepted, http_status = reference.step(order, action)
            result = {"accepted": accepted, "state": snapshot(order)}
            transitions[key][action] = result
            with log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps({"prefix": prefix, "before": before, "action": action,
                                      "http_status": http_status, **result}, ensure_ascii=False) + "\n")
            next_key = state_key(result["state"])
            if next_key not in seen:
                seen.add(next_key)
                queue.append((result["state"], (*prefix, action)))
        print(f"已探查 {len(transitions)} 个状态，发现 {len(seen)} 个状态，已创建 {reference.created} 张测试单", flush=True)
    variants = {}
    for name, prefix in VARIANTS.items():
        state = initial
        for action in prefix:
            edge = transitions[state_key(state)][action]
            if not edge["accepted"]:
                raise ExperimentError(f"真实系统拒绝生成变体 {name} 的准备动作 {action}")
            state = edge["state"]
        variants[name] = state
    if len({state_key(state) for state in variants.values()}) != len(VARIANTS):
        raise ExperimentError("三个变体应当具有不同的起始状态")
    return {"initial": initial, "variants": variants, "transitions": transitions}


def goal(state):
    return state["status"] == "canceled" and state["payment_status"] == "refunded" and state["refund_count"] == 1


def validate(reference, definition, cases, report):
    for case in cases:
        variant = case["variant"]
        environment = VirtualOrder(definition, variant)
        other = VirtualOrder(definition, variant)
        expected_start = environment.reset()
        order = reference.restore(VARIANTS[variant], definition["initial"], definition["transitions"])
        result = {"id": case["id"], "variant": variant, "start": expected_start,
                  "reference_start": snapshot(order), "steps": []}
        virtual_state = expected_start
        for action in case["sequence"]:
            order, accepted, http_status = reference.step(order, action)
            real = {"accepted": accepted, "state": snapshot(order)}
            try:
                virtual = environment.step(action)
                virtual_state = virtual["state"]
            except ExperimentError:
                virtual = None
                virtual_state = None
            result["steps"].append({"action": action, "reference": real, "http_status": http_status,
                                    "virtual": virtual, "match": real == virtual})
            if virtual is None:
                break
        result["reference_goal"] = goal(snapshot(order))
        result["virtual_goal"] = None if virtual_state is None else goal(virtual_state)
        result["reset_ok"] = environment.reset() == expected_start and other.state == expected_start
        result["passed"] = (result["reference_start"] == expected_start and result["reset_ok"] and
                            len(result["steps"]) == len(case["sequence"]) and
                            all(step["match"] for step in result["steps"]) and
                            result["reference_goal"] == result["virtual_goal"])
        report["cases"].append(result)
        save_report(reference.run_dir / "validation.json", report)
        print(f"{case['id']}  {'通过' if result['passed'] else '有差异'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:9000")
    parser.add_argument("--runs", type=Path, default=Path("builder_runs"))
    parser.add_argument("--holdout", type=Path, default=Path(__file__).with_name("medusa_holdout.json"))
    parser.add_argument("--max-orders", type=int, default=45)
    parser.add_argument("--replay", type=Path, metavar="ENVIRONMENT_JSON")
    parser.add_argument("--variant", choices=VARIANTS, default="unpaid")
    parser.add_argument("actions", nargs="*", choices=("query", *ACTIONS))
    args = parser.parse_args()
    if args.replay:
        definition = json.loads(args.replay.read_text(encoding="utf-8"))
        environment = VirtualOrder(definition, args.variant)
        print(json.dumps({"reset": environment.reset()}, ensure_ascii=False))
        for action in args.actions:
            print(json.dumps({"action": action, **environment.step(action)}, ensure_ascii=False))
        return 0
    if args.actions:
        parser.error("指定动作需要同时使用 --replay")
    url = urlsplit(args.url)
    if url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"} or url.username or url.path not in {"", "/"} or url.query or url.fragment:
        parser.error("只接受本机 HTTP Medusa 测试实例的根地址")
    run_dir = args.runs / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    run_dir.mkdir(parents=True)
    print(f"实验目录  {run_dir.resolve()}", flush=True)
    report = {"reference": args.url, "cases": []}
    with requests.Session() as session:
        session.trust_env = False
        reference = Medusa(session, args.url, run_dir, args.max_orders)
        try:
            reference.call("GET", "/health")
            email = os.environ.get("AGENTRL_TEST_EMAIL") or input("本地测试账号邮箱  ").strip()
            password = os.environ.get("AGENTRL_TEST_PASSWORD") or getpass("本地测试账号密码  ")
            login = reference.call("POST", "/auth/user/emailpass", json={"email": email, "password": password})
            session.headers["Authorization"] = f"Bearer {login.json()['token']}"
            reference.payload = reference.discover_catalog()
            definition = explore(reference)
            path = run_dir / "environment.json"
            save_report(path, definition)
            frozen = path.read_bytes()
            report.update({"definition_sha256": sha256(frozen).hexdigest(), "calls_before_validation": reference.calls})
            cases = json.loads(args.holdout.read_text(encoding="utf-8"))
            if not cases or {case["variant"] for case in cases} != set(VARIANTS):
                raise ExperimentError("保留序列必须覆盖三个变体")
            validate(reference, json.loads(frozen), cases, report)
        except (ExperimentError, requests.RequestException, OSError, ValueError, KeyError) as exc:
            report["error"] = str(exc)
            print(f"实验中止  {exc}", file=sys.stderr)
        report.update({"http_calls": reference.calls, "test_orders_created": reference.created})
        save_report(run_dir / "validation.json", report)
    if "error" in report:
        return 2
    passed = sum(case["passed"] for case in report["cases"])
    print(f"批量验真  {passed}/{len(report['cases'])} 通过", flush=True)
    return 0 if passed == len(report["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
