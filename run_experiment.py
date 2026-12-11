"""在 agentRL 目录运行，批量比较本机 Medusa 和虚拟订单的取消行为。"""

import argparse
import json
import re
import sys
from datetime import datetime
from decimal import Decimal, InvalidOperation
from getpass import getpass
from pathlib import Path
from uuid import uuid4

import requests


BASE_URL = "http://127.0.0.1:9000"
STATE_FIELDS = ("status", "payment_status", "fulfillment_status", "refund_count")


class ExperimentError(Exception):
    pass


def response_message(response):
    try:
        message = response.json().get("message", "")
    except (ValueError, AttributeError):
        return ""
    return str(message)[:300]


def request(session, method, path, *, measure_rejection=False, **kwargs):
    try:
        response = session.request(
            method, BASE_URL + path, timeout=(4, 30), allow_redirects=False, **kwargs
        )
    except requests.RequestException as error:
        raise ExperimentError(
            f"{method} {path} 无法完成请求。请确认本机 Medusa 仍在运行。"
        ) from error

    status = response.status_code
    if 200 <= status < 300 or (measure_rejection and status in {400, 409, 422}):
        return response
    if path.startswith("/auth/"):
        raise ExperimentError(f"登录失败（HTTP {status}），请核对本机后台账户。")
    raise ExperimentError(f"{method} {path} 返回 HTTP {status}。{response_message(response)}")


def read_order(session, order_id, *, template=False):
    params = {"fields": "+sales_channel_id,+currency_code"} if template else None
    return request(session, "GET", f"/admin/orders/{order_id}", params=params).json()["order"]


def load_template_order_id(project):
    trace_path = project / "reference_paid.json"
    if not trace_path.is_file():
        raise ExperimentError("请先进入包含 reference_paid.json 的 agentRL 目录。")
    trace = json.loads(trace_path.read_text(encoding="utf-8-sig"))
    order_id = trace.get("order_id") if isinstance(trace, dict) else None
    if not isinstance(order_id, str) or not re.fullmatch(r"order_[A-Za-z0-9]+", order_id):
        raise ExperimentError("reference_paid.json 缺少有效的 Medusa 订单 ID。")
    return order_id


def draft_payload(template):
    """复用商品、配送和计税地区，使用实验专用的联系人信息。"""
    items = []
    for item in template["items"]:
        variant_id = item.get("variant_id") or (item.get("variant") or {}).get("id")
        if not variant_id:
            raise ExperimentError("模板中有商品缺少可复用的规格 ID。")
        items.append({
            "variant_id": variant_id,
            "quantity": item["quantity"],
            "unit_price": item["unit_price"],
        })
    if not items:
        raise ExperimentError("模板订单没有商品。")

    payload = {
        "email": "agentrl-test@example.com",
        "region_id": template["region_id"],
        "sales_channel_id": template["sales_channel_id"],
        "currency_code": template["currency_code"],
        "no_notification_order": True,
        "items": items,
        "shipping_methods": [
            {field: method[field] for field in ("name", "shipping_option_id", "amount")}
            for method in (template.get("shipping_methods") or [])
        ],
    }
    for key in ("shipping_address", "billing_address"):
        address = template.get(key)
        if address:
            location = {
                field: address[field]
                for field in ("city", "country_code", "postal_code", "province")
                if address.get(field)
            }
            payload[key] = {
                "first_name": "AgentRL",
                "last_name": "Test",
                "address_1": "1 Test Street",
                **location,
            }
    return payload


def snapshot(order):
    return {
        "status": order["status"],
        "payment_status": order["payment_status"],
        "fulfillment_status": order["fulfillment_status"],
        "refund_count": sum(
            len(payment.get("refunds") or [])
            for collection in order["payment_collections"]
            for payment in (collection.get("payments") or [])
        ),
    }


def simulate_cancel(before):
    """这里是虚拟环境的规则。返回动作是否被接受和操作后的状态。"""
    after = before.copy()
    if before["status"] == "canceled":
        return False, after

    after["status"] = "canceled"
    if before["payment_status"] == "captured":
        after["payment_status"] = "refunded"
        after["refund_count"] += 1
    elif before["payment_status"] == "not_paid":
        after["payment_status"] = "canceled"
    return True, after


def ensure_payment_collection(session, order, due):
    if not due.is_finite() or due <= 0:
        raise ExperimentError(f"测试订单 {order['id']} 的待收款金额需要大于零。")
    collections = order["payment_collections"]
    if not collections:
        response = request(session, "POST", "/admin/payment-collections", json={
            "order_id": order["id"], "amount": float(due),
        })
        return response.json()["payment_collection"]["id"]

    collection = collections[0]
    if (len(collections) != 1 or collection["status"] != "not_paid"
            or Decimal(str(collection["amount"])) != due):
        raise ExperimentError(f"测试订单 {order['id']} 的待支付记录与应付金额不匹配。")
    return collection["id"]


def run_case(session, order_id, label, expected_status, expected_payment=None):
    before = snapshot(read_order(session, order_id))
    if before["status"] != expected_status:
        raise ExperimentError(f"{label}的初始状态与场景要求不符。订单 {order_id}，状态 {before}")
    if expected_payment and before != {
        "status": expected_status,
        "payment_status": expected_payment,
        "fulfillment_status": "not_fulfilled",
        "refund_count": 0,
    }:
        raise ExperimentError(f"{label}的初始状态与场景要求不符。订单 {order_id}，状态 {before}")
    virtual_ok, virtual_after = simulate_cancel(before)
    response = request(session, "POST", f"/admin/orders/{order_id}/cancel", measure_rejection=True)
    real_ok = 200 <= response.status_code < 300
    real_after = snapshot(read_order(session, order_id))
    real = {"action_ok": real_ok, **real_after}
    virtual = {"action_ok": virtual_ok, **virtual_after}
    differences = {
        field: {"medusa": real[field], "virtual": virtual[field]}
        for field in ("action_ok", *STATE_FIELDS) if real[field] != virtual[field]
    }
    print(f"{label}  HTTP {response.status_code}  {'一致' if not differences else '有差异'}")
    for field, values in differences.items():
        print(f"  {field}  真实={values['medusa']}  虚拟={values['virtual']}")
    return {
        "case": label,
        "order_id": order_id,
        "before": before,
        "http_status": response.status_code,
        "medusa_message": "" if real_ok else response_message(response),
        "medusa": real,
        "virtual": virtual,
        "differences": differences,
    }


def save_report(path, report):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def run_experiment(session, template_id, path, report):
    payload = draft_payload(read_order(session, template_id, template=True))
    unpaid, paid = "未收款取消", "已收款取消"
    orders = report["orders"]
    amounts = {}
    for label in (unpaid, paid):
        draft = request(session, "POST", "/admin/draft-orders", json=payload).json()["draft_order"]
        draft_id = draft["id"]
        orders[label] = {"draft_id": draft_id}
        print(f"已创建用于{label}的草稿 {draft_id}")
        save_report(path, report)
        result = request(session, "POST", f"/admin/draft-orders/{draft_id}/convert-to-order", json={})
        order_id = result.json()["order"]["id"]
        orders[label]["order_id"] = order_id
        print(f"已转为测试订单 {order_id}")
        save_report(path, report)
        order = read_order(session, order_id)
        amounts[label] = Decimal(str(order["summary"]["pending_difference"]))
        orders[label]["payment_collection_id"] = ensure_payment_collection(session, order, amounts[label])
        save_report(path, report)

    if amounts[paid] != amounts[unpaid]:
        raise ExperimentError("两张测试订单的待收款金额不一致。")
    paid_collection = orders[paid]["payment_collection_id"]
    paid_order_id = orders[paid]["order_id"]
    request(session, "POST", f"/admin/payment-collections/{paid_collection}/mark-as-paid", json={
        "order_id": paid_order_id, "provider_id": "pp_system_default",
    })

    unpaid_order_id = orders[unpaid]["order_id"]
    for order_id, label, status, payment_status in (
        (paid_order_id, paid, "pending", "captured"),
        (unpaid_order_id, unpaid, "pending", "not_paid"),
        (unpaid_order_id, "重复取消", "canceled", None),
    ):
        case = run_case(session, order_id, label, status, payment_status)
        report["cases"].append(case)
        save_report(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    project = Path.cwd()
    report_path = None
    report = {"orders": {}, "cases": []}
    try:
        template_id = load_template_order_id(project)
        with requests.Session() as session:
            session.trust_env = False
            request(session, "GET", "/health")
            email = input("本地 Medusa 管理员邮箱：").strip()
            password = getpass("本地 Medusa 管理员密码：")
            login = request(session, "POST", "/auth/user/emailpass", json={
                "email": email, "password": password,
            })
            session.headers["Authorization"] = f"Bearer {login.json()['token']}"

            started = datetime.now().astimezone()
            run_id = f"{started:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
            run_dir = project / "runs" / run_id
            run_dir.mkdir(parents=True)
            report_path = run_dir / "report.json"
            report.update({"template_order_id": template_id, "started_at": started.isoformat()})
            save_report(report_path, report)
            run_experiment(session, template_id, report_path, report)
    except (ExperimentError, OSError, ValueError, KeyError, TypeError, InvalidOperation) as error:
        message = f"实验中止。{error}"
        print(message, file=sys.stderr)
        if report_path:
            report["error"] = str(error)
            try:
                save_report(report_path, report)
                print(f"已记录完成的步骤  {report_path}")
            except OSError as write_error:
                print(f"无法写入最新的实验报告。{write_error}", file=sys.stderr)
        return 2

    passed = sum(not case["differences"] for case in report["cases"])
    print(f"结果  {passed}/{len(report['cases'])} 个场景一致")
    print(f"报告  {report_path}")
    return 0 if passed == len(report["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
