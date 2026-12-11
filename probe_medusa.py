import argparse
import json
from getpass import getpass
from pathlib import Path

import requests

parser = argparse.ArgumentParser(description="记录本机 Medusa 测试订单的取消行为。")
parser.add_argument("--repeat", action="store_true", help="再次取消已取消的测试订单。")
args = parser.parse_args()

base_url = "http://localhost:9000"
order_id = input("粘贴测试订单的 order_ 开头的 ID：").strip()
email = input("本地 Medusa 管理员邮箱：").strip()
password = getpass("本地 Medusa 管理员密码：")

session = requests.Session()
login = session.post(
    f"{base_url}/auth/user/emailpass",
    json={"email": email, "password": password},
    timeout=15,
)
login.raise_for_status()
session.headers["Authorization"] = f"Bearer {login.json()['token']}"
order_url = f"{base_url}/admin/orders/{order_id}"


def read_order():
    response = session.get(order_url, timeout=15)
    response.raise_for_status()
    order = response.json()["order"]
    payments = [
        payment
        for collection in order["payment_collections"]
        for payment in (collection.get("payments") or [])
    ]
    return {
        "status": order["status"],
        "payment_status": order["payment_status"],
        "fulfillment_status": order["fulfillment_status"],
        "refund_count": sum(len(p.get("refunds") or []) for p in payments),
    }


before = read_order()
print("取消前", before)
if args.repeat:
    if before["status"] != "canceled":
        raise SystemExit("重复取消实验请选择一张已经取消的测试订单。")
elif (
    before["status"] in {"canceled", "completed"}
    or before["fulfillment_status"] != "not_fulfilled"
    or before["refund_count"] != 0
):
    raise SystemExit("请换一张新的、未履约且未退款的测试订单。")

response = session.post(f"{order_url}/cancel", timeout=15)
if not args.repeat:
    response.raise_for_status()

action_ok = 200 <= response.status_code < 300
print("HTTP 状态码", response.status_code)
if not action_ok:
    print("接口响应", response.text)

after = read_order()
print("取消后", after)

trace = {
    "order_id": order_id,
    "before": before,
    "after": after,
    "http_status": response.status_code,
    "action_ok": action_ok,
}
output = Path("reference_repeat.json" if args.repeat else "reference.json")
output.write_text(
    json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8"
)
