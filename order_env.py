import json
import sys
from pathlib import Path


class OrderEnv:
    def reset(self, initial):
        self.state = initial.copy()

    def cancel(self):
        if self.state["status"] == "canceled":
            return False

        self.state["status"] = "canceled"
        if self.state["payment_status"] == "captured":
            self.state["payment_status"] = "refunded"
            self.state["refund_count"] += 1
        elif self.state["payment_status"] == "not_paid":
            self.state["payment_status"] = "canceled"
        return True

    def read(self):
        return self.state.copy()

    def step(self, action):
        action_ok = action == "cancel" and self.cancel()
        return {"action_ok": action_ok, "observation": self.read()}


def main():
    trace_path = Path(__file__).with_name("reference.json")
    if len(sys.argv) > 1:
        trace_path = Path(sys.argv[1])
    trace = json.loads(trace_path.read_text(encoding="utf-8-sig"))

    env = OrderEnv()
    env.reset(trace["before"])

    goal = trace["after"]
    before = env.read()
    feedback = env.step("cancel")
    simulated = feedback["observation"]
    done = simulated == goal
    reward = int(done and before != goal)
    print(f"动作接受={feedback['action_ok']} 任务成功={done} 奖励={reward}")

    for field in ("status", "payment_status", "fulfillment_status", "refund_count"):
        expected = goal[field]
        actual = simulated[field]
        result = "一致" if expected == actual else "有差异"
        print(f"{field}  真实={expected}  虚拟={actual}  {result}")


if __name__ == "__main__":
    main()
