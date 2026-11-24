from collections import deque
from time import perf_counter

import numpy as np

from ..control import ActionChunkPacket, PolicyController
from .e006 import E006Controller


class E006DualController(PolicyController):
    """按 20 Hz 发送实拍观测，执行快修和固定 4 步慢环交付。"""

    name = "e006_dual"

    def __init__(self, policy, language, control_freq, latency_sampler):
        if control_freq != 20 or latency_sampler.source != "fixed" or latency_sampler.fixed_seconds != 0.2:
            raise ValueError("E006 双环需要 20 Hz 与 200 ms 固定注入延迟。")
        if policy.server_metadata.get("policy") != self.name:
            raise ValueError("评测服务没有声明 E006 双环。")
        self.policy = policy
        self.language = language

    def reset(self):
        self.policy.client.infer({"reset": True})
        self.pending = None
        self.locked = deque()
        self.slow_ms = []
        self.slow_requests = []
        self.fast_ms = []
        self.checkpoints = []
        self.started = False
        self.steady_steps = 0
        self.steady_underflow = 0

    @staticmethod
    def current_action(actions):
        if actions.queue_len:
            return actions.snapshot_actions()[0]
        return actions.last_action if actions.empty_action == "hold" else actions.zero_action

    @staticmethod
    def prefix(actions):
        queued = actions.snapshot_actions()[:4]
        if not len(queued) and not actions.executed_queue_actions:
            return np.empty((0, actions.action_dim), dtype=np.float32)
        last = queued[-1] if len(queued) else E006DualController.current_action(actions)
        return np.concatenate((queued.reshape(-1, actions.action_dim), np.repeat(last[None], 4 - len(queued), axis=0)))

    def tick(self, packet, actions):
        step = packet.step_idx
        ready = []
        if self.pending is not None and self.pending.available_step_idx == step:
            chunk = self.pending
            self.pending = None
            actions.replace_with_delay_aware_merge(chunk, drop_prefix=0)
            ready.append(chunk)

        main = np.ascontiguousarray(packet.obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(packet.obs["robot0_eye_in_hand_image"][::-1, ::-1])
        started = perf_counter()
        response = self.policy.client.infer({
            "step": step, "main": main, "wrist": wrist, "state": E006Controller._state(packet.obs),
            "prompt": self.language, "queue_len": actions.queue_len, "can_start": self.pending is None,
            "committed": self.prefix(actions),
        })
        elapsed = perf_counter() - started
        if response["fast_ms"] is not None:
            self.fast_ms.append(float(response["fast_ms"]))
        if response["score"] is not None:
            self.checkpoints.append(dict(step=step, score=response["score"], gated=response["gated"],
                                         safety=response["safety"], submitted="actions" in response))
        if "actions" in response:
            if self.pending is not None or self.locked or step % 4:
                raise RuntimeError(f"控制步 {step} 的慢环请求与已锁定前缀冲突。")
            prefix = response["committed"]
            predicted = response["actions"]
            if not np.isfinite(prefix).all() or not np.isfinite(predicted).all():
                raise RuntimeError(f"控制步 {step} 的慢环或快修动作包含非有限值。")
            self.locked.extend(prefix)
            actions.replace_front_actions(prefix[:actions.queue_len])
            self.slow_ms.append(float(response["slow_ms"]))
            self.slow_requests.append(step)
            self.pending = ActionChunkPacket(
                packet.episode_id, len(self.slow_ms), step, step, step + 4, elapsed, predicted[4:], self.name,
                metadata={"dropped_prefix": 4, "slow_ms": self.slow_ms[-1]},
            )
        elif response["fast_action"] is not None:
            if not np.isfinite(response["fast_action"]).all():
                raise RuntimeError(f"控制步 {step} 的快修动作包含非有限值。")
            actions.replace_front_actions(response["fast_action"][None])

        if self.locked and not np.array_equal(self.current_action(actions), self.locked.popleft()):
            raise RuntimeError(f"控制步 {step} 的快修动作与慢环锁定前缀不一致。")
        if actions.queue_len:
            self.started = True
        if self.started:
            self.steady_steps += 1
            self.steady_underflow += not actions.queue_len
        return ready

    def summary(self):
        return dict(controller=self.name, mode=self.policy.server_metadata["mode"], policy_requests=len(self.slow_ms),
                    slow_ms=self.slow_ms, fast_ms=self.fast_ms, delay_steps=4, steady_steps=self.steady_steps,
                    steady_underflow=self.steady_underflow, checkpoints=self.checkpoints, slow_request_steps=self.slow_requests)
