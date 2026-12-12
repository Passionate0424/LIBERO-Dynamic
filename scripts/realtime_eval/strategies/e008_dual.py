from collections import deque
from time import perf_counter

import numpy as np

from ..control import ActionChunkPacket, PolicyController
from .e006 import E006Controller


class E008DualController(PolicyController):
    """E008 阶段 2/3 双环控制器：20 Hz 单步快修、飞行等待期锁夹爪与显式相位/闭爪计数透传。"""

    name = "e008_dual"

    def __init__(self, policy, language, control_freq, latency_sampler):
        if control_freq != 20 or latency_sampler.source != "fixed" or latency_sampler.fixed_seconds != 0.2:
            raise ValueError("E008 双环需要 20 Hz 与 200 ms 固定注入延迟。")
        if policy.server_metadata.get("policy") != self.name:
            raise ValueError("评测服务没有声明 E008 双环。")
        self.policy = policy
        self.language = language

    def reset(self):
        self.policy.client.infer({"reset": True})
        self.pending = None
        self.locked = deque()
        self.slow_ms = []
        self.slow_requests = []
        self.fast_ms = []
        self.close_pose_changes = []
        self.checkpoints = []
        self.started = False
        self.steady_steps = 0
        self.steady_underflow = 0
        self.chunk_offset = 0
        self.closed_streak = 0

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
        last = queued[-1] if len(queued) else E008DualController.current_action(actions)
        return np.concatenate((queued.reshape(-1, actions.action_dim), np.repeat(last[None], 4 - len(queued), axis=0)))

    def tick(self, packet, actions):
        step = packet.step_idx
        ready = []
        if self.pending is not None and self.pending.available_step_idx == step:
            chunk = self.pending
            self.pending = None
            actions.replace_with_delay_aware_merge(chunk, drop_prefix=0)
            self.chunk_offset = 0
            ready.append(chunk)

        main = np.ascontiguousarray(packet.obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(packet.obs["robot0_eye_in_hand_image"][::-1, ::-1])
        started = perf_counter()
        response = self.policy.client.infer({
            "step": step,
            "main": main,
            "wrist": wrist,
            "state": E006Controller._state(packet.obs),
            "prompt": self.language,
            "queue_len": actions.queue_len,
            "can_start": self.pending is None,
            "committed": self.prefix(actions),
            "chunk_offset": min(self.chunk_offset, 11),
            "closed_streak": self.closed_streak,
        })
        elapsed = perf_counter() - started

        if response["fast_ms"] is not None:
            if not self.fast_ms:
                print("[e009-ready] first live fast action response", flush=True)
            self.fast_ms.append(float(response["fast_ms"]))
        if response["score"] is not None:
            cp = dict(
                step=step,
                score=response["score"],
                score_wrist=response.get("score_wrist"),
                slip_prob=response.get("slip_prob"),
                main_gated=bool(response.get("main_gated", False)),
                slip_gated=bool(response.get("slip_gated", False)),
                gated=bool(response["gated"]),
                safety=bool(response["safety"]),
                closed_streak=int(response.get("closed_streak", self.closed_streak)),
                submitted="actions" in response,
            )
            if "slip_features" in response:
                cp["slip_features"] = response["slip_features"]
            self.checkpoints.append(cp)

        if "actions" in response:
            if self.pending is not None or self.locked or step % 4:
                raise RuntimeError(f"控制步 {step} 的慢环请求与已锁定前缀冲突。")
            prefix = response["committed"]
            predicted = response["actions"]
            if not np.isfinite(prefix).all() or not np.isfinite(predicted).all():
                raise RuntimeError(f"控制步 {step} 的慢环或快修动作包含非有限值。")
            self.locked.extend(prefix)
            if actions.queue_len and response["fast_action"] is not None:
                actions.replace_front_actions(response["fast_action"][None])
            self.slow_ms.append(float(response["slow_ms"]))
            self.slow_requests.append(step)
            self.pending = ActionChunkPacket(
                packet.episode_id,
                len(self.slow_ms),
                step,
                step,
                step + 4,
                elapsed,
                predicted[4:],
                self.name,
                metadata={"dropped_prefix": 4, "slow_ms": self.slow_ms[-1]},
            )
        elif response["fast_action"] is not None:
            if not np.isfinite(response["fast_action"]).all():
                raise RuntimeError(f"控制步 {step} 的快修动作包含非有限值。")
            actions.replace_front_actions(response["fast_action"][None])

        actual = self.current_action(actions)
        change = response.get("close_pose")
        if change is not None:
            if (change["step"] != step or change["prior_closed"] != self.closed_streak
                    or actual[-1] != change["actual_grip"] or not np.array_equal(actual[:3], response["fast_action"][:3])):
                raise RuntimeError(f"控制步 {step} 的闭爪位置修正未进入实际执行队列。")
            self.close_pose_changes.append(change)
        if self.locked:
            expected_locked = self.locked.popleft()
            if actual[-1] != expected_locked[-1]:
                raise RuntimeError(f"控制步 {step} 飞行等待期夹爪符号偏离在途锁定值：{actual[-1]} vs {expected_locked[-1]}。")

        if actual[-1] > 0.5:
            self.closed_streak += 1
        else:
            self.closed_streak = 0

        if actions.queue_len:
            self.started = True
        if self.started:
            self.steady_steps += 1
            self.steady_underflow += not actions.queue_len
            self.chunk_offset += 1
        return ready

    def summary(self):
        return dict(
            controller=self.name,
            mode=self.policy.server_metadata["mode"],
            policy_requests=len(self.slow_ms),
            slow_ms=self.slow_ms,
            fast_ms=self.fast_ms,
            delay_steps=4,
            steady_steps=self.steady_steps,
            steady_underflow=self.steady_underflow,
            checkpoints=self.checkpoints,
            slow_request_steps=self.slow_requests,
            close_pose_changes=self.close_pose_changes,
        )
