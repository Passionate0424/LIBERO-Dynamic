from collections import defaultdict, deque
from time import perf_counter

import numpy as np

from eval_dynamic_libero_style import _quat2axisangle

from ..control import ActionChunkPacket, PolicyController


class E006Controller(PolicyController):
    """按控制步交付慢环动作，并保留已提交动作的执行顺序。"""

    name = "e006"

    def __init__(self, policy, language, control_freq, latency_sampler):
        if control_freq != 20 or latency_sampler.source != "fixed" or latency_sampler.fixed_seconds not in (0.0, 0.2, 0.3):
            raise ValueError("E006 需要 20 Hz、0 ms、200 ms 或 300 ms 固定注入延迟。")
        if policy.server_metadata.get("policy") != "e006_slow":
            raise ValueError("评测服务没有声明 E006 慢环。")
        self.policy = policy
        self.language = language
        self.delay = int(round(control_freq * latency_sampler.fixed_seconds))

    def reset(self):
        self.policy.client.infer({"reset": True})
        self.frames = []
        self.pending = deque()
        self.locked = {}
        self.future = defaultdict(list)
        self.proprio = {}
        self.latencies = []
        self.slow_ms = []
        self.latent_mse = []
        self.proprio_mae = []
        self.steady_steps = 0
        self.steady_underflow = 0
        self.started = False
        self.checked_actions = 0
        self.startup_prefix_len = None

    @staticmethod
    def _state(obs):
        return np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"].copy()),
                               obs["robot0_gripper_qpos"])).astype(np.float32)

    def _lock_prefix(self, step, actions):
        if not self.delay:
            return np.empty((0, actions.action_dim), dtype=np.float32)
        queued = actions.snapshot_actions()
        current = actions.last_action if actions.empty_action == "hold" and actions.executed_queue_actions else None
        committed = []
        for offset in range(self.delay):
            time = step + offset
            candidate = queued[offset] if offset < len(queued) else current
            # 结果已由策略计算，按注入延迟等到指定控制步才入执行队列。
            for packet in self.pending:
                index = time - packet.available_step_idx
                if 0 <= index < len(packet.actions):
                    candidate = packet.actions[index]
            if candidate is None or candidate[-1] not in (-1, 1):
                break
            current = self.locked.setdefault(time, candidate.copy())
            committed.append(current)
        return np.asarray(committed, dtype=np.float32).reshape(-1, actions.action_dim)

    def _send(self, packet, actions, state):
        step = packet.step_idx
        main, wrist = zip(*self.frames, strict=True)
        started = perf_counter()
        committed = self._lock_prefix(step, actions)
        if self.startup_prefix_len is None:
            self.startup_prefix_len = len(committed)
        response = self.policy.client.infer({
            "prompt": self.language, "first_frame": step + 1 - len(self.frames),
            "main": np.stack(main), "wrist": np.stack(wrist), "state": state,
            "committed": committed,
        })
        elapsed = perf_counter() - started
        self.frames.clear()
        action = response["actions"]
        if action.shape != (16, actions.action_dim) or not np.isfinite(action).all():
            raise RuntimeError("E006 服务未返回完整的 16 步有限动作。")
        self.latencies.append(elapsed)
        self.slow_ms.append(float(response["slow_ms"]))
        live = response["live_main"][..., :13]
        for predicted in self.future.pop(step, []):
            self.latent_mse.append(float(np.square(live - predicted).mean()))
        for slot, horizon in enumerate((4, 8, 12, 16)):
            self.future[step + horizon].append(response["future_main"][:, slot, :, :13])
        available = step + self.delay
        if self.policy.server_metadata["group"] != "A0":
            self.proprio[available] = response["proprio_prediction"]
        self.pending.append(ActionChunkPacket(
            packet.episode_id, len(self.latencies), step, step, available, elapsed, action[self.delay:], self.name,
            metadata={"dropped_prefix": self.delay, "slow_ms": self.slow_ms[-1]},
        ))

    def tick(self, packet, actions):
        step = packet.step_idx
        self.frames.append(tuple(np.ascontiguousarray(packet.obs[key][::-1, ::-1]) for key in
                                 ("agentview_image", "robot0_eye_in_hand_image")))
        state = self._state(packet.obs)
        if step in self.proprio:
            self.proprio_mae.append(np.abs(self.proprio.pop(step) - state).tolist())
        ready = []
        while self.pending and self.pending[0].available_step_idx == step:
            chunk = self.pending.popleft()
            actions.replace_with_delay_aware_merge(chunk, drop_prefix=0)
            ready.append(chunk)
        if step and step % 4 == 0:
            self._send(packet, actions, state)
            if not self.delay:
                chunk = self.pending.popleft()
                actions.replace_with_delay_aware_merge(chunk, drop_prefix=0)
                ready.append(chunk)

        if actions.queue_len:
            self.started = True
        if self.started:
            self.steady_steps += 1
            self.steady_underflow += not actions.queue_len
        expected = self.locked.pop(step, None)
        if expected is not None:
            if actions.queue_len:
                actual = actions.snapshot_actions()[0]
            else:
                actual = actions.last_action if actions.empty_action == "hold" else actions.zero_action
            if not np.array_equal(actual, expected):
                raise RuntimeError(f"控制步 {step} 的待执行动作与已锁定动作不一致。")
            self.checked_actions += 1
        return ready

    def summary(self):
        return {"controller": self.name, "policy_requests": len(self.latencies), "latency_s": self.latencies,
                "slow_ms": self.slow_ms, "delay_steps": self.delay, "steady_steps": self.steady_steps,
                "steady_underflow": self.steady_underflow, "checked_actions": self.checked_actions,
                "latent_mse": self.latent_mse, "proprio_mae": self.proprio_mae,
                "startup_prefix_len": self.startup_prefix_len}
