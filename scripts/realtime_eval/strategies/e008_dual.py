import json
import math
import os
from collections import deque
from pathlib import Path
from time import perf_counter, time

import numpy as np

from ..control import ActionChunkPacket, PolicyController
from .e006 import E006Controller


def _write_first_infer_marker(payload: dict) -> None:
    raw = os.environ.get("E019_PREF_FIRST_INFER_MARKER", "")
    if not raw:
        return
    marker_path = Path(raw)
    if marker_path.exists():
        return
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = marker_path.with_name(f".{marker_path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, marker_path)


class E008DualController(PolicyController):
    """E008 阶段 2/3 双环控制器：20 Hz 单步快修、飞行等待期锁夹爪与显式相位/闭爪计数透传。"""

    name = "e008_dual"

    def __init__(self, policy, language, control_freq, latency_sampler):
        if control_freq != 20:
            raise ValueError("E008 双环需要 20 Hz 控制频率。")
        if latency_sampler.source == "fixed":
            if latency_sampler.fixed_seconds not in (0.0, 0.1, 0.2, 0.3):
                raise ValueError(f"E008 双环固定延迟仅支持 (0.0, 0.1, 0.2, 0.3) s，收到：{latency_sampler.fixed_seconds}")
            self.delay_steps = int(round(control_freq * latency_sampler.fixed_seconds))
        elif latency_sampler.source == "measured_wallclock":
            self.delay_steps = None
        else:
            raise ValueError(f"E008 双环不支持的延迟模式：{latency_sampler.source}")
        if policy.server_metadata.get("policy") != self.name:
            raise ValueError("评测服务没有声明 E008 双环。")
        self.policy = policy
        self.language = language
        self.control_freq = int(control_freq)
        self.latency_source = str(latency_sampler.source)

    def reset(self):
        self.policy.client.infer({"reset": True})
        self.pending = None
        self.locked = deque()
        self.slow_ms = []
        self.slow_requests = []
        self.fast_ms = []
        self.wallclock_ms = []
        self.delay_steps_hist = []
        self.raw_delay_steps_hist = []
        self.overdue_steps_hist = []
        self.expired_chunks = 0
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
        self.wallclock_ms.append(float(elapsed * 1000.0))

        if os.environ.get("E019_PREF_FIRST_INFER_MARKER"):
            fast_action = response.get("fast_action")
            if response.get("fast_ms") is not None and fast_action is not None:
                fast_arr = np.asarray(fast_action, dtype=np.float32)
                if fast_arr.size and bool(np.isfinite(fast_arr).all()):
                    _write_first_infer_marker({
                        "step": int(step),
                        "fast_ms": float(response["fast_ms"]),
                        "fast_action_shape": list(fast_arr.shape),
                        "fast_action_max_abs": float(np.max(np.abs(fast_arr))),
                        "disable_pose_gate": bool(response.get("disable_pose_gate", False)),
                        "g_pose": float(response.get("g_pose", 0.0)),
                        "response_keys": sorted(str(k) for k in response.keys()),
                        "wall_time_unix": float(time()),
                    })

        if response["fast_ms"] is not None:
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
            if self.delay_steps is not None:
                raw_d = int(self.delay_steps)
            else:
                raw_d = max(1, int(math.ceil(elapsed * self.control_freq)))
            overdue = max(0, raw_d - len(predicted))
            self.raw_delay_steps_hist.append(raw_d)
            self.overdue_steps_hist.append(overdue)
            if raw_d >= len(predicted):
                # 真实延迟已超过动作块长度：不静默截断伪造未来动作，按过期块丢弃并锁定可用前缀
                self.expired_chunks += 1
                self.delay_steps_hist.append(raw_d)
                if len(prefix) > 0:
                    self.locked.extend(prefix[: min(raw_d, len(prefix))])
                if actions.queue_len and response["fast_action"] is not None:
                    actions.replace_front_actions(response["fast_action"][None])
                self.slow_ms.append(float(response["slow_ms"]))
                self.slow_requests.append(step)
            else:
                d_eff = raw_d
                self.delay_steps_hist.append(d_eff)
                if d_eff > 0 and len(prefix) > 0:
                    self.locked.extend(prefix[: min(d_eff, len(prefix))])
                if actions.queue_len and response["fast_action"] is not None:
                    actions.replace_front_actions(response["fast_action"][None])
                self.slow_ms.append(float(response["slow_ms"]))
                self.slow_requests.append(step)
                chunk = ActionChunkPacket(
                    packet.episode_id,
                    len(self.slow_ms),
                    step,
                    step,
                    step + d_eff,
                    elapsed,
                    predicted[d_eff:],
                    self.name,
                    metadata={"dropped_prefix": d_eff, "raw_delay_steps": raw_d, "slow_ms": self.slow_ms[-1]},
                )
                if d_eff == 0:
                    actions.replace_with_delay_aware_merge(chunk, drop_prefix=0)
                    self.chunk_offset = 0
                    ready.append(chunk)
                else:
                    self.pending = chunk
        elif response["fast_action"] is not None:
            if not np.isfinite(response["fast_action"]).all():
                raise RuntimeError(f"控制步 {step} 的快修动作包含非有限值。")
            actions.replace_front_actions(response["fast_action"][None])

        actual = self.current_action(actions)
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
            wallclock_ms=self.wallclock_ms,
            delay_steps=self.delay_steps if self.delay_steps is not None else (
                float(np.mean(self.delay_steps_hist)) if self.delay_steps_hist else 0.0
            ),
            delay_steps_hist=self.delay_steps_hist,
            raw_delay_steps_hist=self.raw_delay_steps_hist,
            overdue_steps_hist=self.overdue_steps_hist,
            expired_chunks=int(self.expired_chunks),
            latency_source=self.latency_source,
            steady_steps=self.steady_steps,
            steady_underflow=self.steady_underflow,
            checkpoints=self.checkpoints,
            slow_request_steps=self.slow_requests,
        )
