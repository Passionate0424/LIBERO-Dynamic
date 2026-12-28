"""Time-axis progressive proprioceptive conditioning controller.

The controller freezes a capture step on every fourth control step, records the
actually committed queue prefix as d, sends the full executed action history to
the slow policy, and installs the returned chunk after a single [k:16] slice
where k = max(d, j). It never reads an undelivered pending chunk when forming a
condition, and it always replaces the executable queue with drop_prefix=0.
"""

from __future__ import annotations

import os
from collections import defaultdict, deque
from time import perf_counter

import numpy as np

from eval_dynamic_libero_style import _quat2axisangle

from ..control import ActionChunkPacket, PolicyController


MAX_D = 6
D_LEVELS = (0, 2, 4, 6)
ARCHITECTURE_NAME = "fixed_capture_time_axis_progressive_proprio_conditioning"
CONDITION_GROUPS = ("C", "V", "P")


def _quantize_d(queue_len):
    n = min(MAX_D, int(queue_len))
    d = 0
    for level in D_LEVELS:
        if level <= n:
            d = level
    return d


def _stats(values):
    if not values:
        return None, None
    arr = np.asarray(values, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


class E026TimeAxisController(PolicyController):
    name = "e026_timeaxis"

    def __init__(self, policy, language, control_freq, latency_sampler):
        if int(control_freq) != 20:
            raise ValueError("E026 time-axis controller requires 20 Hz control.")
        if latency_sampler.source != "fixed" or abs(float(latency_sampler.fixed_seconds) - 0.2) > 1e-9:
            raise ValueError("E026 time-axis controller requires a fixed 0.2 s injected latency.")
        meta = getattr(policy, "server_metadata", None)
        if not isinstance(meta, dict):
            raise ValueError("time-axis policy service did not expose server metadata.")
        if meta.get("policy") != "timeaxis_slow":
            raise ValueError("time-axis policy service did not declare policy=timeaxis_slow.")
        if meta.get("architecture_name") != ARCHITECTURE_NAME:
            raise ValueError("time-axis policy service architecture name mismatch.")
        group = str(meta.get("condition_group"))
        if group not in CONDITION_GROUPS:
            raise ValueError(f"unsupported time-axis condition group: {group!r}")
        expected_group = os.environ.get("E026_EXPECTED_CONDITION_GROUP")
        if expected_group and group != expected_group:
            raise ValueError(f"condition group mismatch: service={group} expected={expected_group}")
        if int(meta.get("action_steps", -1)) != 1:
            raise ValueError("time-axis policy service must assert action_steps == 1.")
        for key in ("handoff_eligible", "opening_probe_passed", "start_at_step0", "reset_verified"):
            if meta.get(key) is not True:
                raise ValueError(f"time-axis policy service metadata requires {key}=True, got {meta.get(key)!r}")
        if int(meta.get("max_d", -1)) != MAX_D or list(meta.get("d_levels", [])) != list(D_LEVELS):
            raise ValueError("time-axis policy service d contract mismatch.")
        if int(meta.get("dual_path_threshold", -1)) != 4:
            raise ValueError("time-axis policy service dual-path threshold must be 4.")
        contract = meta.get("timeaxis_contract")
        if not isinstance(contract, dict):
            raise ValueError("time-axis policy service omitted timeaxis_contract.")
        expected_contract = {
            "max_d": MAX_D,
            "d_levels": list(D_LEVELS),
            "dual_path_threshold": 4,
            "action_steps_assert": 1,
            "condition_group": group,
        }
        for key, value in expected_contract.items():
            if contract.get(key) != value:
                raise ValueError(f"timeaxis_contract mismatch on {key}: {contract.get(key)!r} != {value!r}")

        self.policy = policy
        self.language = language
        self.control_freq = int(control_freq)
        self.delay = int(round(float(control_freq) * float(latency_sampler.fixed_seconds)))
        if self.delay != 4:
            raise ValueError(f"fixed 200 ms latency at 20 Hz must map to j=4, got {self.delay}")
        self.condition_group = group
        self.server_metadata = dict(meta)
        self._reset_episode_state()

    def _reset_episode_state(self):
        self.frames = []
        self.states = []
        self.pending = deque()
        self.locked = {}
        self.future = defaultdict(list)
        self.future_canvas = defaultdict(list)
        self.latencies = []
        self.slow_ms = []
        self._request_by_chunk = {}
        self.latent_mse = []
        self.video_view_slot_sum = {"main": defaultdict(float), "wrist": defaultdict(float)}
        self.video_view_slot_count = {"main": defaultdict(int), "wrist": defaultdict(int)}
        self.requests = []
        self.request_d_counts = defaultdict(int)
        self.request_j_counts = defaultdict(int)
        self.request_dj_joint = defaultdict(int)
        self.request_count = 0
        self.skipped_inflight = 0
        self.expired_discarded = 0
        self.delivered_count = 0
        self.delivered_heads_checked = 0
        self.early_wait_requests = 0
        self.late_requests = 0
        self.dual_path_requests = 0
        self.steady_steps = 0
        self.steady_underflow = 0
        self.started = False
        self.checked_actions = 0
        self.ticks = 0
        self.startup_prefix_len = None
        self.first_request = None

    def reset(self):
        self.policy.client.infer({"reset": True})
        self._reset_episode_state()

    @staticmethod
    def _state(obs):
        return np.concatenate((
            np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
            _quat2axisangle(np.asarray(obs["robot0_eef_quat"], dtype=np.float32).copy()),
            np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
        )).astype(np.float32)

    @staticmethod
    def _check_env_block(block, rows, action_dim, *, allow_zero_gripper):
        arr = np.asarray(block, dtype=np.float32)
        if arr.size == 0:
            arr = arr.reshape(0, action_dim)
        if arr.ndim != 2 or arr.shape != (int(rows), int(action_dim)):
            raise RuntimeError(f"environment action block has shape {arr.shape}, expected ({rows}, {action_dim}).")
        if not np.isfinite(arr).all():
            raise RuntimeError("environment action block contains non-finite values.")
        if rows and (np.any(arr[:, :6] < -1.0 - 1e-6) or np.any(arr[:, :6] > 1.0 + 1e-6)):
            raise RuntimeError("environment action translation/rotation command outside [-1, 1].")
        if rows:
            gripper = arr[:, 6]
            if allow_zero_gripper:
                if not np.all(np.isin(gripper, (-1.0, 0.0, 1.0))):
                    raise RuntimeError("executed_actions gripper must be +1/-1 (or 0 for zero hold).")
            elif not np.all(np.isin(gripper, (-1.0, 1.0))):
                raise RuntimeError("locked_actions gripper must be +1/-1.")
        return arr

    def _committed_prefix(self, actions):
        queued = actions.snapshot_actions()
        d = _quantize_d(len(queued))
        if d == 0:
            return 0, np.empty((0, actions.action_dim), dtype=np.float32)
        locked = self._check_env_block(queued[:d].copy(), d, actions.action_dim, allow_zero_gripper=False)
        return d, locked

    def _send(self, packet, actions, state):
        step = int(packet.step_idx)
        main, wrist = zip(*self.frames, strict=True)
        first_frame = step + 1 - len(self.frames)
        expected_offsets = [f - first_frame for f in range(first_frame, step + 1) if f % 4 == 0]
        slot_states = np.stack([self.states[off] for off in expected_offsets]).astype(np.float32,
                                                                                    copy=False)
        d, locked = self._committed_prefix(actions)
        for offset in range(d):
            lock_step = step + offset
            if lock_step in self.locked:
                raise RuntimeError(f"control step {lock_step} already has a locked prefix.")
            self.locked[lock_step] = locked[offset].copy()
        j = self.delay
        k = max(d, j)
        if k >= 16:
            self.expired_discarded += 1
            self.requests.append({
                "request_step": step, "capture_step": step, "d": d, "j": j, "k": k,
                "status": "expired_before_send", "delivered": False, "expired": True,
            })
            self.frames.clear()
            self.states.clear()
            return
        executed = actions.snapshot_executed_actions()
        if len(executed) != step:
            raise RuntimeError(f"executed action history length {len(executed)} != capture step {step}.")
        executed = self._check_env_block(executed.copy(), step, actions.action_dim, allow_zero_gripper=True)
        request = {
            "prompt": self.language,
            "first_frame": int(first_frame),
            "main": np.stack(main),
            "wrist": np.stack(wrist),
            "state": np.asarray(state, dtype=np.float32).copy(),
            "slot_states": slot_states,
            "d": int(d),
            "locked_actions": locked,
            "executed_actions": executed,
        }
        started = perf_counter()
        response = self.policy.client.infer(request)
        elapsed = perf_counter() - started
        action = np.asarray(response["actions"], dtype=np.float32)
        raw_action = np.asarray(response["raw_actions"], dtype=np.float32)
        if action.shape != (16, actions.action_dim) or not np.isfinite(action).all():
            raise RuntimeError("time-axis service did not return finite 16-step environment actions.")
        if raw_action.shape != (16, actions.action_dim) or not np.isfinite(raw_action).all():
            raise RuntimeError("time-axis service did not return finite 16-step raw actions.")
        if not np.all(np.isin(action[:, 6], (-1.0, 1.0))):
            raise RuntimeError("time-axis service actions must have binarized gripper +/-1.")
        if np.any(action[:, :6] < -1.0) or np.any(action[:, :6] > 1.0):
            raise RuntimeError("time-axis service actions exceed [-1, 1].")
        condition = response.get("condition")
        if not isinstance(condition, dict):
            raise RuntimeError("time-axis service response omitted condition metadata.")
        self._validate_condition(condition, step, d)
        self.latencies.append(float(elapsed))
        self.slow_ms.append(float(response["slow_ms"]))

        slot_steps = response.get("slot_steps")
        slot_canvases = response.get("slot_canvases")
        if slot_steps is None or slot_canvases is None:
            live_canvas = np.asarray(response["live_canvas"], dtype=np.float32)
            if live_canvas.ndim != 3 or live_canvas.shape[-1] != 28:
                raise RuntimeError(f"live_canvas shape {live_canvas.shape} does not match two-view latent layout.")
            available_slots = [(step, live_canvas)]
        else:
            if len(slot_steps) != len(slot_canvases):
                raise RuntimeError("slot_steps and slot_canvases length mismatch.")
            available_slots = []
            for slot_step, canvas_raw in zip(slot_steps, slot_canvases, strict=True):
                slot_canvas = np.asarray(canvas_raw, dtype=np.float32)
                if slot_canvas.ndim != 3 or slot_canvas.shape[-1] != 28:
                    raise RuntimeError(
                        f"slot_canvas shape {slot_canvas.shape} does not match two-view latent layout."
                    )
                available_slots.append((int(slot_step), slot_canvas))
        for live_step, live_canvas in available_slots:
            live_main = live_canvas[:, :, :13]
            for predicted in self.future.pop(live_step, []):
                if predicted.shape != live_main.shape:
                    raise RuntimeError(
                        f"latent prediction shape mismatch at step {live_step}: "
                        f"{predicted.shape} vs {live_main.shape}"
                    )
                self.latent_mse.append(float(np.square(live_main - predicted).mean()))
            for slot_idx, pred_main, pred_wrist in self.future_canvas.pop(live_step, []):
                actual_main = live_canvas[:, :, :14]
                actual_wrist = live_canvas[:, :, 14:]
                if pred_main.shape != actual_main.shape or pred_wrist.shape != actual_wrist.shape:
                    raise RuntimeError(
                        f"future_canvas view shape mismatch at step {live_step}: "
                        f"{pred_main.shape}/{pred_wrist.shape} vs {actual_main.shape}/{actual_wrist.shape}"
                    )
                for view, pred, actual in (
                    ("main", pred_main, actual_main),
                    ("wrist", pred_wrist, actual_wrist),
                ):
                    mse = float(np.square(pred - actual).mean())
                    self.video_view_slot_sum[view][slot_idx] += mse
                    self.video_view_slot_count[view][slot_idx] += 1

        future_canvas = np.asarray(response["future_canvas"], dtype=np.float32)
        future_main = np.asarray(response["future_main"], dtype=np.float32)
        if future_canvas.ndim != 4 or future_canvas.shape[1] != 4 or future_canvas.shape[-1] != 28:
            raise RuntimeError(f"future_canvas shape {future_canvas.shape} invalid.")
        if future_main.ndim != 4 or future_main.shape[1] != 4:
            raise RuntimeError(f"future_main shape {future_main.shape} invalid.")
        for slot_idx, horizon in enumerate((4, 8, 12, 16)):
            target = step + horizon
            self.future[target].append(future_main[:, slot_idx, :, :13].astype(np.float32, copy=True))
            self.future_canvas[target].append((
                int(slot_idx),
                future_canvas[:, slot_idx, :, :14].astype(np.float32, copy=True),
                future_canvas[:, slot_idx, :, 14:].astype(np.float32, copy=True),
            ))

        clipped = action[k:16].copy()
        clipped_len = int(len(clipped))
        slot_k_raw = raw_action[k].copy()
        slot_k_action = action[k].copy()
        available_step = step + j
        deliver_step = step + k
        record = {
            "request_step": step,
            "capture_step": step,
            "chunk_id": len(self.latencies),
            "d": int(d),
            "j": int(j),
            "k": int(k),
            "available_step": int(available_step),
            "deliver_step": int(deliver_step),
            "received_step": step,
            "wall_ms": float(elapsed * 1000.0),
            "slow_ms": float(response["slow_ms"]),
            "early_wait": bool(j < d),
            "late": bool(j > d),
            "clipped_len": clipped_len,
            "delivered": False,
            "expired": False,
            "condition_group": self.condition_group,
            "dual_path": bool(condition["dual_path"]),
            "u_capture": float(condition["u_capture"]),
            "z_last_effective": [float(v) for v in condition["z_last_effective"]],
            "action_steps": int(condition["action_steps"]),
            "reset_verified": bool(condition["reset_verified"]),
            "slot_k_raw": [float(v) for v in slot_k_raw],
            "slot_k_action": [float(v) for v in slot_k_action],
            "first_frame": int(first_frame),
            "n_frames": int(len(main)),
        }
        self.requests.append(record)
        self._request_by_chunk[int(record["chunk_id"])] = record
        self.request_count += 1
        self.request_d_counts[str(d)] += 1
        self.request_j_counts[str(j)] += 1
        self.request_dj_joint[f"{d},{j}"] += 1
        if j < d:
            self.early_wait_requests += 1
        if j > d:
            self.late_requests += 1
        if d > 4:
            self.dual_path_requests += 1
        if self.first_request is None:
            self.first_request = record
            self.startup_prefix_len = int(k)
        self.frames.clear()
        self.states.clear()
        self.pending.append(ActionChunkPacket(
            episode_id=packet.episode_id,
            chunk_id=len(self.latencies),
            obs_step_idx=step,
            submit_step_idx=step,
            available_step_idx=deliver_step,
            policy_elapsed_s=elapsed,
            actions=clipped,
            controller=self.name,
            metadata={
                "dropped_prefix": 0,
                "k": int(k),
                "d": int(d),
                "j": int(j),
                "available_step_idx": int(available_step),
                "deliver_step_idx": int(deliver_step),
                "condition_group": self.condition_group,
                "dual_path": bool(condition["dual_path"]),
                "reset_verified": True,
                "slow_ms": float(response["slow_ms"]),
                "slot_k_raw": [float(v) for v in slot_k_raw],
                "slot_k_action": [float(v) for v in slot_k_action],
            },
        ))

    def _validate_condition(self, condition, step, d):
        if condition.get("condition_group") != self.condition_group:
            raise RuntimeError("service condition_group does not match controller.")
        if int(condition.get("d", -1)) != int(d):
            raise RuntimeError(f"service condition d={condition.get('d')} != {d}.")
        if int(condition.get("capture_step", -1)) != int(step):
            raise RuntimeError("service capture_step mismatch.")
        if int(condition.get("locked_actions_len", -1)) != int(d):
            raise RuntimeError("service locked_actions length mismatch.")
        if int(condition.get("executed_actions_len", -1)) != int(step):
            raise RuntimeError("service executed_actions length mismatch.")
        if int(condition.get("action_steps", -1)) != 1:
            raise RuntimeError("service did not enforce action_steps == 1.")
        if condition.get("reset_verified") is not True:
            raise RuntimeError("service did not run with reset_verified=True.")
        if bool(condition.get("dual_path")) != bool(d > 4):
            raise RuntimeError("service dual_path flag does not match d > 4.")
        u_meta = condition.get("u_meta")
        if not isinstance(u_meta, dict) or u_meta.get("merged") is not True or u_meta.get("reset_verified") is not True:
            raise RuntimeError("service gripper capture state is not verified/merged.")
        z_seq = np.asarray(condition.get("z_seq_effective"), dtype=np.float32)
        z_last = np.asarray(condition.get("z_last_effective"), dtype=np.float32)
        if z_seq.shape != (6, 9) or z_last.shape != (9,) or not np.isfinite(z_seq).all() or not np.isfinite(z_last).all():
            raise RuntimeError("service effective condition tensors have invalid shape/finiteness.")
        if self.condition_group in ("C", "P") and np.any(z_seq != 0.0):
            raise RuntimeError(f"group {self.condition_group} must zero video condition rows.")
        if self.condition_group == "C" and np.any(z_last != 0.0):
            raise RuntimeError("group C must zero action terminal condition.")
        contract = condition.get("timeaxis_contract")
        if contract != self.server_metadata.get("timeaxis_contract"):
            raise RuntimeError("service response timeaxis_contract differs from session metadata.")

    def tick(self, packet, actions):
        step = int(packet.step_idx)
        self.ticks += 1
        self.frames.append(tuple(
            np.ascontiguousarray(packet.obs[key][::-1, ::-1])
            for key in ("agentview_image", "robot0_eye_in_hand_image")
        ))
        state = self._state(packet.obs)
        self.states.append(state)
        ready = []
        while self.pending and self.pending[0].available_step_idx <= step:
            chunk = self.pending.popleft()
            if chunk.available_step_idx < step:
                raise RuntimeError(f"delivery missed its control step: chunk available at {chunk.available_step_idx}, now {step}.")
            actions.replace_with_delay_aware_merge(chunk, drop_prefix=0)
            if actions.queue_len < 1:
                raise RuntimeError("delivered chunk installed an empty executable queue.")
            delivered_head = actions.snapshot_actions()[0]
            expected_head = np.asarray(chunk.metadata["slot_k_action"], dtype=np.float32)
            if not np.array_equal(delivered_head, expected_head):
                raise RuntimeError(f"delivered queue head does not equal recorded slot k at step {step}.")
            request_record = self._request_by_chunk.pop(int(chunk.chunk_id), None)
            if request_record is None:
                raise RuntimeError(f"delivered chunk {chunk.chunk_id} has no request record.")
            request_record["delivered"] = True
            request_record["delivered_step_actual"] = int(step)
            self.delivered_heads_checked += 1
            self.delivered_count += 1
            ready.append(chunk)
        if step % 4 == 0:
            if self.pending:
                self.skipped_inflight += 1
                self.requests.append({
                    "request_step": step, "capture_step": step, "status": "skipped_inflight",
                    "delivered": False, "skipped": True,
                })
            else:
                self._send(packet, actions, state)

        if actions.queue_len:
            self.started = True
        if self.started:
            self.steady_steps += 1
            self.steady_underflow += int(not actions.queue_len)
        expected = self.locked.pop(step, None)
        if expected is not None:
            if actions.queue_len:
                actual = actions.snapshot_actions()[0]
            else:
                actual = actions.last_action if actions.empty_action == "hold" else actions.zero_action
            if not np.array_equal(actual, expected):
                raise RuntimeError(f"control step {step} executable action differs from locked prefix.")
            self.checked_actions += 1
        return ready

    def summary(self):
        lat_p50, lat_p95 = _stats(self.latencies)
        slow_p50, slow_p95 = _stats(self.slow_ms)
        video_view_slot = {}
        for view in ("main", "wrist"):
            per_slot = {}
            for slot in range(4):
                count = int(self.video_view_slot_count[view].get(slot, 0))
                if count:
                    per_slot[str(slot)] = {
                        "mean_mse": float(self.video_view_slot_sum[view][slot] / count),
                        "count": count,
                    }
            video_view_slot[view] = per_slot
        return {
            "controller": self.name,
            "architecture_name": ARCHITECTURE_NAME,
            "condition_group": self.condition_group,
            "control_freq": self.control_freq,
            "delay_steps": self.delay,
            "action_steps": 1,
            "reset_verified": True,
            "checkpoint_metadata": {
                "trained_checkpoint": self.server_metadata.get("trained_checkpoint"),
                "trained_checkpoint_step": self.server_metadata.get("trained_checkpoint_step"),
                "parent_snapshot_sha256": self.server_metadata.get("parent_snapshot_sha256"),
                "d_table_sha256": self.server_metadata.get("d_table_sha256"),
                "unified_manifest_sha256": self.server_metadata.get("unified_manifest_sha256"),
                "action_steps": self.server_metadata.get("action_steps"),
                "handoff_eligible": self.server_metadata.get("handoff_eligible"),
                "opening_probe_passed": self.server_metadata.get("opening_probe_passed"),
            },
            "timeaxis_contract": self.server_metadata.get("timeaxis_contract"),
            "ticks": self.ticks,
            "policy_requests": len(self.latencies),
            "request_count": self.request_count,
            "request_d_counts": dict(self.request_d_counts),
            "request_j_counts": dict(self.request_j_counts),
            "request_dj_joint": dict(self.request_dj_joint),
            "dual_path_requests": self.dual_path_requests,
            "dual_path_fraction": (
                float(self.dual_path_requests / self.request_count) if self.request_count else None
            ),
            "early_wait_requests": self.early_wait_requests,
            "late_requests": self.late_requests,
            "skipped_inflight": self.skipped_inflight,
            "expired_discarded": self.expired_discarded,
            "delivered_count": self.delivered_count,
            "delivered_heads_checked": self.delivered_heads_checked,
            "pending_undelivered": len(self.pending),
            "undelivered_requests": sum(1 for r in self.requests if r.get("delivered") is False and not r.get("skipped")),
            "first_request": self.first_request,
            "latency_s": [float(v) for v in self.latencies],
            "latency_s_p50": lat_p50,
            "latency_s_p95": lat_p95,
            "slow_ms": [float(v) for v in self.slow_ms],
            "slow_ms_p50": slow_p50,
            "slow_ms_p95": slow_p95,
            "latent_mse": [float(v) for v in self.latent_mse],
            "video_latent_mse_by_view_slot": video_view_slot,
            "steady_steps": self.steady_steps,
            "steady_underflow": self.steady_underflow,
            "checked_actions": self.checked_actions,
            "startup_prefix_len": self.startup_prefix_len,
            "requests": self.requests,
        }
