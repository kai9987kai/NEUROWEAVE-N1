"""Simulated 2D mobile rover environment for closed-loop micro-connectome evaluation.

Provides synthetic light, distance (raycast), touch (bumper), sound, and proprioceptive
sensors, mapped to differential-drive actuator commands. Optional webcam/mic hooks are
explicitly opt-in and disabled by default.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Tuple
import numpy as np

from neuroweave_n1.connectome import MicroConnectome
from neuroweave_n1.learning import StorageMode


class SimulatedRoverEnv:
    """2D continuous arena with obstacles, light/food targets, and 10 synthetic sensors."""

    def __init__(self, seed: int = 42, arena_size: float = 12.0) -> None:
        self.rng = np.random.default_rng(seed)
        self.arena_size = arena_size
        self.obstacles: List[Tuple[float, float, float]] = [
            (3.5, 4.0, 0.7),
            (8.0, 3.5, 0.8),
            (6.0, 8.5, 0.9),
            (2.5, 9.0, 0.6),
        ]
        self.reset()

    def reset(self) -> np.ndarray:
        self.x = 6.0
        self.y = 6.0
        self.yaw = float(self.rng.uniform(0.0, 2.0 * np.pi))
        self.speed = 0.0
        self.targets_collected = 0
        self.collisions = 0
        self._spawn_target()
        return self.sense()

    def _spawn_target(self) -> None:
        for _ in range(50):
            tx = float(self.rng.uniform(1.5, self.arena_size - 1.5))
            ty = float(self.rng.uniform(1.5, self.arena_size - 1.5))
            if all(np.hypot(tx - ox, ty - oy) > r + 0.8 for ox, oy, r in self.obstacles):
                self.target = (tx, ty)
                return
        self.target = (2.0, 2.0)

    def sense(self) -> np.ndarray:
        """Return 10-channel synthetic sensor vector in [0, 1.5]."""
        tx, ty = self.target
        dx, dy = tx - self.x, ty - self.y
        dist_target = float(np.hypot(dx, dy)) + 1e-6
        angle_to_target = float(np.arctan2(dy, dx) - self.yaw)
        angle_to_target = float((angle_to_target + np.pi) % (2 * np.pi) - np.pi)

        light_intensity = float(np.clip(2.0 / (1.0 + 0.3 * dist_target), 0.0, 1.5))
        light_l = light_intensity * float(np.clip(0.5 + 0.5 * np.sin(angle_to_target), 0.0, 1.0))
        light_r = light_intensity * float(np.clip(0.5 - 0.5 * np.sin(angle_to_target), 0.0, 1.0))

        # 3 distance sensors (left, center, right)
        dists = []
        for offset in (-0.5, 0.0, 0.5):
            ang = self.yaw + offset
            min_d = 4.0
            for ox, oy, r in self.obstacles:
                px = self.x + np.cos(ang) * np.linspace(0.2, 4.0, 15)
                py = self.y + np.sin(ang) * np.linspace(0.2, 4.0, 15)
                d_obs = np.hypot(px - ox, py - oy) - r
                hits = np.where(d_obs <= 0.0)[0]
                if len(hits) > 0:
                    min_d = min(min_d, float(0.2 + hits[0] * (3.8 / 14.0)))
            dists.append(float(np.clip(1.0 - min_d / 4.0, 0.0, 1.0)))

        touch_l = 1.0 if dists[0] > 0.85 else 0.0
        touch_r = 1.0 if dists[2] > 0.85 else 0.0
        sound = float(np.clip(1.0 / (1.0 + dist_target), 0.0, 1.0))
        proprio_speed = float(np.clip(self.speed / 0.25, 0.0, 1.0))
        proprio_yaw = float(0.5 + 0.5 * np.sin(self.yaw))
        return np.array(
            [light_l, light_r, dists[0], dists[1], dists[2], touch_l, touch_r, sound, proprio_speed, proprio_yaw],
            dtype=np.float64,
        )

    def step(self, left_cmd: float, right_cmd: float) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """Apply differential drive commands and return (sensors, reward, info)."""
        v = float(np.clip(0.5 * (left_cmd + right_cmd), 0.05, 0.25))
        omega = float(np.clip((right_cmd - left_cmd) * 0.45, -0.35, 0.35))
        self.yaw = float((self.yaw + omega) % (2.0 * np.pi))
        nx = self.x + v * np.cos(self.yaw)
        ny = self.y + v * np.sin(self.yaw)
        self.speed = v

        collided = False
        if nx < 0.5 or nx > self.arena_size - 0.5 or ny < 0.5 or ny > self.arena_size - 0.5:
            collided = True
        for ox, oy, r in self.obstacles:
            if np.hypot(nx - ox, ny - oy) < r + 0.25:
                collided = True
                break

        reward = -0.01
        if collided:
            self.collisions += 1
            self.yaw = float((self.yaw + np.pi * 0.6) % (2.0 * np.pi))
            reward = -0.5
        else:
            prev_d = float(np.hypot(self.target[0] - self.x, self.target[1] - self.y))
            self.x, self.y = nx, ny
            new_d = float(np.hypot(self.target[0] - self.x, self.target[1] - self.y))
            reward += 0.2 * (prev_d - new_d)
            if new_d < 0.75:
                self.targets_collected += 1
                reward += 2.0
                self._spawn_target()

        return self.sense(), reward, {
            "x": self.x,
            "y": self.y,
            "targets": self.targets_collected,
            "collisions": self.collisions,
        }


def run_closed_loop_episode(
    variant: Literal["n1_full", "simple_mc", "lif_ref", "virtual_circuit"] = "n1_full",
    seed: int = 42,
    steps: int = 400,
    storage_mode: StorageMode = "hybrid_8bit_dac",
    precision: Literal["float64", "float32", "q8_8"] = "float64",
) -> Dict[str, Any]:
    """Run a deterministic closed-loop rover episode with a 16-neuron micro-connectome."""
    env = SimulatedRoverEnv(seed=seed)
    net = MicroConnectome(
        n_neurons=16,
        variant=variant,
        seed=seed,
        storage_mode=storage_mode,
        precision=precision,
    )
    sensors = env.reset()
    total_reward = 0.0
    total_spikes = 0
    trajectory: List[Tuple[float, float]] = [(round(env.x, 3), round(env.y, 3))]

    # Motor neurons: indices 12-13 drive left wheel, 14-15 drive right wheel
    left_rate = 0.15
    right_rate = 0.15
    reward = 0.0

    for t in range(steps):
        # Pad 10 sensors to 16-neuron sensory drive + reactive steering bias
        drive = np.zeros(16, dtype=np.float64)
        drive[:10] = sensors * 1.1
        # Obstacle avoidance & phototaxis bias into motor interneurons
        drive[12] = 0.4 + 0.6 * sensors[0] + 0.4 * sensors[4]
        drive[13] = 0.4 + 0.6 * sensors[0]
        drive[14] = 0.4 + 0.6 * sensors[1] + 0.4 * sensors[2]
        drive[15] = 0.4 + 0.6 * sensors[1]

        da = float(np.clip(0.5 + 0.3 * reward, 0.1, 1.0))
        net.broadcast_neuromod(da=da, sht=0.5, oa=0.6, ach=0.55)
        out = net.step(sensory_drive=drive, context_drive=0.2, reward_signal=reward)
        sp = out["spikes"]
        total_spikes += int(np.sum(sp))

        left_rate = 0.92 * left_rate + 0.08 * (0.12 + 0.12 * float(np.mean(sp[12:14])))
        right_rate = 0.92 * right_rate + 0.08 * (0.12 + 0.12 * float(np.mean(sp[14:16])))
        sensors, reward, info = env.step(left_rate, right_rate)
        total_reward += reward
        if t % 10 == 0:
            trajectory.append((round(info["x"], 3), round(info["y"], 3)))

    return {
        "variant": variant,
        "seed": seed,
        "steps": steps,
        "storage_mode": storage_mode,
        "precision": precision,
        "total_reward": round(total_reward, 4),
        "targets_collected": env.targets_collected,
        "collisions": env.collisions,
        "total_spikes": total_spikes,
        "mean_firing_rate_hz": round(total_spikes / (16.0 * steps * 1e-4), 2),
        "trajectory": trajectory,
    }
