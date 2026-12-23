"""The closed-loop configurations, built from each team member's modules.

Modules that do not exist yet can be replaced by stand-ins, only to check that
everything connects. Stand-in alarms and diagnoses are made up.
"""
import hashlib
import importlib
import os
import time
from dataclasses import dataclass, field
from functools import partial
from itertools import cycle
from pathlib import Path
from typing import Any

import numpy as np

from diagnosis.labeler import goals_done, read_facts
from diagnosis.oracle import TAU_LOW, Oracle, true_sub_instruction
from monitor import sensors
from recovery.cascade import Cascade
from recovery.controller import OPEN, PRIMITIVE, Move, RecoveringPolicy, RecoveryConfig

MODES = ("grasp_miss", "in_grasp_slip", "object_drop", "no_progress", "wrong_object", "wrong_placement")
assert set(MODES) < set(PRIMITIVE)

# What each configuration needs, by the names in SOURCES.
CONFIGS = {
    "open_loop": (),
    "periodic": ("Periodic", "rewind_fixed"),
    "m1_rewind": ("load_probe", "rewind_fixed"),
    "backtrack": ("load_probe", "make_rewind"),
    "full": ("make_rewind", "make_sub_instruction"),
    "full_m1": ("load_probe", "make_rewind", "make_sub_instruction"),
    "full_vlm": ("load_probe", "make_rewind", "diagnose", "make_sub_instruction"),
    "oracle": ("make_rewind",),
}
SOURCES = {
    "load_probe": ("monitor.probe", "load_probe"),
    "Periodic": ("monitor.periodic", "Periodic"),
    "rewind_fixed": ("recovery.rewind", "rewind_fixed"),
    "make_rewind": ("recovery.rewind", "make_rewind"),
    "diagnose": ("diagnosis.client", "diagnose"),
    "make_sub_instruction": ("diagnosis.reprompt", "make_sub_instruction"),
}


def needs_probes(config):
    return "load_probe" in CONFIGS[config]


# --- stand-ins ---

class _StandInScore:
    """Rises by 1 every step, so it alarms at a fixed time."""

    def __init__(self):
        self.reset()

    def __call__(self, features):
        self.steps += 1
        return float(self.steps)

    def reset(self):
        self.steps = 0


class _StandInPeriodic:
    def __init__(self, every):
        self.every, self.steps = every, 0

    def __call__(self, features, obs, can_alarm=True):
        self.steps += 1
        return 0.0, "undiagnosed" if can_alarm and self.steps % self.every == 0 else None


def _stand_in_rewind(rows, obs, offset, cfg, mode):
    """Opens and returns to a pose 30 steps back, ignoring the scores."""
    row = rows[max(0, len(rows) - 31)]
    return [Move(None, None, OPEN, cfg.open_steps), Move(row["pos"] + offset, row["quat"], OPEN, cfg.move_steps)]


def _stand_ins():
    modes = cycle(MODES)
    return {
        "load_probe": lambda folder, init: (_StandInScore(), 80.0, 100.0),
        "Periodic": _StandInPeriodic,
        "rewind_fixed": _stand_in_rewind,
        "make_rewind": lambda tau_low: _stand_in_rewind,
        "diagnose": lambda frames, instruction: next(modes),
        "make_sub_instruction": lambda instruction: lambda mode, obs: instruction,
    }


# --- building ---

@dataclass
class Parts:
    config: str
    probes: Any = None
    get: dict = field(default_factory=dict)
    stand_ins: list = field(default_factory=list)  # names that are not the real thing
    recovery: RecoveryConfig = RecoveryConfig()
    always_rewind: bool = False


def load_parts(config, probes=None, stand_ins=False, stall_prompt=False, always_rewind=False):
    """Import what a configuration needs, once per worker."""
    parts, missing = Parts(config, probes, recovery=RecoveryConfig(stall_prompt=stall_prompt),
                           always_rewind=always_rewind), []
    for name in CONFIGS[config]:
        module, attr = SOURCES[name]
        try:
            parts.get[name] = getattr(importlib.import_module(module), attr)
        except ModuleNotFoundError as e:
            # Only a module that is not written yet; one that fails to import is a bug.
            if e.name != module and not module.startswith(f"{e.name}."):
                raise
            missing.append(name)
    if missing and not stand_ins:
        raise RuntimeError(f"{config} needs {', '.join('.'.join(SOURCES[n]) for n in missing)}, "
                           "not written yet; use --stand-ins to test without")
    if stand_ins and "load_probe" in CONFIGS[config] and not probes and "load_probe" not in missing:
        missing.append("load_probe")  # the module exists, but there is no probe to load
    fakes = _stand_ins()
    parts.get.update({n: fakes[n] for n in missing})
    parts.stand_ins = missing
    return parts


def _no_vlm(frames, instruction):
    return None


def make_policy(parts, vla, instruction, ep, every, env=None):
    """A fresh policy(obs) -> (action, features) for one episode."""
    get, config, cfg = parts.get, parts.config, parts.recovery
    if config == "open_loop":
        return partial(vla, instruction=instruction)
    # Without the configuration, so that all of them draw the same offsets.
    rng = np.random.default_rng([ep.seed, ep.task, ep.init])
    if config == "periodic":
        return RecoveringPolicy(vla, get["Periodic"](every), instruction, rng,
                                rewind=get["rewind_fixed"], generic=True, cfg=cfg)
    if config == "oracle":
        policy = RecoveringPolicy(vla, None, instruction, rng, rewind=get["make_rewind"](TAU_LOW),
                                  sub_instruction=true_sub_instruction(instruction, lambda: goals_done(env)),
                                  generic=parts.always_rewind, cfg=cfg)
        policy.monitor = Oracle(lambda: read_facts(env, policy.last_gripper), policy.rows)
        return policy
    score, tau_low, tau_high = None, sensors.TAU_LOW, None
    if needs_probes(config):
        score, tau_low, tau_high = get["load_probe"](parts.probes, ep.init)
    if config in ("full", "full_m1"):
        policy = RecoveringPolicy(vla, None, instruction, rng, rewind=get["make_rewind"](tau_low),
                                  sub_instruction=get["make_sub_instruction"](instruction),
                                  generic=parts.always_rewind, cfg=cfg)
        policy.monitor = sensors.Sensors(lambda: policy.last_gripper, policy.rows, score=score, tau_high=tau_high)
        policy.taus = dict(tau_low=float(tau_low), tau_high=float(tau_high)) if score else {}
        return policy
    monitor = Cascade(score, get.get("diagnose", _no_vlm), instruction, tau_low, tau_high)
    if config == "full_vlm":
        policy = RecoveringPolicy(vla, monitor, instruction, rng, rewind=get["make_rewind"](tau_low),
                                  sub_instruction=get["make_sub_instruction"](instruction), cfg=cfg)
        policy.m2_calls = []

        def diagnose(frames, instruction):
            asked = time.time()
            mode = get["diagnose"](frames, instruction)
            policy.m2_calls.append(dict(step=policy.t, mode=mode, time=asked,
                                        ms=round(1000 * (time.time() - asked), 1)))
            return mode
        monitor.diagnose = diagnose
        return policy
    rewind = get["rewind_fixed"] if config == "m1_rewind" else get["make_rewind"](tau_low)
    return RecoveringPolicy(vla, monitor, instruction, rng, rewind=rewind, generic=True, cfg=cfg)


def episode_info(policy):
    """What to save about an episode's recoveries. Empty for the plain policy."""
    if not isinstance(policy, RecoveringPolicy):
        return {}
    monitor = policy.monitor
    asks_vlm = isinstance(monitor, Cascade) and monitor.diagnose is not _no_vlm
    info = dict(recoveries=policy.events, vlm_calls=monitor.vlm_calls if asks_vlm else 0)
    if asks_vlm:
        info.update(m2_calls=policy.m2_calls, pid=os.getpid())  # pid and time find a call in the M2 server's log
    if isinstance(monitor, Cascade):
        info.update(tau_low=float(monitor.tau_low), tau_high=float(monitor.tau_high))
    info.update(getattr(policy, "taus", {}))
    return info


def episode_arrays(policy):
    """What to save per step, next to the arrays from run_episode. Empty for the plain policy."""
    if not isinstance(policy, RecoveringPolicy):
        return {}
    return {name: np.array(values) for name, values in policy.log.items()}


def fingerprint(folder):
    """Hash of every file, to notice a probe or threshold that changed mid-run."""
    files = sorted(p for p in Path(folder).rglob("*") if p.is_file())
    if not files:
        raise RuntimeError(f"no probe files in {folder}")
    digest = hashlib.sha256()
    for p in files:
        digest.update(p.relative_to(folder).as_posix().encode() + b"\0" + p.read_bytes())
    return digest.hexdigest()[:16]
