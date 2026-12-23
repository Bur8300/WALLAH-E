# Recovery

Wraps the frozen policy, so recovery actions go through the same `env.step` and
count toward the 520-step limit. No resets or teleports.

```python
monitor = Cascade(score, diagnose, instruction, tau_low, tau_high)
policy = RecoveringPolicy(openvla, monitor, instruction, np.random.default_rng([seed, task, init]),
                          rewind=rewind, sub_instruction=sub_instruction)
arrays, meta = run_episode(env, init_state, policy, seed, max_steps, wait_steps)
meta["recoveries"] = policy.events
```

Create both objects once per episode. For the generic baseline, pass `generic=True`
to rewind on every alarm. All methods must use the same `RecoveryConfig`.

**Parts still to plug in**

| Function | Owner | Contract |
|---|---|---|
| `score(features)` | Burak | `(7, 4096)` array to a float, higher means failing. Holds state, so one per episode |
| `rewind(rows, obs, offset, cfg, mode)` | Burak | Returns a list of `Move`. `rows` has up to 100 `{pos, quat, gripper, score}` dicts, oldest first |
| `diagnose(frames, instruction)` | Berkay | Returns `None` or one of `grasp_miss`, `in_grasp_slip`, `object_drop`, `no_progress`, `wrong_object`, `wrong_placement`. Images are upside down, as LIBERO returns them |
| `sub_instruction(mode, obs)` | Berkay | Returns a prompt, or `None` to keep the task prompt |

**Conventions:** quaternions are xyzw, gripper is -1 open and +1 closed, positions are in metres.

- `features` are NaN on steps where recovery drove the arm. Drop them before training or scoring M1.
- The pose buffer is cleared after each recovery, and `monitor.reset()` is called, so M1 (`score.reset()`) starts fresh.
- A rewind goes to a pose at least 5 cm from where the arm is, so that it leaves a stall. `make_rewind` takes the latest one
  where M1 scored 5 steps in a row below `tau_low`, `rewind_fixed` the one 30 moving steps back. Both fall back to the oldest pose.
- An uncertain score queries the VLM at most once every 10 steps. If the score is high and the VLM sees no failure, the mode is `undiagnosed`, which rewinds.
- Re-approach goes to the last pose at least 8 cm above the grasp, not 8-12 steps before it as in the proposal. In logged rollouts the arm is only 2-6 cm up 10 steps before closing, with the fingers still around the object.
