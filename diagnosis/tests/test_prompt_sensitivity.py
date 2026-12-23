from types import SimpleNamespace

import numpy as np
import pytest

from diagnosis import prompt_sensitivity as ps
from rollouts.episode import run_episode
from rollouts.store import Store

SOUP, SAUCE = ["in", "alphabet_soup_1", "basket"], ["in", "tomato_sauce_1", "basket"]


class Sim:
    """Each goal becomes true once a given number of steps have been taken."""

    def __init__(self, soup_at, sauce_at):
        self.at, self.t = {SOUP[1]: soup_at, SAUCE[1]: sauce_at}, 0
        self.env = SimpleNamespace(parsed_problem={"goal_state": [SOUP, SAUCE]},
                                   _eval_predicate=lambda goal: self.t >= self.at[goal[1]])

    def obs(self):
        return {f"robot0_{k}": np.zeros(3) for k in ("eef_pos", "eef_quat", "gripper_qpos")}

    def seed(self, seed): pass

    def reset(self): pass

    def set_init_state(self, state):
        return self.obs()

    def get_sim_state(self):
        return np.zeros(2)

    def step(self, action):
        self.t += 1
        return self.obs(), 0.0, all(self.t >= at for at in self.at.values()), {}


def run(target, order=(0, 1), soup_at=15, sauce_at=30, max_steps=50):
    env = ps.GoalEnv(Sim(soup_at, sauce_at), order, target, wait_steps=10)
    _, meta = run_episode(env, None, lambda obs: (np.zeros(7), np.zeros(1)), 7, max_steps, 10)
    return env, meta


def test_the_full_prompt_runs_until_both_goals_are_reached():
    env, meta = run(None)
    assert env.first == [5, 20] and meta["steps"] == 20 and meta["success"]


def test_a_sub_goal_prompt_stops_at_its_own_goal():
    env, meta = run(0)
    assert env.first == [5, None] and meta["steps"] == 5 and meta["success"]


def test_only_the_other_goal_does_not_count():
    env, meta = run(1, sauce_at=999)
    assert env.first == [5, None] and meta["steps"] == 50 and not meta["success"]


def test_goals_can_be_reordered_to_match_the_sub_goals():
    assert run(None, order=(1, 0))[0].first == [20, 5]


def test_basket_prompts_have_three_phrasings_and_start_with_the_one_in_use():
    assert ps.phrasings("pick up the butter and put it in the basket") == [
        "pick up the butter and put it in the basket", "pick up the butter and place it in the basket",
        "put the butter in the basket"]
    assert ps.phrasings("close the microwave") == ["close the microwave"]


def test_shards_cover_the_default_plan_once():
    args = ps.parse_args(["--out", "x"])
    plan = ps.planned(args)
    assert len(plan) == len(set(plan)) == 3 * 7 * 10  # tasks, prompts, initial states
    assert sorted(ep for i in range(4) for ep in plan[i::4]) == sorted(plan)


def test_tasks_without_sub_goals_are_refused():
    with pytest.raises(SystemExit):
        ps.parse_args(["--out", "x", "--tasks", "5"])


def test_the_report_counts_each_goal_under_each_prompt(tmp_path):
    store = Store(tmp_path)
    for ep in ps.planned(ps.parse_args(["--out", "x", "--tasks", "0", "--inits", "0-1"])):
        steps = {ps.FULL: [100, 400], "goal1_v0": [None, 200]}.get(ep.config, [None, None])
        store.save(ep, {}, dict(goal_steps=steps))
    lines = ps.report(store, [0], [0, 1])
    def row(goal, prompt):
        return next(x for x in lines if x.startswith(f"task 0 goal {goal}") and x.endswith(prompt))
    assert "2/2 (2)" in row(0, ps.INSTRUCTIONS[0]) and "2/2 (0)" in row(1, ps.INSTRUCTIONS[0])
    assert "2/2 (0)" in row(1, "pick up the tomato sauce and put it in the basket")
    assert "all tasks, full: 4/4 (2)" in lines and "all tasks, v0: 2/4 (0)" in lines
