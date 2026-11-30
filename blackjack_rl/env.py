"""Gymnasium Blackjack helpers: play one game and log only what the player observes."""
import gymnasium as gym

from .learners import END, HIT, STICK

MAX_PLAYER_ACTIONS = 100  # safety limit; Blackjack normally ends long before this


def make_env():
    return gym.make("Blackjack-v1", natural=False, sab=False)


def to_state(obs):
    """(player sum, dealer showing card, usable ace) as plain ints."""
    return int(obs[0]), int(obs[1]), int(obs[2])


def fixed_policy(state):
    """Baseline: hit below 20, stick at 20 or 21."""
    return HIT if state[0] < 20 else STICK


def play_game(env, choose_action, seed=None, on_step=None):
    """Play one game. `seed` is passed only on the first reset of a run.

    Returns (steps, cut_off). Each step is (s, a, r, next_obs, terminated) with the
    observation Gymnasium returned, also at game end. Learners use `learner_view`,
    which turns terminal transitions into END. `on_step(s, a, r, s2)` is called right
    after each step, so online learners update before the next action is chosen.
    Only observations and rewards are used: never the dealer's hidden card.
    """
    obs, _ = env.reset(seed=seed) if seed is not None else env.reset()
    s = to_state(obs)
    steps = []
    for _ in range(MAX_PLAYER_ACTIONS):
        a = choose_action(s)
        obs, r, terminated, truncated, _ = env.step(a)
        step = (s, a, float(r), to_state(obs), bool(terminated))
        steps.append(step)
        if on_step:
            on_step(*learner_view(step))
        if terminated:
            return steps, False
        if truncated:
            return steps, True
        s = step[3]
    return steps, True


def learner_view(step):
    """(s, a, r, s2) with s2 = END when the transition is terminal."""
    s, a, r, obs2, terminated = step
    return s, a, r, (END if terminated else obs2)
