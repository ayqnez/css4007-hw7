# HW7 submission — Blackjack

**Submitted by Ayan Kassen.**

[Written report for Parts A and B (PDF)](paper/HW7-Parts-A-B-Ayan-Kassen.pdf)

## AI-use declaration

Codex imported the supplied archive into this project. The archive does not specify which AI tools were used to prepare the original solution.

## Setup and reproduction

- Python 3.13.15, Gymnasium 1.4.0 (`Blackjack-v1`, `natural=False`, `sab=False`), NumPy 2.5.5,
  Matplotlib 3.11.2 (pinned in `requirements.txt`). No GPU or API key.
- The learners are in `blackjack_rl/learners.py`: model-based, every-visit MC, TD(0) and Q-learning, written
  from scratch. Gymnasium only deals and resolves games (`blackjack_rl/env.py`); learners receive observations,
  actions, rewards and END, never the dealer's hidden card or the environment's internal state.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Linux/macOS: .venv/bin/python
python replay_paper.py                                       # Part C, standard library only (~1 s)
.venv/Scripts/python run_fixed_policy.py                     # Part D fixed policy (~4 s)
.venv/Scripts/python run_qlearning.py                        # Part D Q-learning, training + evaluation (~40 s)
```

## Part A — Count states and actions

Page 1 of the PDF compares states, observations and legal actions in Blackjack, Durak, tic-tac-toe and Nim.

## Part B — Paper calculations

Page 2 of the PDF shows the model-based counts, two evaluation sweeps and Monte Carlo returns.
Page 3 gives both passes of TD(0) and Q-learning, including the corrected value of −0.1 at TD(0) update 3.

## Part C — Reproduce the calculations

Run `python replay_paper.py`. Full output: [outputs/paper-replay/replay.txt](outputs/paper-replay/replay.txt).
Per-method CSVs (`model_counts`, `model_values`, `mc_returns`, `mc_values`, `td_updates`, `q_updates`,
`q_final`, `final_values`) are in the same folder. Paper values are recorded in
[paper/paper-results.csv](paper/paper-results.csv), and the program compares them at full precision
(tolerance 1e-6). The full table is in [outputs/paper-replay/comparison.md](outputs/paper-replay/comparison.md):
64 match, 1 mismatch, 29 program values not written on the paper sheet.

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |
| Model-based | T(A,hit,B) / T(A,hit,END) | counts | 2/3 / 1/3 | 0.6666666667 / 0.3333333333 | 0 | match |
| Model-based | R(B,stick,END) | counts | 0 | 0 | 0 | match: mean of +1 and −1 |
| Model-based | V(A) | sweep 1, sweep 2 | −1/3, −1/3 | −0.3333333333, −0.3333333333 | 0 | match; B–E are 0 in both |
| Monte Carlo | V(A), N(A) | pass 1 | −1/3, 3 | −0.3333333333, 3 | 0 | match; V(B) = 0 with N = 2 |
| TD(0) | V(A) | update 3 | 0.1 | −0.1 | −0.2 | sign slip on paper: 0 + 0.1·(−1 − 0) = −0.1. Update 7 on paper correctly uses old = −0.1, so later values are unaffected |
| TD(0) | V(A), V(B) | updates 7, 8 | −0.08, −0.01 | −0.08, −0.01 | 0 | match |
| TD(0) | V(A), V(B) | after pass 2 | −0.14003, −0.0181 | −0.14003, −0.0181 | 0 | match |
| TD(0) | updates 9–16 | pass 2 | not written | see replay.txt | — | paper sheet shows only final pass-2 values |
| Q-learning | updates 1–16 | passes 1–2 | not written | see replay.txt | — | paper sheet shows only the final Q-table |
| Q-learning | Q(A,hit), Q(B,stick) | final | −0.13922, −0.0181 | −0.13922, −0.0181 | 0 | match; greedy A stick, B hit, C/D/E tie |

## Part D — Simulated games

### Fixed-policy value estimates

For each seed (11, 22, 33), `outputs/fixed-policy/seed-<seed>/` contains:
- `games.csv`: the shared log of 10,000 games. Columns: seed, game, step, observation, action, reward,
  Gymnasium's next observation, terminal flag, cut-off flag. The environment is seeded only at the first reset.
- `values.md`: value tables after 100, 1,000 and 10,000 games, by player sum × dealer card and separately for
  usable ace and no usable ace. For each checkpoint there are visit counts and model-based, MC and TD(0) values;
  `·` marks a missing estimate.
- `values.csv`: the same data in machine-readable form.
- `state_action_counts.csv`: the learned model after 10,000 games (counts, T̂, R̂), with pairs the policy never
  takes marked `unobserved`.
- `summary.json`: sweeps, convergence, missing states, cut-offs and outcomes.

The method comparison at frequent and rare states is in
[outputs/fixed-policy/comparison.md](outputs/fixed-policy/comparison.md).

| Seed | Games (W / L / D) | Cut-offs | Decision states visited after 100 / 1,000 / 10,000 games (of 280) | Model sweeps to tolerance 1e-6 |
| ---: | --- | ---: | --- | --- |
| 11 | 2991 / 6415 / 594 | 0 | 96 / 243 / 280 | 6 / 12 / 11, all converged |
| 22 | 2940 / 6447 / 613 | 0 | 116 / 245 / 280 | 6 / 10 / 11, all converged |
| 33 | 2904 / 6489 / 607 | 0 | 118 / 247 / 280 | 5 / 11 / 11, all converged |

The table has 280 cells: sums 4–21 without a usable ace and 12–21 with one, × dealer 1–10.

Selected states (seed 11; all seeds are in `comparison.md`):

| State (sum, dealer, ace) | Games | Visits | Model-based | MC | TD(0) |
| --- | ---: | ---: | ---: | ---: | ---: |
| (20, 10, no), frequent | 100 / 1,000 / 10,000 | 6 / 60 / 606 | +0.333 / +0.467 / +0.416 | +0.333 / +0.467 / +0.416 | +0.173 / +0.511 / +0.439 |
| (18, 10, no), frequent | 100 / 1,000 / 10,000 | 6 / 43 / 415 | −0.178 / −0.647 / −0.759 | +0.000 / −0.581 / −0.737 | −0.161 / −0.819 / −0.943 |
| (4, 6, no), rare | 100 / 1,000 / 10,000 | 0 / 1 / 1 | · / −0.620 / −0.693 | · / −1.000 / −1.000 | · / +0.000 / +0.000 |
| (12, 4, ace), rare | 100 / 1,000 / 10,000 | 0 / 0 / 1 | · / · / −0.666 | · / · / −1.000 | · / · / −0.074 |

**Missing and unobserved.** A state never visited by a checkpoint has no estimate in any method. It is shown as
`·`, not as the initial 0 (184 of 280 states are missing after 100 games for seed 11, 37 after 1,000, none after
10,000). The data comes from the fixed policy, so the model only observes the policy's own action: (s, stick)
for sums below 20 and (s, hit) at 20–21 are `unobserved`. They are not needed to evaluate this policy and are
not filled in from game rules. Every logged game is complete, so each nonterminal successor is also acted from
and has a model. No value is therefore affected by missing successor information
(`affected_by_missing_successor` is empty at every checkpoint).

**Differences between methods.**
- At states that always end the game (sticking at 20–21), the model-based value equals the MC average, because
  both average the same final rewards.
- Elsewhere, the model-based value combines the learned transitions with the values of the successors. A state
  seen once, like (4, 6, no), therefore gets an estimate built from many games through its successors (−0.69).
  MC keeps that single noisy return (−1), and TD(0) has moved only 10% from 0 once.
- TD(0) with α = 0.1 is a recency-weighted average. It keeps fluctuating at frequent states (seed 22: +0.094 at
  (20, 10, no) vs +0.417 for MC), and it is pulled strongly toward 0 at rare states.
- With more games the model-based and MC estimates move closer together and agree across seeds, e.g.
  (20, 10, no) ≈ +0.42 to +0.46 after 10,000 games. Rare states stay noisy for all methods.

### Q-learning and baseline evaluation

Training: 50,000 games per seed, α 0.1, γ 1.0. Exploration picks uniformly between stick and hit, and greedy ties
are broken by `random.Random(training seed)`. Evaluation: frozen tables, greedy actions with ties broken by
`random.Random(evaluation seed)`, no exploration, no updates, 10,000 games. The environment is restarted with the
evaluation seed for every policy. Full table: [outputs/q-learning/evaluation.md](outputs/q-learning/evaluation.md).

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | baseline hit < 20 | 1011 | 2962 | 6462 | 576 | 0 | −0.3500 |
| 11 | Q-learning ε = 0.2 | 1011 | 4260 | 4819 | 921 | 0 | −0.0559 |
| 11 | Q-learning ε = 0 | 1011 | 4102 | 4857 | 1041 | 0 | −0.0755 |
| 22 | baseline hit < 20 | 1022 | 2935 | 6481 | 584 | 0 | −0.3546 |
| 22 | Q-learning ε = 0.2 | 1022 | 4209 | 4881 | 910 | 0 | −0.0672 |
| 22 | Q-learning ε = 0 | 1022 | 4120 | 4948 | 932 | 0 | −0.0828 |
| 33 | baseline hit < 20 | 1033 | 2950 | 6496 | 554 | 0 | −0.3546 |
| 33 | Q-learning ε = 0.2 | 1033 | 4211 | 4945 | 844 | 0 | −0.0734 |
| 33 | Q-learning ε = 0 | 1033 | 4232 | 4846 | 922 | 0 | −0.0614 |

There were no cut-offs (100-player-action limit) in training or evaluation, and no games were excluded.

### Plots and learned policies

- Training curves: [outputs/q-learning/training_curves.png](outputs/q-learning/training_curves.png). Solid lines
  are training mean reward per 1,000-game block, including exploratory actions. Dashed lines are frozen greedy
  evaluation and dotted lines the baseline evaluation.
- Per seed and ε, `outputs/q-learning/seed-<seed>/eps-<ε>/`:
  - `tables.md`: greedy hit/stick policy, Q(s, hit), Q(s, stick) and hit/stick visit counts, each separately
    for no usable ace and usable ace;
  - `q_table.csv`: the same data as CSV;
  - `training_blocks.csv`: the block means.

### Explain your results

**Prediction vs control.** Model-based learning learns a model (T̂, R̂) and then computes state values.
MC and TD(0) learn state values directly. All three evaluate the supplied policy and never choose actions.
Q-learning learns action values and chooses actions (ε-greedy in training, greedy when frozen), so it is the only
control method here.

**Terminal updates.** For terminal transitions the continuation is 0 (END), so the target is just the final
reward. Gymnasium still returns an observation at game end, but it is converted to END for the learners. Values
of stick actions and states at 20–21 are learned only from final rewards.

**Usable aces.** With a usable ace a hit cannot bust, so the learned policies hit much higher with an ace. Across the six
tables, soft 17–18 is hit in 16–19 of 20 cells, while hard 17–18 is stick in 18–20 of 20. Usable-ace states are visited far less often, so their values and
policies are noisier.

**Exploration and coverage.**
- With ε = 0.2 every state-action pair keeps being tried. That is why training reward (≈ −0.12 to −0.13 in late
  blocks) stays below the frozen greedy result (−0.056 to −0.073).
- With ε = 0 there is no exploration branch, yet learning still works. All values start at 0 and most true
  values are negative, so after an action loses, the untried action (still 0) becomes greedy and gets tried.
  Random tie-breaking adds more variety. Its training reward is close to its evaluation result because training
  is already greedy.
- Rare states, such as low sums (4–7) and some usable-ace states, have few visits. Their greedy actions are
  unreliable, e.g. occasional "stick" at hard 5–7, which a better-trained policy would not choose.

**Variation across seeds.** Evaluation means range from −0.056 to −0.083. ε = 0.2 was better for seeds 11 and 22,
and ε = 0 for seed 33. The difference between ε settings is about the size of the evaluation noise
(standard error ≈ 0.01 for 10,000 games), so neither setting clearly wins.

**Did Q-learning improve on the baseline?** Yes, for all six frozen tables on all three evaluation seeds. The mean
reward rose from about −0.35 to between −0.056 and −0.083, and wins rose from ≈ 2,950 to ≈ 4,100–4,260 per
10,000 games. The baseline hits up to 19 and busts often. The learned policies stick earlier against weak dealer
cards: hard 13–16 is stick in 8–14 of 20 cells against dealer 2–6, but only in 1–4 of 20 against 7–A. The learned policy is still not guaranteed optimal: finite training leaves noisy decisions in
rarely visited states.
