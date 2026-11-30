"""Part D (second half): learn actions with Q-learning, then evaluate frozen policies.

    .venv/Scripts/python run_qlearning.py      (Windows)
    .venv/bin/python run_qlearning.py          (Linux / macOS)

Training: seeds 11, 22, 33; 50,000 games each; alpha 0.1, gamma 1.0; epsilon 0.2 and 0.
Exploration picks uniformly between stick and hit; greedy ties are broken by a
random.Random seeded with the training seed. Evaluation: each frozen Q-table and the
fixed baseline play 10,000 new games on seeds 1011, 1022, 1033 (paired with 11, 22, 33),
restarting the environment with the same seed for each policy. Evaluation is greedy,
with no exploration and no updates; ties are broken by random.Random(evaluation seed).
"""
import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from blackjack_rl.env import fixed_policy, make_env, play_game  # noqa: E402
from blackjack_rl.learners import ACTION_NAMES, HIT, STICK, QLearner  # noqa: E402
from blackjack_rl.tables import all_states, grid, num  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "q-learning"
SEEDS = (11, 22, 33)
EVAL_SEEDS = {11: 1011, 22: 1022, 33: 1033}
EPSILONS = (0.2, 0.0)
TRAIN_GAMES, EVAL_GAMES, BLOCK = 50_000, 10_000, 1_000
ALPHA, GAMMA = 0.1, 1.0


def train(seed, epsilon):
    env, rng, q = make_env(), random.Random(seed), QLearner(ALPHA, GAMMA)
    rewards, cut_offs = [], []
    for g in range(1, TRAIN_GAMES + 1):
        steps, cut = play_game(env, lambda s: q.act(s, rng, epsilon), seed=seed if g == 1 else None,
                               on_step=q.update)
        if cut:
            cut_offs.append(g)  # updates already made stay; the game is not a win/loss/draw
        else:
            rewards.append(steps[-1][2])
    env.close()
    return q, rewards, cut_offs


def evaluate(choose, eval_seed):
    env = make_env()
    counts = {"wins": 0, "losses": 0, "draws": 0, "cut_offs": 0}
    total = 0.0
    for g in range(1, EVAL_GAMES + 1):
        steps, cut = play_game(env, choose, seed=eval_seed if g == 1 else None)
        if cut:
            counts["cut_offs"] += 1
            continue
        r = steps[-1][2]
        total += r
        counts["wins" if r > 0 else "losses" if r < 0 else "draws"] += 1
    env.close()
    played = EVAL_GAMES - counts["cut_offs"]
    return {**counts, "mean_reward": total / played}


def frozen_greedy(q, eval_seed):
    rng = random.Random(eval_seed)
    return lambda s: rng.choice(q.greedy_actions(s))


def save_tables(q, out):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "q_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player_sum", "dealer_showing", "usable_ace", "Q_stick", "Q_hit", "n_stick", "n_hit",
                    "greedy"])
        for s in all_states():
            w.writerow([*s, q.Q[(s, STICK)], q.Q[(s, HIT)], q.n[(s, STICK)], q.n[(s, HIT)], policy_symbol(q, s)])

    def q_cell(s, a):
        return num(q.Q[(s, a)], 2) if q.n[(s, a)] else "·"

    md = ["# Q-learning tables\n",
          "Policy: `H` hit, `S` stick, `=` tie between tried values, `·` state never visited "
          "(both actions still at the initial 0). In Q and count tables `·` means the action was never tried.\n"]
    for ace in (0, 1):
        md.append(grid(lambda s: policy_symbol(q, s), ace, "Greedy policy"))
        md.append(grid(lambda s: q_cell(s, HIT), ace, "Q(s, hit)"))
        md.append(grid(lambda s: q_cell(s, STICK), ace, "Q(s, stick)"))
        md.append(grid(lambda s: f"{q.n[(s, HIT)]}/{q.n[(s, STICK)]}", ace, "Visits hit/stick"))
    (out / "tables.md").write_text("\n".join(md), encoding="utf-8")


def policy_symbol(q, s):
    if not q.n[(s, HIT)] and not q.n[(s, STICK)]:
        return "·"
    best = q.greedy_actions(s)
    return "=" if len(best) > 1 else ("H" if best[0] == HIT else "S")


def block_means(rewards):
    return [sum(rewards[i:i + BLOCK]) / len(rewards[i:i + BLOCK]) for i in range(0, len(rewards), BLOCK)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, curves, cut_log = [], {}, []
    for seed in SEEDS:
        eval_seed = EVAL_SEEDS[seed]
        base = evaluate(fixed_policy, eval_seed)
        rows.append([seed, "baseline hit<20", eval_seed, base])
        for eps in EPSILONS:
            q, rewards, cuts = train(seed, eps)
            cut_log.append((seed, eps, cuts))
            out = OUT / f"seed-{seed}" / f"eps-{eps}"
            save_tables(q, out)
            curves[(seed, eps)] = block_means(rewards)
            with open(out / "training_blocks.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["block", "first_game", "last_game", "mean_reward"])
                for i, m in enumerate(curves[(seed, eps)], 1):
                    w.writerow([i, (i - 1) * BLOCK + 1, i * BLOCK, m])
            res = evaluate(frozen_greedy(q, eval_seed), eval_seed)
            rows.append([seed, f"Q-learning eps={eps}", eval_seed, res])
            print(f"seed {seed} eps {eps}: train last-block mean {curves[(seed, eps)][-1]:+.3f}, "
                  f"eval mean {res['mean_reward']:+.4f} (baseline {base['mean_reward']:+.4f}), cut-offs {len(cuts)}")

    header = ["training_seed", "policy", "evaluation_seed", "wins", "losses", "draws", "cut_offs", "mean_reward"]
    with open(OUT / "evaluation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for seed, pol, es, r in rows:
            w.writerow([seed, pol, es, r["wins"], r["losses"], r["draws"], r["cut_offs"], r["mean_reward"]])
    with open(OUT / "evaluation.md", "w", encoding="utf-8") as f:
        f.write("| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | "
                "Mean reward |\n| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n")
        for seed, pol, es, r in rows:
            f.write(f"| {seed} | {pol} | {es} | {r['wins']} | {r['losses']} | {r['draws']} | {r['cut_offs']} | "
                    f"{r['mean_reward']:+.4f} |\n")
        f.write("\nTraining cut-offs (100-action limit): " +
                "; ".join(f"seed {s} eps {e}: {len(c)}" for s, e, c in cut_log) + "\n")
    plot(curves, rows)
    print(f"Saved to {OUT.relative_to(ROOT)}/")


def plot(curves, rows):
    evals = {(seed, pol): r["mean_reward"] for seed, pol, _, r in rows}
    colors = {11: "tab:blue", 22: "tab:orange", 33: "tab:green"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, eps in zip(axes, EPSILONS):
        for seed in SEEDS:
            ys = curves[(seed, eps)]
            xs = [(i + 1) * BLOCK for i in range(len(ys))]
            ax.plot(xs, ys, color=colors[seed], lw=1.3, label=f"training, seed {seed}")
            ax.axhline(evals[(seed, f"Q-learning eps={eps}")], color=colors[seed], ls="--", lw=1.2,
                       label=f"frozen greedy eval, seed {EVAL_SEEDS[seed]}")
            ax.axhline(evals[(seed, "baseline hit<20")], color=colors[seed], ls=":", lw=1.2,
                       label=f"baseline eval, seed {EVAL_SEEDS[seed]}")
        ax.set_title(f"Q-learning, epsilon = {eps}")
        ax.set_xlabel("training games (end of 1,000-game block)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean reward")
    axes[1].legend(fontsize=7.5, loc="lower right", ncol=1)
    fig.suptitle("Training mean reward per 1,000 games (solid) vs evaluation on 10,000 new games (dashed / dotted)")
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
