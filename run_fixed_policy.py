"""Part D (first half): evaluate the fixed policy "hit below 20" on simulated games.

    .venv/Scripts/python run_fixed_policy.py      (Windows)
    .venv/bin/python run_fixed_policy.py          (Linux / macOS)

For seeds 11, 22, 33: deal 10,000 games with Gymnasium, log every step, then feed the
same saved games in the same order to model-based evaluation, every-visit Monte Carlo and
TD(0). Estimates are saved after 100, 1,000 and 10,000 games in outputs/fixed-policy/.
"""
import csv
import json
from pathlib import Path

from blackjack_rl.env import fixed_policy, learner_view, make_env, play_game
from blackjack_rl.learners import ACTION_NAMES, ACTIONS, END, TD0, EveryVisitMC, ModelBasedLearner
from blackjack_rl.tables import all_states, grid, num

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "fixed-policy"
SEEDS = (11, 22, 33)
GAMES = 10_000
CHECKPOINTS = (100, 1_000, 10_000)
GAMMA, ALPHA = 1.0, 0.1
TOL, MAX_SWEEPS = 1e-6, 10_000
METHODS = ("model", "mc", "td")


def collect(seed):
    env = make_env()
    games, cut_offs = [], []
    for g in range(1, GAMES + 1):
        steps, cut = play_game(env, fixed_policy, seed=seed if g == 1 else None)
        (cut_offs if cut else games).append((g, steps))
    env.close()
    return games, cut_offs


def save_log(seed, games, cut_offs, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "game", "step", "player_sum", "dealer_showing", "usable_ace", "action", "reward",
                    "next_player_sum", "next_dealer_showing", "next_usable_ace", "terminated", "cut_off"])
        cut_ids = {g for g, _ in cut_offs}
        for g, steps in sorted(games + cut_offs):
            for i, (s, a, r, obs2, term) in enumerate(steps, 1):
                w.writerow([seed, g, i, *s, a, int(r), *obs2, int(term), int(g in cut_ids)])


def evaluate_seed(seed):
    out = OUT / f"seed-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    games, cut_offs = collect(seed)
    save_log(seed, games, cut_offs, out / "games.csv")

    mb, mc, td = ModelBasedLearner(), EveryVisitMC(GAMMA), TD0(ALPHA, GAMMA)
    rows, md, info = [], [f"# Fixed policy, seed {seed}\n",
                          "Values are estimates of V(s) under hit-below-20. `·` = state not visited yet "
                          "(no estimate; the initial 0 is not shown as an estimate).\n"], {}
    results = {}
    processed = 0
    for g, steps in games:  # cut-off games are excluded from all learners (none expected)
        transitions = [learner_view(st) for st in steps]
        for s, a, r, s2 in transitions:
            mb.observe(s, a, r, s2)
            td.update(s, r, s2)
        mc.process_episode(transitions)
        processed += 1
        if processed in CHECKPOINTS:
            ev = mb.evaluate(fixed_policy, GAMMA, tol=TOL, max_sweeps=MAX_SWEEPS)
            V_model = ev["history"][-1]
            visits = {s: sum(mb.n_sa[(s, a)] for a in ACTIONS) for s in all_states()}
            est = {
                "model": {s: V_model.get(s) if visits[s] else None for s in all_states()},
                "mc": {s: mc.value(s) for s in all_states()},
                "td": {s: td.V[s] if td.n[s] else None for s in all_states()},
            }
            results[processed] = (est, visits)
            info[processed] = {
                "model_sweeps": len(ev["history"]) - 1, "model_converged": ev["converged"],
                "states_visited": sum(1 for v in visits.values() if v),
                "states_missing": sum(1 for v in visits.values() if not v),
                "missing_policy_action": sorted(map(str, ev["missing"])),
                "affected_by_missing_successor": sorted(map(str, ev["affected"])),
            }
            for s in all_states():
                rows.append([processed, *s, visits[s]] + [est[m][s] for m in METHODS])
            md.append(f"\n## After {processed} games\n")
            md.append(f"Model-based evaluation: {info[processed]['model_sweeps']} sweeps, "
                      f"converged = {ev['converged']} (tolerance {TOL}). Visited decision states: "
                      f"{info[processed]['states_visited']} of {len(all_states())}.\n")
            for ace in (0, 1):
                md.append(grid(lambda s: str(visits[s]) if visits[s] else "·", ace, "Visits"))
                for m, title in (("model", "Model-based V"), ("mc", "Monte Carlo V"), ("td", "TD(0) V")):
                    md.append(grid(lambda s, m=m: num(est[m][s], 2), ace, title))

    with open(out / "values.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["games", "player_sum", "dealer_showing", "usable_ace", "visits", "model", "mc", "td"])
        w.writerows(rows)
    # state-action counts after all games; pairs the fixed policy never takes stay unobserved (0)
    with open(out / "state_action_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player_sum", "dealer_showing", "usable_ace", "action", "count", "next_state", "n",
                    "T_hat", "R_hat"])
        model = mb.model()
        for s in all_states():
            for a in ACTIONS:
                if (s, a) not in model:
                    w.writerow([*s, ACTION_NAMES[a], 0, "unobserved", "", "", ""])
                    continue
                for s2, n, t, r in sorted(model[(s, a)], key=str):
                    w.writerow([*s, ACTION_NAMES[a], mb.n_sa[(s, a)], s2 if s2 == END else "/".join(map(str, s2)),
                                n, t, r])
    info["games_used"], info["cut_offs"] = processed, [g for g, _ in cut_offs]
    info["outcomes"] = {k: sum(1 for _, st in games if st[-1][2] == v) for k, v in
                        (("wins", 1), ("losses", -1), ("draws", 0))}
    (out / "summary.json").write_text(json.dumps(info, indent=2))
    (out / "values.md").write_text("\n".join(md), encoding="utf-8")
    return results, info


def compare_states(all_results):
    """Same states for every seed: 3 most and 3 least visited (>= 1 visit) in seed 11 after 10,000 games."""
    est, visits = all_results[SEEDS[0]][GAMES]
    seen = sorted((s for s in visits if visits[s]), key=lambda s: (visits[s], s))
    chosen = [("frequent", s) for s in reversed(seen[-3:])] + [("rare", s) for s in seen[:3]]
    lines = ["# Method comparison at selected states\n",
             "States chosen from seed 11 after 10,000 games: three most and three least visited.\n",
             "| kind | state (sum, dealer, ace) | seed | games | visits | model | MC | TD(0) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for kind, s in chosen:
        for seed in SEEDS:
            for n in CHECKPOINTS:
                e, v = all_results[seed][n]
                lines.append(f"| {kind} | {s} | {seed} | {n} | {v[s]} | " +
                             " | ".join(num(e[m][s]) for m in METHODS) + " |")
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for seed in SEEDS:
        all_results[seed], info = evaluate_seed(seed)
        print(f"seed {seed}: {info['games_used']} games, cut-offs {info['cut_offs']}, {info['outcomes']}, "
              + ", ".join(f"{n}: {info[n]['states_visited']} states, {info[n]['model_sweeps']} sweeps"
                          for n in CHECKPOINTS))
    compare_states(all_results)
    print(f"Saved to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
