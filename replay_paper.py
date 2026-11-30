"""Part C: reproduce the paper calculations on the supplied fixed histories.

    python replay_paper.py

Reads data/paper-games.csv and data/states.csv, runs the four methods with the
prescribed settings, prints every step and writes outputs/paper-replay/.
Paper values from the scanned sheets are in paper/paper-results.csv; the
comparison table is written to outputs/paper-replay/comparison.md.
"""
import csv
import sys
from fractions import Fraction
from pathlib import Path

from blackjack_rl.learners import (ACTION_NAMES, ACTIONS, END, HIT, STICK, EveryVisitMC,
                                   ModelBasedLearner, QLearner, TD0)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "paper-replay"
GAMMA, ALPHA = 1.0, 0.1
MODEL_SWEEPS, TD_PASSES, Q_PASSES = 2, 2, 2
TOLERANCE = 1e-6  # paper values are written to at most 5 decimals or as exact fractions


def fmt(x):
    if x is None:
        return "missing"
    return f"{x:.10g}" if isinstance(x, float) else str(x)


def load_states():
    with open(ROOT / "data" / "states.csv", newline="") as f:
        return {row["label"]: (int(row["player_sum"]), int(row["dealer_showing"]), int(row["usable_ace"]))
                for row in csv.DictReader(f)}


def load_games():
    games = {}
    with open(ROOT / "data" / "paper-games.csv", newline="") as f:
        for row in csv.DictReader(f):
            terminated = row["terminated"].strip().lower() == "true"
            if terminated != (row["next_state"] == END):
                raise ValueError(f"terminated flag disagrees with next_state in {row}")
            games.setdefault(int(row["game"]), []).append(
                (row["state"], int(row["action"]), float(row["reward"]), row["next_state"]))
    return [games[g] for g in sorted(games)]


def policy_for(states):
    """Fixed policy: hit below 20, stick at 20 or 21."""
    return lambda s: HIT if states[s][0] < 20 else STICK


def write_csv(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    states, games = load_states(), load_games()
    labels = sorted(states)
    policy = policy_for(states)
    log_lines = []
    results = {}  # (method, item, step) -> program value

    def say(line=""):
        print(line)
        log_lines.append(line)

    say(f"HW7 Part C - fixed-history replay   gamma={GAMMA}  alpha={ALPHA}")
    say("States: " + ", ".join(f"{s}=(sum {v[0]}, dealer {v[1]}, usable ace {'yes' if v[2] else 'no'})"
                               for s, v in states.items()))
    say("Policy: " + ", ".join(f"{s}:{ACTION_NAMES[policy(s)]}" for s in labels))
    say(f"Games: {len(games)}, transitions: {sum(map(len, games))}")

    # 1. Model-based learning ------------------------------------------------------
    say("\n=== 1. Model-based learning ===")
    mb = ModelBasedLearner()
    for game in games:
        for s, a, r, s2 in game:
            mb.observe(s, a, r, s2)
    model = mb.model()
    rows = []
    say(f"{'(s,a)':<11}{'N(s,a)':>7}  {'s2':<4}{'N(s,a,s2)':>10}{'T_hat':>15}{'R_hat':>8}")
    for (s, a) in sorted(model, key=str):
        for s2, n, t, r in sorted(model[(s, a)], key=str):
            say(f"{s + ',' + ACTION_NAMES[a]:<11}{mb.n_sa[(s, a)]:>7}  {s2:<4}{n:>10}{fmt(t):>15}{fmt(r):>8}")
            rows.append([s, ACTION_NAMES[a], mb.n_sa[(s, a)], s2, n, t, r])
            pair = f"{s},{ACTION_NAMES[a]},{s2}"
            results[("model", f"T({pair})", "counts")] = t
            results[("model", f"R({pair})", "counts")] = r
        results[("model", f"N({s},{ACTION_NAMES[a]})", "counts")] = mb.n_sa[(s, a)]
    write_csv("model_counts.csv", ["state", "action", "n_sa", "next_state", "n_sas", "T_hat", "R_hat"], rows)
    unobserved = [f"({s},{ACTION_NAMES[a]})" for s in labels for a in ACTIONS if (s, a) not in model]
    say("Unobserved pairs (no model): " + ", ".join(unobserved))

    ev = mb.evaluate(policy, GAMMA, sweeps=MODEL_SWEEPS)
    say(f"\n{'sweep':<7}" + "".join(f"{s:>15}" for s in labels))
    rows = []
    for k, V in enumerate(ev["history"]):
        say(f"V{k:<6}" + "".join(f"{fmt(V[s]):>15}" for s in labels))
        rows.append([k] + [V[s] for s in labels])
        if k:
            for s in labels:
                results[("model", f"V({s})", f"sweep {k}")] = V[s]
    write_csv("model_values.csv", ["sweep"] + labels, rows)
    say(f"Missing values: {sorted(ev['missing']) or 'none'}; affected by missing successors: "
        f"{sorted(ev['affected']) or 'none'}")

    # 2. Direct evaluation (every-visit Monte Carlo) -----------------------------------
    say("\n=== 2. Direct evaluation (every-visit Monte Carlo), one pass ===")
    mc = EveryVisitMC(GAMMA)
    rows = []
    for g, game in enumerate(games, 1):
        for s, G in mc.process_episode(game):
            say(f"game {g}: visit {s}  return G = {fmt(G)}")
            rows.append([g, s, G])
    write_csv("mc_returns.csv", ["game", "state", "return"], rows)
    say(f"\n{'state':<7}{'N':>4}{'sum':>8}{'V':>14}")
    rows = []
    for s in labels:
        say(f"{s:<7}{mc.n[s]:>4}{fmt(mc.return_sum[s]):>8}{fmt(mc.value(s)):>14}")
        rows.append([s, mc.n[s], mc.return_sum[s], mc.value(s)])
        results[("mc", f"N({s})", "pass 1")] = mc.n[s]
        results[("mc", f"V({s})", "pass 1")] = mc.value(s)
    write_csv("mc_values.csv", ["state", "n", "return_sum", "value"], rows)

    # 3. TD(0) -----------------------------------------------------------------------
    say(f"\n=== 3. TD(0), {TD_PASSES} passes, values kept between games and passes ===")
    td = TD0(ALPHA, GAMMA)
    rows, u = [], 0
    say(f"{'#':>3} {'pass':>4} {'game':>4} {'step':>4}  {'s->s2':<9}{'old':>10}{'r':>5}{'V(s2)':>10}"
        f"{'target':>10}{'new':>12}")
    for p in range(1, TD_PASSES + 1):
        for g, game in enumerate(games, 1):
            for step, (s, _a, r, s2) in enumerate(game, 1):
                u += 1
                d = td.update(s, r, s2)
                say(f"{u:>3} {p:>4} {g:>4} {step:>4}  {s + '->' + s2:<9}{fmt(d['old']):>10}{fmt(r):>5}"
                    f"{fmt(d['next_value']):>10}{fmt(d['target']):>10}{fmt(d['new']):>12}")
                rows.append([u, p, g, step, s, s2, d["old"], r, d["next_value"], d["target"], d["new"]])
                results[("td", f"V({s})", f"update {u}")] = d["new"]
        say(f"after pass {p}: " + ", ".join(f"{s}={fmt(td.V[s])}" for s in labels))
        for s in labels:
            results[("td", f"V({s})", f"after pass {p}")] = td.V[s]
    write_csv("td_updates.csv", ["update", "pass", "game", "step", "state", "next_state", "old", "reward",
                                 "next_value", "target", "new"], rows)

    # 4. Q-learning ---------------------------------------------------------------------
    say(f"\n=== 4. Q-learning, fresh zero table, {Q_PASSES} passes ===")
    ql = QLearner(ALPHA, GAMMA)
    rows, u = [], 0
    say(f"{'#':>3} {'pass':>4} {'game':>4} {'step':>4}  {'(s,a)->s2':<14}{'old':>10}{'r':>5}{'maxQ(s2)':>10}"
        f"{'target':>10}{'new':>12}")
    for p in range(1, Q_PASSES + 1):
        for g, game in enumerate(games, 1):
            for step, (s, a, r, s2) in enumerate(game, 1):
                u += 1
                d = ql.update(s, a, r, s2)
                sa = f"({s},{ACTION_NAMES[a]})->{s2}"
                say(f"{u:>3} {p:>4} {g:>4} {step:>4}  {sa:<14}{fmt(d['old']):>10}{fmt(r):>5}"
                    f"{fmt(d['next_max']):>10}{fmt(d['target']):>10}{fmt(d['new']):>12}")
                rows.append([u, p, g, step, s, ACTION_NAMES[a], s2, d["old"], r, d["next_max"], d["target"],
                             d["new"]])
                results[("q", f"Q({s},{ACTION_NAMES[a]})", f"update {u}")] = d["new"]
    write_csv("q_updates.csv", ["update", "pass", "game", "step", "state", "action", "next_state", "old",
                                "reward", "next_max", "target", "new"], rows)
    say(f"\n{'state':<7}{'Q(hit)':>12}{'Q(stick)':>12}{'visits hit/stick':>18}  greedy")
    rows = []
    for s in labels:
        greedy = ql.greedy_actions(s)
        g_name = "tie" if len(greedy) > 1 else ACTION_NAMES[greedy[0]]
        tried = {a: ql.n[(s, a)] for a in ACTIONS}
        say(f"{s:<7}{fmt(ql.Q[(s, HIT)]):>12}{fmt(ql.Q[(s, STICK)]):>12}{tried[HIT]:>9}/{tried[STICK]:<8}  {g_name}"
            + ("   (untried action at initial 0)" if 0 in tried.values() else ""))
        rows.append([s, ql.Q[(s, HIT)], ql.Q[(s, STICK)], tried[HIT], tried[STICK], g_name])
        for a in ACTIONS:
            results[("q", f"Q({s},{ACTION_NAMES[a]})", "final")] = ql.Q[(s, a)]
        results[("q", f"greedy({s})", "final")] = g_name
    write_csv("q_final.csv", ["state", "Q_hit", "Q_stick", "visits_hit", "visits_stick", "greedy"], rows)

    # Final tables side by side -------------------------------------------------------------
    say("\n=== Final state values (V) ===")
    say(f"{'state':<7}{'model V2':>15}{'MC':>15}{'TD(0)':>15}{'max_a Q':>15}")
    rows = []
    for s in labels:
        vals = [ev["history"][-1][s], mc.value(s), td.V[s], ql.max_q(s)]
        say(f"{s:<7}" + "".join(f"{fmt(v):>15}" for v in vals))
        rows.append([s] + vals)
    write_csv("final_values.csv", ["state", "model_V2", "mc", "td", "q_max"], rows)

    # Paper versus program ---------------------------------------------------------------------
    comparison = compare(results)
    say(f"\n=== Paper vs program: {sum(r[6] == 'match' for r in comparison)} match, "
        f"{sum(r[6] == 'MISMATCH' for r in comparison)} mismatch, "
        f"{sum(r[6] == 'not on paper' for r in comparison)} not on paper ===")
    for r in comparison:
        if r[6] == "MISMATCH":
            say(f"MISMATCH {r[0]} {r[1]} {r[2]}: paper {r[3]}, program {r[4]}, difference {r[5]}")
    (OUT / "replay.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"\nSaved outputs to {OUT.relative_to(ROOT)}/")


def parse_paper(text):
    try:
        return float(Fraction(text))
    except ValueError:
        return text  # e.g. greedy action names


def compare(results):
    paper = {}
    with open(ROOT / "paper" / "paper-results.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            paper[(row["method"], row["item"], row["step"])] = (row["paper_value"], row["note"])
    unknown = set(paper) - set(results)
    if unknown:
        sys.exit(f"paper-results.csv has keys the program does not produce: {sorted(unknown)}")
    rows = []
    for key, prog in results.items():
        if key not in paper:
            rows.append([*key, "", fmt(prog), "", "not on paper", ""])
            continue
        text, note = paper[key]
        value = parse_paper(text)
        if isinstance(value, str) or isinstance(prog, str):
            diff, ok = "", str(value) == str(prog)
        else:
            diff = prog - value
            ok = abs(diff) <= TOLERANCE
            diff = fmt(diff)
        rows.append([*key, text, fmt(prog), diff, "match" if ok else "MISMATCH", note])
    header = ["method", "state / state-action", "sweep / pass / update", "paper", "program", "difference",
              "status", "explanation"]
    write_csv("comparison.csv", header, rows)
    with open(OUT / "comparison.md", "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(header) + " |\n|" + " --- |" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(c) for c in r) + " |\n")
    return rows


if __name__ == "__main__":
    main()
