"""The four learning methods, written from scratch.

Every learner sees only observed transitions (state, action, reward, next state).
`END` is the terminal marker: its continuation value is always 0 and it is never
updated. Actions follow Gymnasium: 0 = stick, 1 = hit.
"""
from collections import defaultdict

END = "END"
STICK, HIT = 0, 1
ACTIONS = (STICK, HIT)
ACTION_NAMES = {STICK: "stick", HIT: "hit"}


class ModelBasedLearner:
    """Estimates T(s,a,s') and R(s,a,s') from counts, then evaluates a fixed policy."""

    def __init__(self):
        self.n_sa = defaultdict(int)
        self.n_sas = defaultdict(int)
        self.reward_sum = defaultdict(float)
        self.states = set()

    def observe(self, s, a, r, s2):
        self.n_sa[(s, a)] += 1
        self.n_sas[(s, a, s2)] += 1
        self.reward_sum[(s, a, s2)] += r
        self.states.add(s)
        if s2 != END:
            self.states.add(s2)

    def model(self):
        """{(s, a): [(s2, count, T_hat, R_hat), ...]} for observed pairs only."""
        out = defaultdict(list)
        for (s, a, s2), n in self.n_sas.items():
            out[(s, a)].append((s2, n, n / self.n_sa[(s, a)], self.reward_sum[(s, a, s2)] / n))
        return dict(out)

    def evaluate(self, policy, gamma=1.0, sweeps=None, tol=None, max_sweeps=10_000):
        """Synchronous policy evaluation on the learned model (no max over actions).

        Run exactly `sweeps` sweeps, or until the largest change is below `tol`
        (at most `max_sweeps`). Returns a dict with:
          history   - [V0, V1, ...], each {state: value or None}
          missing   - states whose policy action was never observed (value None)
          affected  - states with a successor in `missing` (that successor counted as 0)
          converged - whether the tolerance was met (None when `sweeps` is fixed)
        """
        model = self.model()
        states = sorted(self.states, key=str)
        missing = {s for s in states if (s, policy(s)) not in model}
        affected = {
            s for s in states if s not in missing
            and any(s2 in missing for s2, *_ in model[(s, policy(s))])
        }

        def value(V, s2):
            return 0.0 if s2 == END or V[s2] is None else V[s2]

        V = {s: (None if s in missing else 0.0) for s in states}
        history, converged, limit = [V], None, sweeps if sweeps is not None else max_sweeps
        for _ in range(limit):
            new = {}
            for s in states:
                if s in missing:
                    new[s] = None
                    continue
                new[s] = sum(t * (r + gamma * value(V, s2)) for s2, _, t, r in model[(s, policy(s))])
            delta = max((abs(new[s] - V[s]) for s in states if s not in missing), default=0.0)
            V = new
            history.append(V)
            if sweeps is None and delta < tol:
                converged = True
                break
        else:
            if sweeps is None:
                converged = False
        return {"history": history, "missing": missing, "affected": affected, "converged": converged}


class EveryVisitMC:
    """Direct evaluation: average the observed return after every visit to a state."""

    def __init__(self, gamma=1.0):
        self.gamma = gamma
        self.return_sum = defaultdict(float)
        self.n = defaultdict(int)

    def process_episode(self, transitions):
        """transitions: [(s, a, r, s2), ...] for one complete game, in order.

        Returns [(s, G), ...] for every visit, in game order."""
        G, visits = 0.0, []
        for s, _a, r, _s2 in reversed(transitions):
            G = r + self.gamma * G
            visits.append((s, G))
        visits.reverse()
        for s, g in visits:
            self.return_sum[s] += g
            self.n[s] += 1
        return visits

    def value(self, s):
        return self.return_sum[s] / self.n[s] if self.n[s] else None


class TD0:
    """TD(0) prediction: V(s) <- V(s) + alpha * (r + gamma * V(s') - V(s))."""

    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha, self.gamma = alpha, gamma
        self.V = defaultdict(float)
        self.n = defaultdict(int)

    def update(self, s, r, s2):
        old = self.V[s]
        next_value = 0.0 if s2 == END else self.V[s2]
        target = r + self.gamma * next_value
        self.V[s] = old + self.alpha * (target - old)
        self.n[s] += 1
        return {"state": s, "old": old, "reward": r, "next_state": s2,
                "next_value": next_value, "target": target, "new": self.V[s]}


class QLearner:
    """Q-learning: Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a)).

    The max runs over both actions, including untried ones still at 0."""

    def __init__(self, alpha=0.1, gamma=1.0, actions=ACTIONS):
        self.alpha, self.gamma, self.actions = alpha, gamma, actions
        self.Q = defaultdict(float)
        self.n = defaultdict(int)

    def max_q(self, s):
        return 0.0 if s == END else max(self.Q[(s, a)] for a in self.actions)

    def update(self, s, a, r, s2):
        old = self.Q[(s, a)]
        next_max = self.max_q(s2)
        target = r + self.gamma * next_max
        self.Q[(s, a)] = old + self.alpha * (target - old)
        self.n[(s, a)] += 1
        return {"state": s, "action": a, "old": old, "reward": r, "next_state": s2,
                "next_max": next_max, "target": target, "new": self.Q[(s, a)]}

    def greedy_actions(self, s):
        """All actions tied for the highest Q-value."""
        best = max(self.Q[(s, a)] for a in self.actions)
        return [a for a in self.actions if self.Q[(s, a)] == best]

    def act(self, s, rng, epsilon=0.0):
        """Epsilon-greedy: explore uniformly with prob. epsilon, else greedy with random tie-break."""
        if epsilon > 0 and rng.random() < epsilon:
            return rng.choice(self.actions)
        return rng.choice(self.greedy_actions(s))
