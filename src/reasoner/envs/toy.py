import random
from dataclasses import dataclass

from .protocol import Action, Observation

OPS = {
    "inc": lambda x: x + 1,
    "double": lambda x: x * 2,
    "neg": lambda x: -x,
    "square": lambda x: x * x,
}


def run(program, x):
    if type(x) != int or abs(x) > 100 or not 1 <= len(program) <= 8:
        raise ValueError("resource limit")
    for op in program:
        if op not in OPS:
            raise ValueError("illegal op")
        x = OPS[op](x)
        if abs(x) > 10**9:
            raise ValueError("overflow")
    return x


@dataclass(frozen=True)
class Task:
    id: str
    family: str
    target: tuple[str, ...]
    budget: int = 4


TASKS = [
    Task("inc", "linear", ("inc",)),
    Task("double", "linear", ("double",)),
    Task("hard", "composition", ("neg", "inc", "double", "inc"), 6),
    Task("impossible", "quadratic", ("square", "inc", "double"), 2),
]


class Toy:
    """Only DSL values cross the evaluator boundary. No agent file or shell API."""

    def __init__(self, cost=0.02):
        self.cost = cost

    def reset(self, seed, task):
        self.task = task
        self.left = task.budget
        self.program = []
        self.done = False
        self.tests = random.Random(seed).sample(range(4, 21), 6)
        self.goal = "Stack program for " + ", ".join(
            f"{i}->{run(task.target, i)}" for i in (-1, 2)
        )
        return Observation(self.goal, "empty")

    def commands(self):
        if self.left == 1:
            return ["SUBMIT code", "STOP budget"]
        return [f"WRITE {op}" for op in OPS] + [
            "CALL test",
            "STOP budget",
            "SUBMIT code",
        ]

    def step(self, action: Action):
        if self.done:
            raise ValueError("episode finished")
        self.left -= 1
        score = 0.0
        feedback = ""
        try:
            if action.verb == "WRITE":
                if action.argument not in OPS or len(self.program) >= 8:
                    raise ValueError
                self.program.append(action.argument)
            elif action.verb == "CALL":
                if action.argument != "test":
                    raise ValueError
                feedback = str(run(self.program, 2))
            elif action.verb == "SUBMIT":
                self.done = True
                if action.argument != "code":
                    raise ValueError
                score = sum(
                    run(self.program, i) == run(self.task.target, i) for i in self.tests
                ) / len(self.tests)
                feedback = f"passed {score:.2f}"
            elif action.verb == "STOP":
                self.done = True
        except ValueError:
            feedback = "invalid program"
        self.done |= self.left == 0
        return (
            Observation(self.goal, " ".join(self.program), feedback),
            score - self.cost,
            self.done,
            {"cost": self.cost, "score": score, "remaining": self.left},
        )


class RecallToy(Toy):
    """Show the specification once, then require a delayed write and submission."""

    def commands(self):
        if self.left == self.task.budget:
            return ["THINK remember"]
        if self.left == 1:
            return ["SUBMIT code"]
        return ["WRITE " + op for op in OPS]

    def step(self, action):
        self.goal = "Recall the earlier specification"
        return super().step(action)


RECALL = [Task("recall-" + op, "linear", (op,), 3) for op in ("inc", "double")]


def stop_gap(episode, task, cost):
    """Evaluator only. Best feasible submission value minus stopping now."""
    from itertools import product

    last = episode.steps[-1]
    if not last.menu[last.action].startswith("STOP"):
        return None
    if task.budget > 8:
        raise ValueError("oracle restricted to small budgets")
    env = Toy(cost)
    env.reset(episode.seed, task)
    for row in episode.steps[:-1]:
        env.step(Action.parse(row.menu[row.action]))
    prefix = tuple(env.program)
    best = -cost
    for extra in range(env.left):
        for suffix in product(OPS, repeat=extra):
            try:
                score = sum(
                    run(prefix + suffix, x) == run(task.target, x) for x in env.tests
                ) / len(env.tests)
            except ValueError:
                continue
            best = max(best, score - (extra + 1) * cost)
    return best - last.reward
