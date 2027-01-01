import pytest

from reasoner.agent import Scopes
from reasoner.envs.protocol import Action
from reasoner.envs.toy import TASKS, Toy, run


@pytest.mark.parametrize(
    "text",
    [
        "",
        "END x",
        "BEGIN",
        "THINK ",
        "CALL  test",
        "CALL test\nSTOP",
        "RUN bash",
        "WRITE " + "x" * 256,
    ],
)
def test_bad_commands(text):
    with pytest.raises(ValueError):
        Action.parse(text)


def test_commands():
    for text in [
        "THINK ready",
        "CALL test",
        "WRITE inc",
        "PREDICT 4",
        "SUBMIT code",
        "BEGIN test",
        "END",
        "STOP",
        "STOP budget",
    ]:
        assert Action.parse(text).verb == text.split()[0]
    with pytest.raises(ValueError):
        Scopes().apply(0, Action.parse("END"))


def test_bounds(tmp_path):
    for program in [[], ["square"] * 4, ["inc"] * 9, ["open"], ["__import__"]]:
        with pytest.raises(ValueError):
            run(program, 100)
    env = Toy()
    env.reset(1, TASKS[-1])
    target = tmp_path / "forbidden"
    obs, reward, done, _ = env.step(Action.parse(f"CALL touch {target}"))
    assert not target.exists() and obs.feedback == "invalid program"
    assert reward < 0 and not done
    assert env.step(Action.parse("THINK ok"))[2]
    with pytest.raises(ValueError):
        env.step(Action.parse("WRITE inc"))


def test_stop_opportunity(agent):
    from reasoner.envs.toy import stop_gap
    from reasoner.training.rollout import collect

    class Stop(Toy):
        def commands(self):
            return ["STOP"]

    for task, gap in zip(TASKS, [0.98, 0.98, 0.92, 0]):
        ep = collect(agent, Stop(), task, 5)
        assert stop_gap(ep, task, 0.02) == pytest.approx(gap)
