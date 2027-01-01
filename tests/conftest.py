import pytest
import torch

from reasoner.agent import Agent
from reasoner.config import Config

torch.set_num_threads(1)


@pytest.fixture
def config():
    return Config(
        width=16,
        heads=2,
        blocks=3,
        slots=5,
        chunk=23,
        iterations=2,
        prefix=4,
        concepts=6,
        picks=3,
        hold=(8, 6, 1),
    )


@pytest.fixture
def agent(config):
    torch.manual_seed(7)
    return Agent(config, temperature=10.0)
