from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    width: int = 512
    heads: int = 8
    blocks: int = 4
    expansion: int = 4
    slots: int = 900
    concepts: int = 4096
    picks: int = 5
    iterations: int = 1
    prefix: int = 16
    chunk: int = 100
    hold: tuple[int, ...] = ()
    epsilon: float = 0.1
    retrieval: str = "learned"
    memory: bool = True
    shuffle: bool = False

    def __post_init__(self):
        if not self.hold:
            object.__setattr__(
                self, "hold", tuple(2**i for i in reversed(range(self.blocks)))
            )
        if len(self.hold) != self.blocks or min(self.hold) <= 0:
            raise ValueError("one positive duration per block")
        if (
            not 1 <= self.picks <= min(10, self.concepts)
            or not 1 <= self.iterations <= 8
        ):
            raise ValueError("invalid selection or iteration count")
        if not 0 <= self.epsilon <= 1 or self.retrieval not in (
            "learned",
            "random",
            "none",
        ):
            raise ValueError("invalid exploration")
        if (
            min(
                self.width,
                self.heads,
                self.blocks,
                self.slots,
                self.chunk,
                self.prefix,
                self.expansion,
            )
            < 1
            or self.width % self.heads
        ):
            raise ValueError("invalid dimensions")
