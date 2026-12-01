"""Serializable model architecture and exact execution-tiling settings."""
from dataclasses import asdict, dataclass
import math

ARCHITECTURE_ID = "pa-msid-v1"


@dataclass(frozen=True)
class ModelConfig:
    architecture_id: str = ARCHITECTURE_ID
    patch_width: int = 8
    stream_width: int = 256
    blocks: int = 8
    temporal_heads: int = 8
    decomposition_heads: int = 8
    readout_heads: int = 8
    root_seeds: int = 4
    point_seeds: int = 2
    max_lag: int = 3
    fista_steps: int = 5
    clock_tick: float = 1.0
    source_chunk_size: int = 64
    patch_chunk_size: int = 4
    group_batch_size: int | None = None
    head_batch_size: int | None = None
    checkpoint_blocks: bool = True
    checkpoint_decoder: bool = True
    solver_kind: str = "original"
    decomposition_layers: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.architecture_id != ARCHITECTURE_ID:
            raise ValueError(f"Expected architecture {ARCHITECTURE_ID}")
        sizes = (self.patch_width, self.stream_width, self.blocks, self.temporal_heads,
                 self.decomposition_heads, self.readout_heads, self.root_seeds, self.point_seeds,
                 self.max_lag, self.fista_steps, self.source_chunk_size, self.patch_chunk_size)
        if any(type(size) is not int or size <= 0 for size in sizes):
            raise ValueError("Dimensions, heads, lags, steps and chunk sizes must be positive integers")
        if self.solver_kind not in ("original", "shared_huber"):
            raise ValueError("solver_kind must be original or shared_huber")
        if self.decomposition_layers is not None:
            if not isinstance(self.decomposition_layers, (list, tuple)):
                raise ValueError("decomposition_layers must be a sequence of one-based layer indices")
            layers = tuple(self.decomposition_layers)
            if (not layers or any(type(i) is not int or not 1 <= i <= self.blocks for i in layers)
                    or tuple(sorted(set(layers))) != layers):
                raise ValueError("decomposition_layers must contain increasing unique indices in 1..blocks")
            all_layers = tuple(range(1, self.blocks + 1))
            object.__setattr__(self, "decomposition_layers", None if layers == all_layers else layers)
        if self.group_batch_size is not None and (type(self.group_batch_size) is not int or self.group_batch_size < 1):
            raise ValueError("group_batch_size must be None or positive")
        if self.head_batch_size is not None and (type(self.head_batch_size) is not int or self.head_batch_size < 1):
            raise ValueError("head_batch_size must be None or positive")
        if (self.stream_width % 2 or self.stream_width % self.temporal_heads
                or self.stream_width % self.decomposition_heads or self.final_width % self.readout_heads):
            raise ValueError("Dimensions must support sinusoidal pairs and the configured heads")
        if not math.isfinite(self.clock_tick) or self.clock_tick <= 0:
            raise ValueError("clock_tick must be fixed, finite and positive")

    @property
    def final_width(self):
        return 2 * self.stream_width

    @property
    def structural_depth(self):
        return self.blocks if self.decomposition_layers is None else len(self.decomposition_layers)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_checkpoint(cls, config):
        if config.get("architecture_id") != ARCHITECTURE_ID:
            raise ValueError("Missing or incompatible architecture_id")
        return cls(**config)
