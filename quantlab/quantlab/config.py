from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class VolatilityConfig:
    p: int = 1
    o: int = 1                 # término asimétrico GJR (0 = GARCH puro)
    q: int = 1
    dist: str = "t"            # "normal" | "t" | "skewt"
    scale: float = 100.0       # rentabilidades en % para estabilidad numérica
    bootstrap_reps: int = 1000


@dataclass
class EventsConfig:
    threshold: float = 2.0     # |z| > threshold con z = r / sigma_GARCH(t|t-1)
    decays: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0)   # en 1/días
    jitter_seed: int = 7       # desempate de eventos dentro del mismo día


@dataclass
class SymbolicConfig:
    niterations: int = 40
    maxsize: int = 20
    binary_operators: tuple[str, ...] = ("+", "-", "*", "/")
    unary_operators: tuple[str, ...] = ("exp", "log", "sqrt", "abs")
    max_rows: int = 2000       # submuestra para acotar el tiempo de PySR
    random_state: int = 0


@dataclass
class UncertaintyConfig:
    confidence_level: float = 0.9
    calib_fraction: float = 0.25   # fracción final del train usada para conformalizar
    n_resamplings: int = 20        # EnbPI / ACI
    aci_gamma: float = 0.01
    update_every: int = 5          # cada cuántos días se actualizan los residuos ACI


@dataclass
class PipelineConfig:
    horizon: int = 5               # objetivo: varianza realizada media de t+1..t+h
    test_fraction: float = 0.3
    seed: int = 42
    volatility: VolatilityConfig = field(default_factory=VolatilityConfig)
    events: EventsConfig = field(default_factory=EventsConfig)
    symbolic: SymbolicConfig = field(default_factory=SymbolicConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)

    def to_dict(self) -> dict:
        return asdict(self)
