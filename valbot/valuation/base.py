from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelResult:
    model: str
    family: str
    value: float | None
    reason: str
    inputs: dict = field(default_factory=dict)

    @classmethod
    def na(cls, model: str, family: str, reason: str) -> "ModelResult":
        return cls(model, family, None, reason, {})

    @classmethod
    def ok(cls, model: str, family: str, value: float, reason: str, **inputs) -> "ModelResult":
        return cls(model, family, value, reason, dict(inputs))
