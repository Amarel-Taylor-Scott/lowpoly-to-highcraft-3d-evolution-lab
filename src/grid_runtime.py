"""Configuration settings grid runtime with parameter bounds, lifecycle ledger, and boundary auto-expansion."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class NodeParameter:
    """Declarative specification for one tunable axis in a multi-dimensional settings grid."""

    name: str
    kind: str
    default: Any
    unit: str
    expandable: bool = False
    low: Optional[float] = None
    high: Optional[float] = None
    values: Tuple[Any, ...] = field(default_factory=tuple)


class ParameterBounds:
    """Runtime validation, clamping, and boundary auto-expansion for settings grid axes."""

    def __init__(self, parameters: Mapping[str, NodeParameter], expansion_factor: float) -> None:
        self._parameters: Dict[str, NodeParameter] = dict(parameters)
        self._expansion_factor: float = float(expansion_factor)

    @property
    def parameters(self) -> Dict[str, NodeParameter]:
        return dict(self._parameters)

    def clamp_value(self, name: str, raw_value: Any) -> Any:
        spec = self._parameters[name]
        if spec.kind == "boolean":
            return bool(raw_value)
        if spec.kind == "choice":
            if raw_value not in spec.values:
                raise ValueError(f"Value {raw_value!r} outside choice axis {name}: {spec.values!r}")
            return raw_value
        if spec.kind == "integer_range":
            val_int = int(raw_value)
            if spec.low is not None and val_int < int(spec.low):
                return int(spec.low)
            if spec.high is not None and val_int > int(spec.high):
                return int(spec.high)
            return val_int
        if spec.kind == "float_range":
            val_flt = float(raw_value)
            if spec.low is not None and val_flt < float(spec.low):
                return float(spec.low)
            if spec.high is not None and val_flt > float(spec.high):
                return float(spec.high)
            return val_flt
        raise ValueError(f"Unsupported axis kind {spec.kind!r} for {name}")

    def expand_boundary_if_saturated(self, name: str, observed_optimum: float) -> Tuple[NodeParameter, bool]:
        spec = self._parameters[name]
        if not spec.expandable or spec.kind not in ("integer_range", "float_range"):
            return spec, False
        low = spec.low
        high = spec.high
        expanded = False
        if high is not None and observed_optimum >= float(high):
            high = float(high) * self._expansion_factor
            if spec.kind == "integer_range":
                high = float(int(round(high)))
            expanded = True
        elif low is not None and observed_optimum <= float(low) and float(low) > 0.0:
            low = float(low) / self._expansion_factor
            if spec.kind == "integer_range":
                low = float(max(1, int(round(low))))
            expanded = True
        if not expanded:
            return spec, False
        updated = NodeParameter(
            name=spec.name,
            kind=spec.kind,
            default=spec.default,
            unit=spec.unit,
            expandable=spec.expandable,
            low=low,
            high=high,
            values=spec.values,
        )
        return updated, True


@dataclass
class GridLedgerEntry:
    """Lifecycle record tracking one resolved configuration cell."""

    cell_id: str
    regime_id: str
    generation: int
    state: str
    history: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)


class GridLedger:
    """Fail-closed lifecycle state machine for configuration cells."""

    def __init__(self, lifecycle_states: Sequence[str], sha_prefix_len: int) -> None:
        self._states: Tuple[str, ...] = tuple(lifecycle_states)
        self._state_index: Dict[str, int] = {state: idx for idx, state in enumerate(self._states)}
        self._sha_prefix_len: int = int(sha_prefix_len)
        self._entries: Dict[str, GridLedgerEntry] = {}

    def compute_cell_id(self, regime_id: str, generation: int, axes_values: Mapping[str, Any]) -> str:
        payload = {
            "regime_id": regime_id,
            "generation": generation,
            "axes": dict(axes_values),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        return digest[: self._sha_prefix_len]

    def register(self, cell_id: str, regime_id: str, generation: int) -> GridLedgerEntry:
        initial_state = self._states[0]
        entry = GridLedgerEntry(
            cell_id=cell_id,
            regime_id=regime_id,
            generation=generation,
            state=initial_state,
            history=[initial_state],
        )
        self._entries[cell_id] = entry
        return entry

    def advance(self, cell_id: str, next_state: str, evidence: Optional[Mapping[str, Any]] = None) -> GridLedgerEntry:
        if cell_id not in self._entries:
            raise KeyError(f"Unknown configuration cell_id: {cell_id}")
        entry = self._entries[cell_id]
        if next_state not in self._state_index:
            raise ValueError(f"Unknown lifecycle state: {next_state}")
        current_idx = self._state_index[entry.state]
        next_idx = self._state_index[next_state]
        if next_idx != current_idx + 1:
            raise ValueError(
                f"Illegal lifecycle transition for cell {cell_id}: {entry.state} -> {next_state}"
            )
        entry.state = next_state
        entry.history.append(next_state)
        if evidence is not None:
            entry.evidence[next_state] = dict(evidence)
        return entry

    def state_of(self, cell_id: str) -> str:
        return self._entries[cell_id].state

    def snapshot(self) -> Dict[str, Any]:
        return {
            "lifecycle_states": list(self._states),
            "cells": {
                cid: {
                    "cell_id": e.cell_id,
                    "regime_id": e.regime_id,
                    "generation": e.generation,
                    "state": e.state,
                    "history": list(e.history),
                    "evidence": copy.deepcopy(e.evidence),
                }
                for cid, e in sorted(self._entries.items())
            },
        }


class OperationCostLedger:
    """Empirical runtime, byte footprint, and quality score ledger per grid cell."""

    def __init__(self) -> None:
        self._records: List[Dict[str, Any]] = []

    def record(
        self,
        cell_id: str,
        operation_id: str,
        duration_sec: float,
        output_bytes: int,
        score_0_100: float,
    ) -> Dict[str, Any]:
        entry = {
            "cell_id": cell_id,
            "operation_id": operation_id,
            "duration_sec": float(duration_sec),
            "output_bytes": int(output_bytes),
            "score_0_100": float(score_0_100),
        }
        self._records.append(entry)
        return entry

    def records(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self._records)


class NodeGrid:
    """Multi-dimensional declarative configuration settings grid with constraint verification."""

    def __init__(self, raw_spec: Mapping[str, Any], source_path: Optional[Path] = None) -> None:
        self._raw: Dict[str, Any] = copy.deepcopy(dict(raw_spec))
        self.source_path: Optional[Path] = source_path
        self.schema_id: str = str(self._raw["schema_id"])
        self.schema_version: str = str(self._raw["schema_version"])
        self.generation: int = int(self._raw["generation"])
        self.default_regime: str = str(self._raw["default_regime"])
        self.constants: Dict[str, Any] = copy.deepcopy(self._raw["constants"])
        axes_map: Dict[str, NodeParameter] = {}
        for name, spec in self._raw["axes"].items():
            axes_map[name] = NodeParameter(
                name=name,
                kind=str(spec["kind"]),
                default=spec["default"],
                unit=str(spec["unit"]),
                expandable=bool(spec.get("expandable", False)),
                low=spec.get("low"),
                high=spec.get("high"),
                values=tuple(spec.get("values", ())),
            )
        self.bounds = ParameterBounds(
            axes_map,
            expansion_factor=float(self.constants["boundary_expansion_factor"]),
        )
        self.ledger = GridLedger(
            lifecycle_states=self._raw["lifecycle_states"],
            sha_prefix_len=int(self.constants["sha_hex_prefix_len"]),
        )
        self.cost_ledger = OperationCostLedger()

    @classmethod
    def from_file(cls, path: Path) -> "NodeGrid":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(raw, source_path=path)

    def _validate_constraints(self, resolved_axes: Mapping[str, Any]) -> None:
        for rule in self._raw["constraints"]:
            kind = rule["kind"]
            if kind == "ratio_equal":
                lhs = int(resolved_axes[rule["numerator"]]) * int(rule["target_denominator"])
                rhs = int(resolved_axes[rule["denominator"]]) * int(rule["target_numerator"])
                if lhs != rhs:
                    raise ValueError(f"Constraint failed: {rule['id']} ({lhs} != {rhs})")
            elif kind == "less_than":
                left_val = float(resolved_axes[rule["left"]])
                right_val = float(resolved_axes[rule["right"]])
                if not (left_val < right_val):
                    raise ValueError(f"Constraint failed: {rule['id']} ({left_val} >= {right_val})")
            else:
                raise ValueError(f"Unsupported constraint kind: {kind}")

    def resolve_cell(
        self,
        regime_id: Optional[str] = None,
        extra_overrides: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        target_regime = regime_id if regime_id is not None else self.default_regime
        regimes = self._raw["regimes"]
        if target_regime not in regimes:
            raise KeyError(f"Unknown configuration regime: {target_regime}")
        overrides = dict(regimes[target_regime].get("overrides", {}))
        if extra_overrides is not None:
            overrides.update(extra_overrides)
        resolved_axes: Dict[str, Any] = {}
        for name, spec in self.bounds.parameters.items():
            raw_val = overrides.get(name, spec.default)
            resolved_axes[name] = self.bounds.clamp_value(name, raw_val)
        self._validate_constraints(resolved_axes)
        cell_id = self.ledger.compute_cell_id(target_regime, self.generation, resolved_axes)
        self.ledger.register(cell_id, target_regime, self.generation)
        return {
            "cell_id": cell_id,
            "schema_id": self.schema_id,
            "schema_version": self.schema_version,
            "generation": self.generation,
            "regime_id": target_regime,
            "axes": resolved_axes,
            "constants": copy.deepcopy(self.constants),
            "outputs": copy.deepcopy(self._raw["outputs"]),
            "generations": copy.deepcopy(self._raw["generations"]),
            "mesh_profile": copy.deepcopy(self._raw["mesh_profile"]),
            "texture_profile": copy.deepcopy(self._raw["texture_profile"]),
            "critic_profile": copy.deepcopy(self._raw["critic_profile"]),
            "render_profile": copy.deepcopy(self._raw["render_profile"]),
            "audio_profile": copy.deepcopy(self._raw["audio_profile"]),
            "studio_profile": copy.deepcopy(self._raw["studio_profile"]),
            "playwright_profile": copy.deepcopy(self._raw["playwright_profile"]),
        }

    def expand_axis_generation(self, axis_name: str, observed_optimum: float) -> "NodeGrid":
        updated_param, expanded = self.bounds.expand_boundary_if_saturated(axis_name, observed_optimum)
        if not expanded:
            return self
        next_raw = copy.deepcopy(self._raw)
        next_raw["generation"] = self.generation + 1
        next_raw["axes"][axis_name]["low"] = updated_param.low
        next_raw["axes"][axis_name]["high"] = updated_param.high
        return NodeGrid(next_raw, source_path=self.source_path)


def default_grid_path(repo_root: Optional[Path] = None) -> Path:
    base = repo_root if repo_root is not None else Path(__file__).resolve().parent.parent
    return base / "config" / "settings_grid.json"


def resolve_grid_profile(
    regime_id: Optional[str] = None,
    grid_path: Optional[Path] = None,
    extra_overrides: Optional[Mapping[str, Any]] = None,
) -> Tuple[NodeGrid, Dict[str, Any]]:
    path = grid_path if grid_path is not None else default_grid_path()
    grid = NodeGrid.from_file(path)
    cell = grid.resolve_cell(regime_id=regime_id, extra_overrides=extra_overrides)
    return grid, cell
