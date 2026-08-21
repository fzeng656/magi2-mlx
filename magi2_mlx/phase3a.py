"""Append-safe state/checkpoint helpers for the local Phase 3A-R scan."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Mapping

import numpy as np


def atomic_json(path: str | Path, payload: object) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class Phase3AStateStore:
    """Persist tiny T=3 trajectory states after every completed layer."""
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.report_path = self.output_dir / "phase3a-r.jsonl"
        self.progress_path = self.output_dir / "phase3a-r.progress.json"
        self.states_path = self.output_dir / "phase3a-r.states.npz"

    def load_progress(self) -> dict | None:
        if not self.progress_path.exists():
            return None
        return json.loads(self.progress_path.read_text(encoding="utf-8"))

    def load_states(self) -> dict[str, np.ndarray]:
        with np.load(self.states_path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}

    def append_layer(self, record: Mapping[str, object]) -> None:
        # one write + fsync keeps already-finished rows inspectable under tail -f
        with self.report_path.open("a", encoding="utf-8") as destination:
            destination.write(json.dumps(record, sort_keys=True) + "\n")
            destination.flush()
            os.fsync(destination.fileno())

    def checkpoint(self, *, last_completed_layer: int, states: Mapping[str, np.ndarray], metadata: Mapping[str, object]) -> None:
        temporary = self.states_path.with_suffix(".npz.tmp")
        with temporary.open("wb") as destination:
            np.savez(destination, **states)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, self.states_path)
        atomic_json(self.progress_path, {"last_completed_layer": last_completed_layer,
                                         "states_file": self.states_path.name, **metadata})
