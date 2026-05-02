from __future__ import annotations

from pathlib import Path
from typing import Any


class WandbLogger:
    def __init__(
        self,
        project: str,
        entity: str | None = None,
        enabled: bool = True,
    ) -> None:
        self.project = project
        self.entity = entity
        self.enabled = enabled
        self._run = None

    def start(self, config: dict[str, Any]) -> None:
        if not self.enabled:
            return
        try:
            import wandb
        except ModuleNotFoundError:
            self.enabled = False
            return
        try:
            self._run = wandb.init(project=self.project, entity=self.entity, config=config)
        except Exception:
            self.enabled = False
            self._run = None

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        if self._run is None:
            return
        self._run.log(metrics)

    def log_artifact_file(self, file_path: str | Path, artifact_name: str, artifact_type: str, metadata: dict[str, Any] | None = None) -> None:
        if self._run is None:
            return
        try:
            import wandb

            artifact = wandb.Artifact(
                name=artifact_name,
                type=artifact_type,
                metadata=metadata or {},
            )
            artifact.add_file(str(file_path))
            self._run.log_artifact(artifact)
        except Exception:
            return

    def log_artifact_directory(self, directory_path: str | Path, artifact_name: str, artifact_type: str, metadata: dict[str, Any] | None = None) -> None:
        if self._run is None:
            return
        try:
            import wandb

            artifact = wandb.Artifact(
                name=artifact_name,
                type=artifact_type,
                metadata=metadata or {},
            )
            artifact.add_dir(str(directory_path))
            self._run.log_artifact(artifact)
        except Exception:
            return

    def finish(self) -> None:
        if self._run is None:
            return
        self._run.finish()
        self._run = None
