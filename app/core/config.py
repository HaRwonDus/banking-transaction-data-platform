from pathlib import Path

from pydantic import BaseModel


class Settings(BaseModel):
    project_root: Path = Path(__file__).resolve().parents[2]
    raw_data_dir: Path = project_root / "data" / "raw"
    processed_data_dir: Path = project_root / "data" / "processed"
    samples_data_dir: Path = project_root / "data" / "samples"
    reports_data_dir: Path = project_root / "data" / "processed" / "reports"
    automation_data_dir: Path = project_root / "data" / "processed" / "automation"


settings = Settings()
