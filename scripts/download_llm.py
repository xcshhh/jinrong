from pathlib import Path

from modelscope import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "models" / "Qwen2.5-0.5B-Instruct"
TARGET.parent.mkdir(parents=True, exist_ok=True)
path = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_dir=str(TARGET))
print(f"Model downloaded to: {path}")
