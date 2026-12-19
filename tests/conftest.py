import sys
from pathlib import Path

# Make training/pipeline.py importable as `import pipeline`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
