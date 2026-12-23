"""Local source layout and the identical layout inside the cloud bundle."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "kora_150m"
RS = HERE.parent / "kora" / "kora_rs"
if not RS.is_dir():
    RS = HERE.parent / "kora_rs"

for directory in (BASE, RS):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
