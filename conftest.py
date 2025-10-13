import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT
if ROOT.name == "tests":
    PARENT = ROOT.parent

if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))
