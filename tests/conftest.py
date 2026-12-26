import os
import shutil
import sys
import tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp(prefix="tyche_test_")
os.environ["TYCHE_HOME"] = _tmp
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if (ROOT / "assets").exists():
    shutil.copytree(ROOT / "assets", Path(_tmp) / "assets", dirs_exist_ok=True)
if (ROOT / "models_store").exists():
    shutil.copytree(ROOT / "models_store", Path(_tmp) / "models_store", dirs_exist_ok=True)
