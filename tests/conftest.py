import sys
from pathlib import Path

# Корень проекта в sys.path, чтобы тесты импортировали search.py и model_loader.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
