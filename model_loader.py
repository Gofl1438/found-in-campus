from pathlib import Path

# Папка с локальными моделями (формат кэша Hugging Face: models--<org>--<name>/snapshots/...)
MODELS_DIR = Path(__file__).resolve().parent / "models"

IMAGE_MODEL_NAME = "sentence-transformers/clip-ViT-B-32"
TEXT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def is_model_local(model_name: str) -> bool:
    """Проверяет, лежит ли модель в папке models/."""
    snapshots = MODELS_DIR / f"models--{model_name.replace('/', '--')}" / "snapshots"
    return snapshots.is_dir() and any(snapshots.iterdir())


def load_model(model_name: str):
    """Загружает модель из models/ без интернета; если её там нет — один раз скачивает туда же."""
    # Импорт внутри функции: модули проекта (и тесты с заглушками) не тянут torch при импорте
    from sentence_transformers import SentenceTransformer

    local = is_model_local(model_name)
    return SentenceTransformer(
        model_name,
        cache_folder=str(MODELS_DIR),
        local_files_only=local,
    )
