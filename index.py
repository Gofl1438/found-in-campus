import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
from model_loader import IMAGE_MODEL_NAME, TEXT_MODEL_NAME, load_model

# Пути считаются от папки проекта, чтобы скрипт работал из любой текущей директории
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
CACHE_DIR = BASE_DIR / "cache"
ITEMS_FILE = DATA_DIR / "items.json"


def build_index():
    if not ITEMS_FILE.exists():
        raise FileNotFoundError(f"Файл {ITEMS_FILE} не найден.")

    with open(ITEMS_FILE, "r", encoding="utf-8") as f:
        items = json.load(f)

    if not items:
        raise ValueError("Список вещей в items.json пуст.")

    images = []
    texts = []
    for item in items:
        img_path = IMAGES_DIR / item["image"]
        if not img_path.exists():
            raise FileNotFoundError(f"Не найдена картинка: {img_path}")
        images.append(Image.open(img_path).convert("RGB"))
        texts.append(f"{item['title']}. {item['description']}")

    CACHE_DIR.mkdir(exist_ok=True)

    # 1. Визуальные эмбеддинги
    t0 = time.perf_counter()
    print(f"Загрузка {IMAGE_MODEL_NAME} и индексация {len(images)} фото...")
    img_model = load_model(IMAGE_MODEL_NAME)
    img_embeddings = img_model.encode(images, normalize_embeddings=True)
    t_img = time.perf_counter() - t0
    print(f"Фото проиндексированы за {t_img:.2f} сек. Форма: {img_embeddings.shape}")

    # 2. Текстовые эмбеддинги
    t0 = time.perf_counter()
    print(f"Загрузка {TEXT_MODEL_NAME} и индексация {len(texts)} описаний...")
    txt_model = load_model(TEXT_MODEL_NAME)
    txt_embeddings = txt_model.encode(texts, normalize_embeddings=True)
    t_txt = time.perf_counter() - t0
    print(f"Тексты проиндексированы за {t_txt:.2f} сек. Форма: {txt_embeddings.shape}")

    # Сохраняем кэш
    np.save(CACHE_DIR / "image_embeddings.npy", img_embeddings)
    np.save(CACHE_DIR / "text_embeddings.npy", txt_embeddings)
    print("Готово! Векторы сохранены в папку cache/.")


if __name__ == "__main__":
    build_index()