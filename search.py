import json
import os
import threading
import time
import uuid
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from model_loader import IMAGE_MODEL_NAME, TEXT_MODEL_NAME, load_model

# Пути считаются от папки проекта, чтобы скрипт работал из любой текущей директории
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
CACHE_DIR = BASE_DIR / "cache"
ITEMS_FILE = DATA_DIR / "items.json"
IMG_EMB_FILE = CACHE_DIR / "image_embeddings.npy"
TXT_EMB_FILE = CACHE_DIR / "text_embeddings.npy"

# Максимальная длинная сторона фото, которое сохраняется в базу
MAX_IMAGE_SIDE = 960


def _save_npy_atomic(path: Path, array: np.ndarray):
    """Сохраняет массив через временный файл, чтобы при сбое не испортить кэш."""
    tmp_path = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp_path, array)
    os.replace(tmp_path, path)


def _save_json_atomic(path: Path, data):
    """Сохраняет JSON через временный файл, чтобы при сбое не испортить базу."""
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


class SearchError(Exception):
    """Понятная ошибка для показа пользователю в интерфейсе."""


class FoundItemsSearcher:
    def __init__(self):
        # Очередь запросов: Streamlit обслуживает каждого пользователя в своём потоке,
        # а объект поиска у всех общий. Блокировка пропускает к моделям и к базе
        # по одному запросу за раз — остальные ждут своей очереди. Это защищает от
        # гонок (два добавления одновременно потеряли бы одну вещь) и от того, что
        # поиск прочитает базу посреди её обновления.
        self._queue_lock = threading.Lock()
        self._load_index()
        self._load_models()

    def _encode(self, model, data, what: str):
        """Вызов модели с понятной ошибкой для пользователя, если модель не справилась."""
        try:
            return model.encode(data, normalize_embeddings=True)
        except Exception as e:
            raise SearchError(f"Модель не смогла обработать {what}: {e}. Попробуйте ещё раз или перезапустите сервис.")

    def _load_index(self):
        img_emb_path = IMG_EMB_FILE
        txt_emb_path = TXT_EMB_FILE

        if not ITEMS_FILE.exists() or not img_emb_path.exists() or not txt_emb_path.exists():
            raise SearchError("Индекс не найден. Сначала запустите python index.py.")

        with open(ITEMS_FILE, "r", encoding="utf-8") as f:
            self.items = json.load(f)

        self.img_embeddings = np.load(img_emb_path)
        self.txt_embeddings = np.load(txt_emb_path)

        if len(self.items) != len(self.img_embeddings) or len(self.items) != len(self.txt_embeddings):
            raise SearchError("База и кэш эмбеддингов рассинхронизированы. Перезапустите python index.py.")

    def _load_models(self):
        try:
            self.img_model = load_model(IMAGE_MODEL_NAME)
            self.txt_model = load_model(TEXT_MODEL_NAME)
        except Exception as e:
            raise SearchError(f"Не удалось загрузить модели эмбеддингов: {e}")

    def search(
        self,
        image_input,
        description: str,
        visual_top_k: int = 10,
        final_top_k: int = 6,
        image_weight: float = 0.55,
        text_weight: float = 0.45,
        min_score: float = 0.30,
    ) -> dict:
        # 1. Валидация входа
        if image_input is None:
            raise SearchError("Загрузите фотографию предмета.")

        try:
            img = image_input if isinstance(image_input, Image.Image) else Image.open(image_input)
            # Учитываем поворот из EXIF (фото с телефона), затем приводим к RGB
            img = ImageOps.exif_transpose(img).convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise SearchError("Не удалось прочитать файл как изображение. Поддерживаются JPG и PNG.")

        clean_text = (description or "").strip()
        if len(clean_text) < 3:
            raise SearchError("Добавьте короткое описание предмета (минимум 3 символа), чтобы уточнить поиск.")

        # Встаём в очередь: ждём, пока завершатся запросы других пользователей
        t_queue = time.perf_counter()
        with self._queue_lock:
            t_wait = (time.perf_counter() - t_queue) * 1000

            # 2. Этап 1: визуальные эмбеддинги -> отбираем top-K похожих фото
            t0 = time.perf_counter()
            query_img_vec = self._encode(self.img_model, img, "фото")
            img_scores = self.img_embeddings @ query_img_vec
            t_img = (time.perf_counter() - t0) * 1000

            k_vis = min(visual_top_k, len(self.items))
            top_visual_indices = np.argsort(img_scores)[::-1][:k_vis]

            # 3. Этап 2: текстовые эмбеддинги -> уточняем среди визуальных кандидатов
            t1 = time.perf_counter()
            query_txt_vec = self._encode(self.txt_model, clean_text, "описание")
            candidate_txt_embs = self.txt_embeddings[top_visual_indices]
            txt_scores = candidate_txt_embs @ query_txt_vec
            t_txt = (time.perf_counter() - t1) * 1000

            # 4. Сборка кандидатов и расчёт итогового скора (без авто-подтверждения)
            candidates = []
            for idx, txt_score in zip(top_visual_indices, txt_scores):
                img_score = float(img_scores[idx])
                txt_score = float(txt_score)
                final_score = image_weight * img_score + text_weight * txt_score

                if final_score < min_score:
                    continue

                item = self.items[int(idx)]
                candidates.append({
                    "id": item["id"],
                    "title": item["title"],
                    "description": item["description"],
                    "location": item["location"],
                    "image_path": str(IMAGES_DIR / item["image"]),
                    "image_score": round(img_score, 3),
                    "text_score": round(txt_score, 3),
                    "final_score": round(final_score, 3),
                })

            candidates.sort(key=lambda x: x["final_score"], reverse=True)

        return {
            "candidates": candidates[:final_top_k],
            "metrics": {
                "image_ms": round(t_img, 1),
                "text_ms": round(t_txt, 1),
                "total_ms": round(t_img + t_txt, 1),
                "queue_ms": round(t_wait, 1),
            },
        }

    def add_item(self, image_input, title: str, description: str, location: str) -> dict:
        """Добавляет найденную вещь в базу: сохраняет фото, запись в items.json и векторы в кэш."""
        # 1. Валидация входа
        if image_input is None:
            raise SearchError("Загрузите фотографию найденной вещи.")

        title = (title or "").strip()
        description = (description or "").strip()
        location = (location or "").strip()
        if len(title) < 2:
            raise SearchError("Укажите название вещи (минимум 2 символа).")
        if len(description) < 3:
            raise SearchError("Добавьте описание вещи (минимум 3 символа) — по нему вещь будут искать.")
        if len(location) < 2:
            raise SearchError("Укажите, где найдена вещь.")

        try:
            img = image_input if isinstance(image_input, Image.Image) else Image.open(image_input)
            # Учитываем поворот из EXIF (фото с телефона), затем приводим к RGB
            img = ImageOps.exif_transpose(img).convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise SearchError("Не удалось прочитать файл как изображение. Поддерживаются JPG и PNG.")

        # Уменьшаем до размера остальных фото базы
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))

        # Встаём в ту же очередь: добавления и поиски выполняются строго по одному
        t_queue = time.perf_counter()
        with self._queue_lock:
            t_wait = (time.perf_counter() - t_queue) * 1000

            # 2. Векторы только для новой вещи (тот же формат текста, что в index.py)
            img_vec = self._encode(self.img_model, img, "фото").reshape(1, -1)
            txt_vec = self._encode(self.txt_model, f"{title}. {description}", "описание").reshape(1, -1)

            # 3. Сохраняем фото под уникальным именем
            IMAGES_DIR.mkdir(parents=True, exist_ok=True)
            image_name = f"found_{uuid.uuid4().hex[:10]}.jpg"
            img.save(IMAGES_DIR / image_name, "JPEG", quality=90)

            new_id = max((int(it["id"]) for it in self.items), default=0) + 1
            new_item = {
                "id": new_id,
                "title": title,
                "description": description,
                "location": location,
                "image": image_name,
            }

            new_img_embeddings = np.vstack([self.img_embeddings, img_vec.astype(self.img_embeddings.dtype)])
            new_txt_embeddings = np.vstack([self.txt_embeddings, txt_vec.astype(self.txt_embeddings.dtype)])
            new_items = self.items + [new_item]

            # 4. Записываем кэш и базу (каждый файл — атомарно)
            try:
                _save_npy_atomic(IMG_EMB_FILE, new_img_embeddings)
                _save_npy_atomic(TXT_EMB_FILE, new_txt_embeddings)
                _save_json_atomic(ITEMS_FILE, new_items)
            except OSError as e:
                raise SearchError(f"Не удалось сохранить вещь в базу: {e}. Если поиск сломался — запустите python index.py.")

            # 5. Обновляем данные в памяти — новая вещь сразу доступна для поиска
            self.items = new_items
            self.img_embeddings = new_img_embeddings
            self.txt_embeddings = new_txt_embeddings

        return {**new_item, "image_path": str(IMAGES_DIR / image_name), "queue_ms": round(t_wait, 1)}


if __name__ == "__main__":
    # Быстрая проверка из терминала на одном из фото
    searcher = FoundItemsSearcher()
    test_img = IMAGES_DIR / "mug_plain.jpg"
    res = searcher.search(test_img, "чёрная кружка с белым логотипом DCD")
    print(f"Время поиска: {res['metrics']}")
    for i, c in enumerate(res["candidates"], 1):
        print(f"{i}. {c['title']} | итог={c['final_score']} (фото={c['image_score']}, текст={c['text_score']})")