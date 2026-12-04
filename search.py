import json
import time
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
IMAGES_DIR = DATA_DIR / "images"
CACHE_DIR = Path("cache")
ITEMS_FILE = DATA_DIR / "items.json"

IMAGE_MODEL_NAME = "clip-ViT-B-32"
TEXT_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


class SearchError(Exception):
    """Понятная ошибка для показа пользователю в интерфейсе."""


class FoundItemsSearcher:
    def __init__(self):
        self._load_index()
        self._load_models()

    def _load_index(self):
        img_emb_path = CACHE_DIR / "image_embeddings.npy"
        txt_emb_path = CACHE_DIR / "text_embeddings.npy"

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
            self.img_model = SentenceTransformer(IMAGE_MODEL_NAME)
            self.txt_model = SentenceTransformer(TEXT_MODEL_NAME)
        except Exception as e:
            raise SearchError(f"Не удалось загрузить модели эмбеддингов: {e}")

    def search(
        self,
        image_input,
        description: str,
        visual_top_k: int = 5,
        final_top_k: int = 3,
        image_weight: float = 0.55,
        text_weight: float = 0.45,
        min_score: float = 0.30,
    ) -> dict:
        # 1. Валидация входа
        if image_input is None:
            raise SearchError("Загрузите фотографию предмета.")

        try:
            img = image_input if isinstance(image_input, Image.Image) else Image.open(image_input)
            img = img.convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise SearchError("Не удалось прочитать файл как изображение. Поддерживаются JPG и PNG.")

        clean_text = (description or "").strip()
        if len(clean_text) < 3:
            raise SearchError("Добавьте короткое описание предмета (минимум 3 символа), чтобы уточнить поиск.")

        # 2. Этап 1: визуальные эмбеддинги -> отбираем top-K похожих фото
        t0 = time.perf_counter()
        query_img_vec = self.img_model.encode(img, normalize_embeddings=True)
        img_scores = self.img_embeddings @ query_img_vec
        t_img = (time.perf_counter() - t0) * 1000

        k_vis = min(visual_top_k, len(self.items))
        top_visual_indices = np.argsort(img_scores)[::-1][:k_vis]

        # 3. Этап 2: текстовые эмбеддинги -> уточняем среди визуальных кандидатов
        t1 = time.perf_counter()
        query_txt_vec = self.txt_model.encode(clean_text, normalize_embeddings=True)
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
            },
        }


if __name__ == "__main__":
    # Быстрая проверка из терминала на одном из фото
    searcher = FoundItemsSearcher()
    test_img = IMAGES_DIR / "mug_plain.jpg"
    res = searcher.search(test_img, "чёрная кружка с белым логотипом DCD")
    print(f"Время поиска: {res['metrics']}")
    for i, c in enumerate(res["candidates"], 1):
        print(f"{i}. {c['title']} | итог={c['final_score']} (фото={c['image_score']}, текст={c['text_score']})")