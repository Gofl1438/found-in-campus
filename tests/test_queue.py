"""
Тесты очереди запросов в FoundItemsSearcher.

Настоящие модели подменяются заглушками с задержкой: тесты идут несколько секунд,
не требуют папки models/, а гонка между потоками воспроизводится гарантированно.

Запуск: python -m pytest tests -v
"""
import contextlib
import hashlib
import json
import threading
import time

import numpy as np
import pytest
from PIL import Image

import search
from search import FoundItemsSearcher, SearchError

IMG_DIM = 512
TXT_DIM = 384
ENCODE_DELAY = 0.05  # «время инференса» заглушки, секунды


def fake_vector(data, dim):
    """Детерминированный «эмбеддинг»: вектор зависит только от содержимого фото или текста."""
    raw = data.tobytes() if isinstance(data, Image.Image) else str(data).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(raw).digest()[:8], "little")
    vec = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return vec / np.linalg.norm(vec)


class FakeModel:
    """Заглушка модели: ждёт ENCODE_DELAY и считает, сколько вызовов идёт одновременно."""

    def __init__(self, dim, stats):
        self.dim = dim
        self.stats = stats

    def encode(self, data, normalize_embeddings=True):
        if isinstance(data, str) and "BOOM" in data:
            raise RuntimeError("модель упала")
        with self.stats["lock"]:
            self.stats["active"] += 1
            self.stats["max_active"] = max(self.stats["max_active"], self.stats["active"])
        try:
            time.sleep(ENCODE_DELAY)
            return fake_vector(data, self.dim)
        finally:
            with self.stats["lock"]:
                self.stats["active"] -= 1


@pytest.fixture
def stats():
    return {"lock": threading.Lock(), "active": 0, "max_active": 0}


@pytest.fixture
def searcher(tmp_path, monkeypatch, stats):
    """FoundItemsSearcher на временной базе из 3 вещей и с моделями-заглушками."""
    data_dir = tmp_path / "data"
    images_dir = data_dir / "images"
    cache_dir = tmp_path / "cache"
    images_dir.mkdir(parents=True)
    cache_dir.mkdir()

    items = []
    for i in range(1, 4):
        Image.new("RGB", (64, 64), (i * 60, 0, 0)).save(images_dir / f"item_{i}.jpg")
        items.append({"id": i, "title": f"Вещь {i}", "description": "описание",
                      "location": "место", "image": f"item_{i}.jpg"})
    with open(data_dir / "items.json", "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False)
    np.save(cache_dir / "image_embeddings.npy", np.random.rand(3, IMG_DIM).astype(np.float32))
    np.save(cache_dir / "text_embeddings.npy", np.random.rand(3, TXT_DIM).astype(np.float32))

    # Переключаем пути модуля search на временную базу
    monkeypatch.setattr(search, "DATA_DIR", data_dir)
    monkeypatch.setattr(search, "IMAGES_DIR", images_dir)
    monkeypatch.setattr(search, "ITEMS_FILE", data_dir / "items.json")
    monkeypatch.setattr(search, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(search, "IMG_EMB_FILE", cache_dir / "image_embeddings.npy")
    monkeypatch.setattr(search, "TXT_EMB_FILE", cache_dir / "text_embeddings.npy")
    monkeypatch.setattr(
        search, "load_model",
        lambda name: FakeModel(IMG_DIM if name == search.IMAGE_MODEL_NAME else TXT_DIM, stats),
    )
    return FoundItemsSearcher()


def photo(searcher):
    return str(search.IMAGES_DIR / "item_1.jpg")


def add_concurrently(searcher, n, description="описание"):
    """Запускает n добавлений одновременно (Barrier) и возвращает (результаты, ошибки)."""
    barrier = threading.Barrier(n)
    results, errors = [], []

    def worker(k):
        barrier.wait()
        try:
            results.append(searcher.add_item(photo(searcher), f"Новая {k}", description, "место"))
        except Exception as e:  # noqa: BLE001 — в тесте собираем любые ошибки
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results, errors


def read_disk():
    with open(search.ITEMS_FILE, encoding="utf-8") as f:
        items = json.load(f)
    return items, np.load(search.IMG_EMB_FILE), np.load(search.TXT_EMB_FILE)


# 1. Ни одна вещь не теряется
def test_concurrent_adds_lose_nothing(searcher):
    results, errors = add_concurrently(searcher, 10)
    assert not errors
    items, img_emb, txt_emb = read_disk()
    assert len(items) == 3 + 10
    assert len(img_emb) == len(txt_emb) == 3 + 10
    # Данные в памяти совпадают с диском
    assert len(searcher.items) == len(searcher.img_embeddings) == len(searcher.txt_embeddings) == 13


# 2. id уникальны и идут подряд, файлы фото не повторяются
def test_concurrent_adds_unique_ids_and_files(searcher):
    results, errors = add_concurrently(searcher, 10)
    assert not errors
    items, _, _ = read_disk()
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids))
    assert sorted(r["id"] for r in results) == list(range(4, 14))
    images = [r["image"] for r in results]
    assert len(images) == len(set(images))
    assert all((search.IMAGES_DIR / name).exists() for name in images)


# 3. К модели одновременно попадает только один запрос
def test_models_called_one_at_a_time(searcher, stats):
    barrier = threading.Barrier(8)

    def add(k):
        barrier.wait()
        searcher.add_item(photo(searcher), f"Вещь {k}", "описание", "место")

    def find(k):
        barrier.wait()
        searcher.search(photo(searcher), "описание")

    threads = [threading.Thread(target=add if k % 2 else find, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert stats["max_active"] == 1


# 4. Поиск не читает базу посреди добавления
def test_search_during_adds_is_consistent(searcher):
    errors = []
    stop = threading.Event()

    def find_loop():
        while not stop.is_set():
            try:
                res = searcher.search(photo(searcher), "описание", visual_top_k=100, final_top_k=100, min_score=-1)
                ids = {it["id"] for it in searcher.items}
                assert all(c["id"] in ids for c in res["candidates"])
            except Exception as e:  # noqa: BLE001
                errors.append(e)

    finders = [threading.Thread(target=find_loop) for _ in range(3)]
    for t in finders:
        t.start()
    _, add_errors = add_concurrently(searcher, 8)
    stop.set()
    for t in finders:
        t.join()
    assert not add_errors
    assert not errors


# 5. Пока очередь занята, следующий запрос ждёт — и queue_ms это показывает
def test_queue_ms_grows_when_busy(searcher):
    idle = searcher.search(photo(searcher), "описание")["metrics"]["queue_ms"]
    assert idle < ENCODE_DELAY * 1000

    adder = threading.Thread(target=searcher.add_item, args=(photo(searcher), "Долгая", "описание", "место"))
    adder.start()
    time.sleep(ENCODE_DELAY / 2)  # добавление уже внутри очереди (2 вызова модели по ENCODE_DELAY)
    busy = searcher.search(photo(searcher), "описание")["metrics"]["queue_ms"]
    adder.join()
    assert busy >= ENCODE_DELAY * 1000


# 6. Ошибка модели в одном запросе не блокирует очередь
def test_model_error_releases_queue(searcher):
    with pytest.raises(SearchError, match="Модель не смогла обработать"):
        searcher.add_item(photo(searcher), "Сломанная", "BOOM", "место")
    assert not searcher._queue_lock.locked()

    # Упавшее добавление ничего не записало
    items, img_emb, _ = read_disk()
    assert len(items) == len(img_emb) == 3

    # Следующие запросы проходят
    results, errors = add_concurrently(searcher, 3)
    assert not errors
    assert len(read_disk()[0]) == 6


# 7. Контрольный тест: без очереди одновременные добавления теряют вещи
def test_without_queue_items_are_lost(searcher):
    searcher._queue_lock = contextlib.nullcontext()  # отключаем блокировку
    results, errors = add_concurrently(searcher, 10)
    items, _, _ = read_disk()
    ids = [it["id"] for it in items]
    # Без очереди потоки мешают друг другу: часть добавлений падает на записи файлов,
    # а «успешные» перезаписывают друг друга — вещей в базе меньше или id задваиваются
    lost = len(items) < 3 + 10
    duplicated = len(ids) != len(set(ids))
    assert errors or lost or duplicated
    assert lost or duplicated


# ---------- Одновременный поиск несколькими пользователями ----------

USERS = 8


@pytest.fixture
def distinct_searcher(tmp_path, monkeypatch, stats):
    """База из USERS разных вещей, векторы посчитаны той же заглушкой, что ищет."""
    data_dir = tmp_path / "data"
    images_dir = data_dir / "images"
    cache_dir = tmp_path / "cache"
    images_dir.mkdir(parents=True)
    cache_dir.mkdir()

    items, img_vecs, txt_vecs = [], [], []
    for i in range(1, USERS + 1):
        name = f"item_{i}.png"
        Image.new("RGB", (32, 32), (i * 25, 255 - i * 25, i * 10)).save(images_dir / name)
        title, description = f"Вещь {i}", f"уникальная примета номер {i}"
        items.append({"id": i, "title": title, "description": description, "location": f"место {i}", "image": name})
        with Image.open(images_dir / name) as img:
            img_vecs.append(fake_vector(img.convert("RGB"), IMG_DIM))
        txt_vecs.append(fake_vector(f"{title}. {description}", TXT_DIM))

    with open(data_dir / "items.json", "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False)
    np.save(cache_dir / "image_embeddings.npy", np.vstack(img_vecs))
    np.save(cache_dir / "text_embeddings.npy", np.vstack(txt_vecs))

    monkeypatch.setattr(search, "DATA_DIR", data_dir)
    monkeypatch.setattr(search, "IMAGES_DIR", images_dir)
    monkeypatch.setattr(search, "ITEMS_FILE", data_dir / "items.json")
    monkeypatch.setattr(search, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(search, "IMG_EMB_FILE", cache_dir / "image_embeddings.npy")
    monkeypatch.setattr(search, "TXT_EMB_FILE", cache_dir / "text_embeddings.npy")
    monkeypatch.setattr(
        search, "load_model",
        lambda name: FakeModel(IMG_DIM if name == search.IMAGE_MODEL_NAME else TXT_DIM, stats),
    )
    return FoundItemsSearcher()


def user_query(i):
    """Запрос пользователя i: фото его вещи и текст, совпадающий с её описанием в базе."""
    return str(search.IMAGES_DIR / f"item_{i}.png"), f"Вещь {i}. уникальная примета номер {i}"


def search_concurrently(searcher, user_ids):
    """Все пользователи жмут «Найти» в один момент; возвращает {пользователь: результат}."""
    barrier = threading.Barrier(len(user_ids))
    results, errors = {}, []

    def worker(i):
        photo_path, text = user_query(i)
        barrier.wait()
        try:
            results[i] = searcher.search(photo_path, text)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in user_ids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results, errors


def strip_metrics(result):
    """Результат без замеров времени — их сравнивать нельзя, они всегда разные."""
    return [(c["id"], c["image_score"], c["text_score"], c["final_score"]) for c in result["candidates"]]


# 8. Каждый получает свой правильный результат, результаты не перемешиваются
def test_concurrent_searches_each_user_gets_own_result(distinct_searcher):
    users = list(range(1, USERS + 1))
    results, errors = search_concurrently(distinct_searcher, users)
    assert not errors
    assert set(results) == set(users)
    for i in users:
        top = results[i]["candidates"][0]
        assert top["id"] == i, f"пользователь {i} получил чужую вещь {top['id']}"
        assert top["image_score"] == pytest.approx(1.0, abs=1e-3)
        assert top["text_score"] == pytest.approx(1.0, abs=1e-3)


# 9. Одновременный поиск даёт ровно те же результаты, что и поиск по одному
def test_concurrent_searches_match_sequential(distinct_searcher):
    users = list(range(1, USERS + 1))
    sequential = {i: strip_metrics(distinct_searcher.search(*user_query(i))) for i in users}
    concurrent, errors = search_concurrently(distinct_searcher, users)
    assert not errors
    for i in users:
        assert strip_metrics(concurrent[i]) == sequential[i]


# 10. Одновременные поиски проходят через очередь по одному, никто не теряется
def test_concurrent_searches_go_through_queue(distinct_searcher, stats):
    users = list(range(1, USERS + 1))
    results, errors = search_concurrently(distinct_searcher, users)
    assert not errors
    assert len(results) == USERS
    assert stats["max_active"] == 1

    # Один поиск = 2 вызова модели; последний в очереди ждал почти все остальные поиски
    waits = sorted(r["metrics"]["queue_ms"] for r in results.values())
    one_search_ms = 2 * ENCODE_DELAY * 1000
    assert waits[0] < one_search_ms
    assert waits[-1] >= (USERS - 1) * one_search_ms * 0.8

