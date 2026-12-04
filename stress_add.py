"""
Нагрузочная проверка очереди: несколько потоков одновременно добавляют вещи в базу.

Запуск:
    python stress_add.py              # 8 потоков, на временной копии базы (ваша база не меняется)
    python stress_add.py -n 16        # 16 потоков
    python stress_add.py --real-db    # писать в настоящую базу data/ и cache/

Используются настоящие модели из models/.
"""
import argparse
import json
import shutil
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

import search
from search import FoundItemsSearcher, SearchError


def use_temp_copy() -> Path:
    """Копирует data/ и cache/ во временную папку и переключает на неё пути модуля search."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="found_stress_"))
    shutil.copytree(search.DATA_DIR, tmp_dir / "data")
    shutil.copytree(search.CACHE_DIR, tmp_dir / "cache")

    search.DATA_DIR = tmp_dir / "data"
    search.IMAGES_DIR = search.DATA_DIR / "images"
    search.ITEMS_FILE = search.DATA_DIR / "items.json"
    search.CACHE_DIR = tmp_dir / "cache"
    search.IMG_EMB_FILE = search.CACHE_DIR / "image_embeddings.npy"
    search.TXT_EMB_FILE = search.CACHE_DIR / "text_embeddings.npy"
    return tmp_dir


def main():
    parser = argparse.ArgumentParser(description="Одновременное добавление вещей в базу")
    parser.add_argument("-n", "--threads", type=int, default=8, help="сколько вещей добавить одновременно")
    parser.add_argument("--real-db", action="store_true", help="писать в настоящую базу, а не во временную копию")
    args = parser.parse_args()

    tmp_dir = None
    if args.real_db:
        print("ВНИМАНИЕ: вещи будут добавлены в настоящую базу data/ и cache/.")
    else:
        tmp_dir = use_temp_copy()
        print(f"Работаю на временной копии базы: {tmp_dir}")

    print("Загружаю модели...")
    searcher = FoundItemsSearcher()
    items_before = len(searcher.items)

    # Фото для новых вещей берём из исходного тестового набора по кругу
    source_photos = sorted(p for p in search.IMAGES_DIR.glob("*.jpg") if not p.name.startswith("found_"))
    if not source_photos:
        raise SystemExit("В data/images нет фото для теста. Запустите python download_data.py.")

    # Barrier выпускает все потоки в один и тот же момент — максимальная конкуренция за очередь
    barrier = threading.Barrier(args.threads)
    results = [None] * args.threads
    t_start_all = time.perf_counter()

    def worker(k: int):
        photo = source_photos[k % len(source_photos)]
        barrier.wait()
        t0 = time.perf_counter()
        try:
            added = searcher.add_item(
                str(photo),
                f"Стресс-тест №{k + 1}",
                f"Тестовая вещь номер {k + 1}, добавлена скриптом stress_add.py",
                "Скрипт нагрузочной проверки",
            )
            results[k] = {"ok": True, "item": added, "photo": photo,
                          "started_ms": (t0 - t_start_all) * 1000,
                          "total_ms": (time.perf_counter() - t0) * 1000}
        except SearchError as e:
            results[k] = {"ok": False, "error": str(e), "photo": photo}

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(args.threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    total_ms = (time.perf_counter() - t_start_all) * 1000

    # ---------- Отчёт ----------
    print(f"\nПотоки (отсортированы по времени ожидания в очереди):")
    ok_results = [r for r in results if r and r["ok"]]
    for r in sorted(ok_results, key=lambda r: r["item"]["queue_ms"]):
        it = r["item"]
        print(f"  id={it['id']:<4} очередь={it['queue_ms']:>8.1f} мс   всего={r['total_ms']:>8.1f} мс   фото={r['photo'].name}")
    for r in results:
        if r and not r["ok"]:
            print(f"  ОШИБКА: {r['error']}")

    with open(search.ITEMS_FILE, encoding="utf-8") as f:
        items_on_disk = json.load(f)
    img_emb = np.load(search.IMG_EMB_FILE)
    txt_emb = np.load(search.TXT_EMB_FILE)
    new_ids = [r["item"]["id"] for r in ok_results]
    all_ids = [int(it["id"]) for it in items_on_disk]
    new_images = [r["item"]["image"] for r in ok_results]

    checks = []
    checks.append(("Все потоки завершились без ошибок", len(ok_results) == args.threads))
    checks.append((f"Записей стало {items_before} + {args.threads} = {items_before + args.threads}",
                   len(items_on_disk) == items_before + args.threads))
    checks.append(("Размеры items.json и обоих .npy совпадают",
                   len(items_on_disk) == len(img_emb) == len(txt_emb)))
    checks.append(("id всех записей уникальны", len(all_ids) == len(set(all_ids))))
    checks.append(("id новых вещей идут подряд",
                   sorted(new_ids) == list(range(min(new_ids), min(new_ids) + len(new_ids))) if new_ids else False))
    checks.append(("Имена файлов фото не повторяются", len(new_images) == len(set(new_images))))

    # Каждая новая вещь должна находиться поиском по своему же фото
    found_all = True
    for r in ok_results:
        res = searcher.search(str(r["photo"]), r["item"]["description"],
                              visual_top_k=len(searcher.items), final_top_k=len(searcher.items), min_score=-1)
        if r["item"]["id"] not in [c["id"] for c in res["candidates"]]:
            found_all = False
            print(f"  Не найдена поиском: id={r['item']['id']}")
    checks.append(("Каждая новая вещь находится поиском", found_all))

    waits = sorted(r["item"]["queue_ms"] for r in ok_results)
    print(f"\nВсего на {args.threads} добавлений: {total_ms:.0f} мс; "
          f"ожидание в очереди от {waits[0]:.0f} до {waits[-1]:.0f} мс "
          f"(растёт ступеньками — потоки проходили по одному)." if waits else "")

    print("\nПроверки:")
    for name, ok in checks:
        print(f"  [{'OK' if ok else 'ПРОВАЛ'}] {name}")

    if tmp_dir:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print("\nВременная копия базы удалена, ваша база не изменилась.")

    if not all(ok for _, ok in checks):
        raise SystemExit(1)
    print("\nОчередь работает: ни одна вещь не потерялась.")


if __name__ == "__main__":
    main()
