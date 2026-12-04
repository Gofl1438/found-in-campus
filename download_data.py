import json
from pathlib import Path
from urllib.parse import quote
import requests

IMAGES_DIR = Path("data/images")
ITEMS_FILE = Path("data/items.json")

DATASET = [
    {
        "id": 1,
        "title": "Чёрная кружка",
        "description": "Обычная однотонная чёрная кружка без надписей и рисунков",
        "location": "Главный корпус, столовая",
        "image": "mug_plain.jpg",
        "wiki_file": "A_black_mug.JPG",
    },
    {
        "id": 2,
        "title": "Чёрная кружка с логотипом",
        "description": "Чёрная кружка с белым логотипом DCD на боку",
        "location": "Корпус Б, аудитория 304",
        "image": "mug_logo.jpg",
        "wiki_file": "Merchandising_Coffee_mug_from_band_Dead_Can_Dance_with_'DCD'_logo_-_black.jpg",
    },
    {
        "id": 3,
        "title": "Флешка PNY с колпачком",
        "description": "USB-флешка PNY со съёмным колпачком",
        "location": "Корпус В, компьютерный класс 210",
        "image": "usb_pny.jpg",
        "wiki_file": "USB_flash_drive.jpg",
    },
    {
        "id": 4,
        "title": "USB-флешка",
        "description": "Компактная USB-флешка, найдена у проектора",
        "location": "Главный корпус, аудитория 112",
        "image": "usb_stick.jpg",
        "wiki_file": "USB_Stick.jpg",
    },
    {
        "id": 5,
        "title": "Проводные наушники",
        "description": "Наушники-вкладыши с проводом, свёрнуты в моток",
        "location": "Читальный зал, стол у окна",
        "image": "earbuds_1.jpg",
        "wiki_file": "Earbuds.jpg",
    },
    {
        "id": 6,
        "title": "Наушники-вкладыши",
        "description": "Проводные наушники-вкладыши, лежали на подоконнике",
        "location": "Корпус А, 2 этаж, коридор",
        "image": "earbuds_2.jpg",
        "wiki_file": "Earbuds_(8413160447).jpg",
    },
    {
        "id": 7,
        "title": "Термос",
        "description": "Металлический термос для напитков с закручивающейся крышкой",
        "location": "Спортзал, раздевалка",
        "image": "thermos_1.jpg",
        "wiki_file": "Thermos_bottle.jpg",
    },
    {
        "id": 8,
        "title": "Вакуумный термос",
        "description": "Термос с логотипом Thermos, забыли после пары",
        "location": "Корпус Б, лекционная 401",
        "image": "thermos_2.jpg",
        "wiki_file": "Thermos.JPG",
    },
    {
        "id": 9,
        "title": "Связка ключей",
        "description": "Несколько металлических ключей на одном кольце без брелока",
        "location": "Гардероб главного корпуса",
        "image": "keys_bunch.jpg",
        "wiki_file": "Various_keys_on_keyring.jpg",
    },
    {
        "id": 10,
        "title": "Ключ с красным брелоком",
        "description": "Автомобильный ключ с ярким красным брелоком",
        "location": "Парковка у главного входа",
        "image": "keys_red.jpg",
        "wiki_file": "Car_keys_with_keychain.jpg",
    },
    {
        "id": 11,
        "title": "Очки для зрения",
        "description": "Очки в тонкой оправе без футляра",
        "location": "Корпус В, аудитория 105",
        "image": "glasses_1.jpg",
        "wiki_file": "Eyeglasses_PE.JPG",
    },
    {
        "id": 12,
        "title": "Чёрный блокнот с ручкой",
        "description": "Тёмный блокнот в твёрдой обложке вместе с ручкой",
        "location": "Библиотека, 1 этаж",
        "image": "notebook_pen.jpg",
        "wiki_file": "Pen_on_a_notebook_(Unsplash).jpg",
    },
]


def main():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "FoundInCampusMVP/1.0 (educational project)"}
    saved_items = []

    for entry in DATASET:
        url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{quote(entry['wiki_file'])}?width=800"
        out_path = IMAGES_DIR / entry["image"]
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            resp.raise_for_status()
            out_path.write_bytes(resp.content)
            print(f"[OK] {entry['image']}")
            item = {k: v for k, v in entry.items() if k != "wiki_file"}
            saved_items.append(item)
        except Exception as e:
            print(f"[ОШИБКА] {entry['image']}: {e}")

    with open(ITEMS_FILE, "w", encoding="utf-8") as f:
        json.dump(saved_items, f, ensure_ascii=False, indent=2)

    print(f"\nСохранено {len(saved_items)} предметов в {ITEMS_FILE}")


if __name__ == "__main__":
    main()