#!/bin/bash
# Запуск «Найдено в корпусе» на macOS / Linux одной командой: ./run.sh
set -e
cd "$(dirname "$0")"

# 1. Виртуальное окружение (создаётся один раз)
if [ ! -d .venv ]; then
  echo "Создаю виртуальное окружение .venv..."
  python3 -m venv .venv
fi
source .venv/bin/activate

# 2. Зависимости (ставятся один раз, дальше pip их просто пропускает)
pip install -q --upgrade pip
pip install -q -r requirements.txt

# 3. Модели: если они лежат в models/, берутся оттуда без интернета,
#    если нет — один раз скачиваются туда же (см. model_loader.py)

# 4. Индекс собирается, только если его ещё нет
if [ ! -f cache/image_embeddings.npy ] || [ ! -f cache/text_embeddings.npy ]; then
  echo "Собираю индекс..."
  python index.py
fi

# 5. Быстрая проверка поиска в терминале
python search.py

# 6. Веб-интерфейс
streamlit run app.py
