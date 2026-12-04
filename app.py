from pathlib import Path

import streamlit as st
import search
from search import FoundItemsSearcher, SearchError

st.set_page_config(page_title="Найдено в корпусе", page_icon="🔍", layout="centered")


@st.cache_resource
def get_searcher(code_version: float):
    # code_version — время изменения search.py: если код поиска поменялся,
    # Streamlit создаст объект заново, а не отдаст старый из кэша
    return FoundItemsSearcher()


st.title("Найдено в корпусе")
st.caption("Поиск потерянных вещей по фото и описанию (визуальные + текстовые эмбеддинги)")

try:
    searcher = get_searcher(Path(search.__file__).stat().st_mtime)
except SearchError as e:
    st.error(str(e))
    st.stop()

tab_search, tab_add = st.tabs(["🔍 Ищу вещь", "📦 Нашёл вещь"])

# ---------- Вкладка 1: поиск потерянной вещи ----------
with tab_search:
    uploaded_file = st.file_uploader(
        "Загрузите фото потерянной вещи", type=["jpg", "jpeg", "png"], key="search_photo"
    )
    description = st.text_input(
        "Опишите отличительные детали",
        placeholder="Например: чёрная кружка с белым логотипом DCD",
        key="search_description",
    )

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Загруженное фото", width=260)

    if st.button("Найти похожие вещи", type="primary"):
        st.session_state["confirmed_id"] = None
        try:
            result = searcher.search(uploaded_file, description)
            st.session_state["search_result"] = result
        except SearchError as e:
            st.session_state.pop("search_result", None)
            st.error(str(e))

    if "search_result" in st.session_state:
        result = st.session_state["search_result"]
        metrics = result["metrics"]
        candidates = result["candidates"]

        st.info(
            f"Время инференса: всего **{metrics['total_ms']} мс** "
            f"(фото: {metrics['image_ms']} мс, текст: {metrics['text_ms']} мс; "
            f"ожидание в очереди: {metrics['queue_ms']} мс)"
        )

        if not candidates:
            st.warning("Похожих вещей в базе не найдено. Попробуйте уточнить описание.")
        else:
            st.subheader("Возможные совпадения (требуется подтверждение)")
            for item in candidates:
                with st.container(border=True):
                    col1, col2 = st.columns([1, 2])
                    with col1:
                        st.image(item["image_path"], width="stretch")
                    with col2:
                        st.markdown(f"### {item['title']}")
                        st.write(item["description"])
                        st.caption(f"Где найдено: {item['location']}")
                        st.write(
                            f"**Итог:** {item['final_score']:.2f} "
                            f"(фото: {item['image_score']:.2f}, текст: {item['text_score']:.2f})"
                        )

                        if st.session_state.get("confirmed_id") == item["id"]:
                            st.success("Совпадение подтверждено! Обратитесь в указанную точку выдачи.")
                        else:
                            if st.button("Это моя вещь", key=f"confirm_{item['id']}"):
                                st.session_state["confirmed_id"] = item["id"]
                                st.rerun()

# ---------- Вкладка 2: добавление найденной вещи в базу ----------
with tab_add:
    # clear_on_submit очищает поля после успешной отправки формы
    with st.form("add_item_form", clear_on_submit=True):
        found_photo = st.file_uploader(
            "Фото найденной вещи", type=["jpg", "jpeg", "png"], key="add_photo"
        )
        found_title = st.text_input("Название", placeholder="Например: Синий зонт")
        found_description = st.text_area(
            "Описание", placeholder="Например: складной зонт с деревянной ручкой, без чехла"
        )
        found_location = st.text_input("Где найдена", placeholder="Например: Корпус Б, аудитория 210")
        submitted = st.form_submit_button("Добавить в базу", type="primary")

    if submitted:
        try:
            with st.spinner("Сохраняю вещь и считаю векторы..."):
                new_item = searcher.add_item(found_photo, found_title, found_description, found_location)
            st.session_state["last_added"] = new_item
        except SearchError as e:
            st.session_state.pop("last_added", None)
            st.error(str(e))

    if "last_added" in st.session_state:
        added = st.session_state["last_added"]
        st.success(f"Вещь «{added['title']}» добавлена в базу (id {added['id']}). Её уже можно найти поиском.")
        with st.container(border=True):
            col1, col2 = st.columns([1, 2])
            with col1:
                st.image(added["image_path"], width="stretch")
            with col2:
                st.markdown(f"### {added['title']}")
                st.write(added["description"])
                st.caption(f"Где найдено: {added['location']}")

    st.caption(f"Сейчас в базе: {len(searcher.items)} вещей.")
