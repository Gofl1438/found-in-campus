import streamlit as st
from search import FoundItemsSearcher, SearchError

st.set_page_config(page_title="Найдено в корпусе", page_icon="🔍", layout="centered")


@st.cache_resource
def get_searcher():
    return FoundItemsSearcher()


st.title("Найдено в корпусе")
st.caption("Поиск потерянных вещей по фото и описанию (визуальные + текстовые эмбеддинги)")

try:
    searcher = get_searcher()
except SearchError as e:
    st.error(str(e))
    st.stop()

uploaded_file = st.file_uploader("Загрузите фото потерянной вещи", type=["jpg", "jpeg", "png"])
description = st.text_input(
    "Опишите отличительные детали",
    placeholder="Например: чёрная кружка с белым логотипом DCD",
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
        f"(фото: {metrics['image_ms']} мс, текст: {metrics['text_ms']} мс)"
    )

    if not candidates:
        st.warning("Похожих вещей в базе не найдено. Попробуйте уточнить описание.")
    else:
        st.subheader("Возможные совпадения (требуется подтверждение)")
        for item in candidates:
            with st.container(border=True):
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.image(item["image_path"], use_container_width=True)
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