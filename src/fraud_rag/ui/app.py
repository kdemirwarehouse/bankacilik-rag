"""Streamlit user interface. Talks to the API over HTTP and loads no models itself."""

import os
from typing import Any

import httpx
import streamlit as st

from fraud_rag.dates import format_date

API_URL = os.environ.get("FRAUD_RAG_API_URL", "http://127.0.0.1:8000")
TIMEOUT_SECONDS = 180
ALL_INSTITUTIONS = "Tüm kurumlar"
EXAMPLES = [
    "Dolandırıcılar kendilerini polis olarak tanıtıp insanları nasıl kandırıyor?",
    "Şifremi sahte bir siteye girdim, ne yapmalıyım?",
    "Kiralık hesap için en çok kimler hedef alınıyor?",
]
STAGE_NAMES = {
    "rerank": "Reranker",
    "vector": "Vektör",
    "bm25": "BM25",
    "rrf": "RRF",
}


def call_api(method: str, path: str, **options: Any) -> dict[str, Any] | None:
    """Return the JSON body, or show an error and return None."""
    try:
        response = httpx.request(method, API_URL + path, timeout=TIMEOUT_SECONDS, **options)
        body: dict[str, Any] = response.json()
    except (httpx.HTTPError, ValueError):
        st.error("API'ye ulaşılamıyor. Önce `fraud-rag serve` komutunu çalıştırın.")
        return None
    if response.is_error:
        st.error(body["error"]["message"])
        return None
    return body


def escape_markdown(text: str) -> str:
    """Document text is shown as plain text, never as Markdown or links."""
    for character in "\\`*_[]<>#$~|":
        text = text.replace(character, f"\\{character}")
    return text


def describe_source(source: dict[str, Any]) -> str:
    """Date and pages, the two things needed to judge and to find a source."""
    pages = f" · s. {source['pages']}" if source["pages"] else ""
    return f"{format_date(source['published'])}{pages}"


def show_answer(result: dict[str, Any]) -> None:
    st.subheader("Cevap")
    if not result["answered"]:
        st.warning(result["answer"])
        return
    with st.container(border=True):
        for line in result["answer"].splitlines():
            st.markdown(escape_markdown(line))
    if result["notice"]:
        st.warning(escape_markdown(result["notice"]), icon=":material/history:")


def show_citations(result: dict[str, Any]) -> None:
    st.subheader("Kaynaklar")
    if not result["citations"]:
        st.caption("Bu soru için kaynak gösterilmedi.")
    for citation in result["citations"]:
        with st.container(border=True):
            title = escape_markdown(citation["title"])
            st.markdown(f"**[{citation['number']}]** [{title}]({citation['url']})")
            institution = escape_markdown(citation["institution"])
            st.caption(f"{institution} · {describe_source(citation)}")


def show_passages(result: dict[str, Any]) -> None:
    passages = result["passages"]
    if not passages:
        return
    st.subheader("Bulunan parçalar")
    rows = [
        {
            "No": passage["number"],
            "Belge": passage["title"],
            "Tarih": format_date(passage["published"]),
            "Sayfa": passage["pages"] or "-",
            **{name: passage["scores"].get(stage) for stage, name in STAGE_NAMES.items()},
        }
        for passage in passages
    ]
    columns: dict[str, Any] = {
        name: st.column_config.NumberColumn(format="%.3f") for name in STAGE_NAMES.values()
    }
    columns["Reranker"] = st.column_config.ProgressColumn(
        format="%.3f",
        min_value=0,
        max_value=1,
        help="1'e yakın skor, parçanın soruyla daha ilgili bulunduğunu gösterir",
    )
    st.dataframe(rows, column_config=columns, hide_index=True, width="stretch")

    with st.expander("Parça metinleri"):
        for passage in passages:
            st.markdown(f"**{passage['number']}. {escape_markdown(passage['title'])}**")
            st.caption(describe_source(passage))
            st.text(passage["text"])
    total = result["timings_ms"]["total"] / 1000
    st.caption(f"Toplam süre: {total:.1f} sn")


def main() -> None:
    st.set_page_config(
        page_title="Bankacılık Dolandırıcılığı Asistanı", page_icon="🛡️", layout="wide"
    )
    st.title("Bankacılık Dolandırıcılığı Asistanı")
    st.caption(
        "Yalnızca resmi yayınlara dayanarak cevap verir. Bilgilendirme amaçlıdır; "
        "dolandırıldıysanız hemen bankanızı arayın ve savcılığa başvurun."
    )

    health = call_api("GET", "/health")
    if health is None:
        return
    if health["status"] == "empty_index":
        st.info("Henüz belge yüklenmemiş.")
        if st.button("Belgeleri yükle"):
            with st.spinner("Belgeler işleniyor..."):
                call_api("POST", "/ingest")
            st.rerun()
        return

    institution = st.sidebar.selectbox("Kurum", [ALL_INSTITUTIONS, *health["institutions"]])
    st.sidebar.caption(f"{health['chunk_count']} metin parçası yüklü")
    example = st.sidebar.radio("Örnek sorular", EXAMPLES, index=None)

    with st.form("question"):
        question = st.text_input("Sorunuz", value=example or "", max_chars=500)
        submitted = st.form_submit_button("Sor")
    if not (submitted and question.strip()):
        return

    body = {"question": question}
    if institution != ALL_INSTITUTIONS:
        body["institution"] = institution
    with st.spinner("Belgeler aranıyor..."):
        result = call_api("POST", "/ask", json=body)
    if result:
        answer_column, source_column = st.columns([3, 2], gap="large")
        with answer_column:
            show_answer(result)
        with source_column:
            show_citations(result)
        show_passages(result)


main()
