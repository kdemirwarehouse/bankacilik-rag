"""Streamlit user interface. Talks to the API over HTTP and loads no models itself."""

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("FRAUD_RAG_API_URL", "http://127.0.0.1:8000")
TIMEOUT_SECONDS = 180
ALL_INSTITUTIONS = "Tüm kurumlar"
EXAMPLES = [
    "Dolandırıcılar kendilerini polis olarak tanıtıp insanları nasıl kandırıyor?",
    "Şifremi sahte bir siteye girdim, ne yapmalıyım?",
    "Kiralık hesap için en çok kimler hedef alınıyor?",
]
STAGE_NAMES = {
    "vector": "Vektör",
    "bm25": "BM25",
    "rrf": "RRF",
    "rerank": "Reranker",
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


def show_answer(result: dict[str, Any]) -> None:
    if not result["answered"]:
        st.warning(result["answer"])
    else:
        for line in result["answer"].splitlines():
            st.markdown(f"- {escape_markdown(line)}")

    if result["citations"]:
        st.subheader("Kaynaklar")
    for citation in result["citations"]:
        pages = f", s. {citation['pages']}" if citation["pages"] else ""
        label = escape_markdown(f"{citation['title']} ({citation['institution']}{pages})")
        st.markdown(f"**{citation['number']}.** [{label}]({citation['url']})")


def show_passages(result: dict[str, Any]) -> None:
    timings = ", ".join(f"{name} {value:.0f} ms" for name, value in result["timings_ms"].items())
    with st.expander(f"Bulunan parçalar ve skorları ({len(result['passages'])})"):
        st.caption(f"Süreler: {timings}")
        for passage in result["passages"]:
            pages = f", s. {passage['pages']}" if passage["pages"] else ""
            st.markdown(f"**{passage['number']}. {escape_markdown(passage['title'])}{pages}**")
            scores = passage["scores"].items()
            st.caption(" · ".join(f"{STAGE_NAMES[stage]}: {score:.3f}" for stage, score in scores))
            st.text(passage["text"])


def main() -> None:
    st.set_page_config(page_title="Bankacılık Dolandırıcılığı Asistanı", page_icon="🛡️")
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
        show_answer(result)
        show_passages(result)


main()
