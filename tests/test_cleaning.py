from fraud_rag.ingestion.cleaning import (
    clean_pages,
    find_repeated_lines,
    fix_characters,
    is_heading,
    merge_wrapped_lines,
)


def test_look_alike_letters_become_turkish() -> None:
    assert fix_characters("müșteri ve Șifre") == "müşteri ve Şifre"


def test_words_broken_at_line_end_are_joined() -> None:
    assert fix_characters("hazır\ufffe\nlanmıştır") == "hazırlanmıştır"
    assert fix_characters("dolandırı-\ncılık") == "dolandırıcılık"


def test_running_headers_are_found_even_with_page_numbers() -> None:
    pages = [f"Bankalar Birliği {number}\nİçerik {'abcd'[number]}" for number in range(4)]
    assert find_repeated_lines(pages) == {"bankalar birliği"}


def test_short_documents_have_no_running_headers() -> None:
    assert find_repeated_lines(["aynı satır", "aynı satır"]) == set()


def test_headings_are_recognised() -> None:
    for line in (
        "MADDE 34",
        "BİRİNCİ BÖLÜM",
        "KORUNMA YÖNTEMLERİ",
        "C) KİRALIK HESAPLARIN TEMİNİ ve YÖNETİMİ",
        "1.4.2 Oltalama Saldırıları (Phishing Attacks)",
        "FAST hangi saatlerde çalışır?",
    ):
        assert is_heading(line), line


def test_ordinary_lines_are_not_headings() -> None:
    for line in (
        "Şifrenizi hiç kimseyle paylaşmayınız.",
        "5) Sistemi kullanarak sahtecilik yapmayı,",
        "TL",
    ):
        assert not is_heading(line), line


def test_wrapped_lines_are_merged_but_lists_and_headings_are_not() -> None:
    lines = ["GENEL BAKIŞ", "Bu cümle", "burada biter.", "• birinci", "• ikinci"]
    expected = "GENEL BAKIŞ\nBu cümle burada biter.\n• birinci\n• ikinci"
    assert merge_wrapped_lines(lines) == expected


def test_page_numbers_and_contents_lines_are_removed() -> None:
    assert clean_pages(["Giriş ........... 5\n12\nGerçek metin."]) == ["Gerçek metin."]
