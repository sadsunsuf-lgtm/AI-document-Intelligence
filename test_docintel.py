"""Run with: pytest (no API key or internet needed)."""
import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

import docx
import pytest
import streamlit as st
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

import backend
from document_processor import DocumentProcessor
from query_engine import QueryEngine

APP = str(Path(__file__).with_name("app.py"))
OWNER_KEY = "gsk_secret_key_of_the_owner"


def pdf(*pages, password=None):
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(600, 800)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(("BT /F1 12 Tf 50 700 Td (%s) Tj ET" % text).encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    if password:
        writer.encrypt(password)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def read(*uploads):
    return DocumentProcessor().process_uploads(list(uploads))


def words(result):
    return {(d.metadata["source"], d.metadata["loc"]): d.page_content for d in result.units}


# --- Files ---

def test_files_with_the_same_name_are_both_kept():
    result = read(("a.txt", b"first"), ("a.txt", b"second"), ("a (2).txt", b"third"))
    assert words(result) == {("a.txt", "lines 1-1"): "first", ("a (2).txt", "lines 1-1"): "second",
                             ("a (2) (2).txt", "lines 1-1"): "third"}


def test_short_pages_are_read_and_empty_pages_are_listed():
    result = read(("a.pdf", pdf("The notice period is 30 days.", "")))
    assert words(result) == {("a.pdf", "p. 1"): "The notice period is 30 days."}
    assert "p. 2" in result.no_text["a.pdf"]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_text_files_from_different_programs(encoding):
    assert list(words(read(("a.txt", "Café 5€".encode(encoding)))).values()) == ["Café 5€"]


def test_word_tables_keep_their_place():
    document = docx.Document()
    document.add_paragraph("Before")
    table = document.add_table(1, 2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Salary", "5000"
    buffer = io.BytesIO()
    document.save(buffer)
    assert words(read(("a.docx", buffer.getvalue()))) == {
        ("a.docx", "para 1"): "Before", ("a.docx", "table 1 row 1"): "Salary | 5000"}


@pytest.mark.parametrize("name, data, message", [
    ("a.pdf", pdf("Secret", password="x"), "password"), ("a.pdf", b"junk", "damaged"),
    ("a.docx", b"junk", "damaged"), ("a.exe", b"junk", "unsupported"),
])
def test_bad_files_are_explained_and_do_not_stop_the_others(name, data, message):
    result = read((name, data), ("good.txt", b"fine"))
    assert message in result.failures[name] and len(result.units) == 1


# --- Checks ---

def quote_check(answer):
    units = read(("My report.pdf", pdf("Sales were high in the year 2025.", "The notice period is 30 days."))).units
    return QueryEngine(None, units).check_quotes(answer)


@pytest.mark.parametrize("answer", [
    '"The notice period is 30 days." [My report.pdf p. 2]',
    '"The notice period is 30 days." [My report.pdf p. 1][My report.pdf p. 2]',
    '| Notice | 30 | "The notice period is 30 days." | [my report.pdf p.2] |',
    '"Sales were high" and "notice period" [My report.pdf p. 2]',
    '"The notice period is 30 days." as [the report says]',
    '"The notice period is 30 days."\n[My report.pdf p. 1] says something else',
])
def test_correct_quotes_pass(answer):
    check = quote_check(answer)
    assert not check["missing"] and not check["misplaced"]


@pytest.mark.parametrize("page", ["p. 1", "p. 9"])
def test_quote_with_the_wrong_page_is_flagged(page):
    check = quote_check('"The notice period is 30 days." [My report.pdf %s]' % page)
    assert check["found"] == 1
    assert check["misplaced"] == [("The notice period is 30 days.", "[My report.pdf %s]" % page, "[My report.pdf p. 2]")]


def test_invented_quote_is_flagged():
    check = quote_check('"The notice period is 90 days." [My report.pdf p. 2]')
    assert check["missing"] == ["The notice period is 90 days."] and not check["misplaced"]


def test_wrong_number_in_the_facts_table_is_flagged():
    table = '| Fact | Value | Evidence | Source |\n|--|--|--|--|\n| A | 30 | "30 days" | x |\n| B | 40 | "30 days" | x |'
    check = QueryEngine.check_facts(table)
    assert check["total"] == 2 and [problem[0] for problem in check["problems"]] == ["B"]


# --- The page and the API ---

class WordEmbeddings(Embeddings):
    """A stand-in for the search model: texts that share words are close."""

    def embed_query(self, text):
        vector = [0.01] * 64
        for word in text.lower().split():
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        return vector

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


@pytest.fixture
def ai(monkeypatch):
    """Stand-ins for the search model and Groq. Keeps the keys that were used."""
    st.cache_resource.clear()
    fake = SimpleNamespace(keys=[], error=None, answer='**Answer:** It costs $5. "costs 5 dollars" [a.txt lines 1-1]')

    def generate(self, messages, *_, **__):
        fake.keys.append(self.groq_api_key.get_secret_value())
        if fake.error:
            raise fake.error
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=fake.answer))])

    monkeypatch.setattr("langchain_groq.ChatGroq._generate", generate)
    monkeypatch.setattr("vector_store.load_embeddings", lambda *_: WordEmbeddings())
    monkeypatch.setattr(backend, "embeddings", WordEmbeddings)
    monkeypatch.setenv("GROQ_API_KEY", OWNER_KEY)
    monkeypatch.setenv("API_PASSWORD", "test-password")
    for name in ("QUESTIONS_PER_VISIT", "QUESTIONS_PER_DAY", "BRIEFS_PER_VISIT", "BRIEFS_PER_DAY"):
        monkeypatch.delenv(name, raising=False)
    return fake


@pytest.fixture
def page(ai, monkeypatch):
    files = [SimpleNamespace(name="a.txt", getvalue=lambda: b"Soup costs 5 dollars")]
    monkeypatch.setattr(st, "file_uploader", lambda *_, **__: files)
    page = AppTest.from_file(APP, default_timeout=30)
    page.files = files
    return page


def click(page, label):
    return next(button for button in page.button if label in button.label).click().run()


def ask(page, question="What does soup cost?"):
    return page.chat_input[0].set_value(question).run()


def shown(page):
    return " ".join(str(element.value) for kind in ("markdown", "error", "warning", "info", "caption", "text", "text_input")
                    for element in page.get(kind))


def test_the_owners_key_never_reaches_the_browser(page, ai):
    page.run()
    assert page.text_input[0].value == ""
    click(page, "Process")
    ask(page)
    assert ai.keys == [OWNER_KEY]
    assert OWNER_KEY not in shown(page) and OWNER_KEY not in str(page._tree)


def test_question_gets_an_answer_that_stays(page):
    click(page.run(), "Process")
    ask(page)
    for _ in range(2):
        assert not page.exception and not page.error
        assert any("It costs \\$5" in text.value for text in page.markdown)
        assert "Soup costs 5 dollars" in [text.value for text in page.text]
        page.run()


def test_limits_apply_only_to_the_owners_key(page, ai, monkeypatch):
    monkeypatch.setenv("QUESTIONS_PER_VISIT", "1")
    click(page.run(), "Process")
    ask(page)
    ask(page)
    assert "limit for this visit" in page.warning[0].value and len(ai.keys) == 1
    page.text_input[0].set_value("own-key").run()
    ask(page)
    assert ai.keys[1:] == ["own-key"] and not page.warning


def test_limit_for_the_day_counts_all_visitors(page, ai, monkeypatch):
    monkeypatch.setenv("BRIEFS_PER_DAY", "1")
    for number in range(2):
        visitor = AppTest.from_file(APP, default_timeout=30).run()
        click(visitor, "Process")
        click(visitor, "Generate brief")
        assert bool(visitor.warning) == bool(number)
    assert "limit for today" in visitor.warning[0].value


def test_long_documents_use_key_passages_with_the_owners_key(page):
    page.files[0].getvalue = lambda: b"word " * 20000
    click(page.run(), "Process")
    assert not page.radio
    page.text_input[0].set_value("own-key").run()
    assert page.radio


def test_page_without_a_key_says_what_to_do(page, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    page.run()
    assert "Add a Groq API key" in page.info[0].value


def groq_error(status, message):
    error = RuntimeError(message)
    error.status_code = status
    return error


@pytest.mark.parametrize("error, message", [
    (groq_error(401, "bad key detail"), "key was not accepted"),
    (groq_error(429, "rate_limit detail"), "Wait a minute"),
    (groq_error(404, "model_not_found detail"), "no longer offers"),
    (groq_error(500, "secret detail"), "Something went wrong"),
])
def test_errors_are_explained_without_details(page, ai, error, message):
    click(page.run(), "Process")
    ai.error = error
    ask(page)
    assert message in page.error[0].value and "detail" not in page.error[0].value


def test_file_problems_are_shown(page):
    page.files[0].name, page.files[0].getvalue = "a.pdf", lambda: b"junk"
    click(page.run(), "Process")
    assert "damaged" in page.error[0].value


@pytest.fixture
def api(ai):
    backend.sessions.clear()
    with TestClient(backend.app, headers={"Authorization": "Bearer test-password"}) as client:
        yield client


def upload(api, text=b"Soup costs 5 dollars"):
    return api.post("/process-documents", files=[("files", ("a.txt", text))])


@pytest.mark.parametrize("path", ["/process-documents", "/query", "/brief"])
def test_api_needs_the_password(api, path):
    for value in ("", "Bearer wrong"):
        assert api.post(path, headers={"Authorization": value}).status_code == 401
    assert api.get("/health", headers={"Authorization": ""}).json() == {"status": "healthy"}


def test_api_does_not_start_without_a_password(ai, monkeypatch):
    monkeypatch.delenv("API_PASSWORD")
    with pytest.raises(RuntimeError, match="API_PASSWORD"), TestClient(backend.app):
        pass


def test_api_keeps_uploads_apart(api):
    first, second = upload(api).json()["session_id"], upload(api, b"Tea is free").json()["session_id"]
    answers = [api.post("/query", json={"session_id": s, "question": "price?"}).json() for s in (first, second)]
    assert [[s["content"] for s in a["sources"]] for a in answers] == [["Soup costs 5 dollars"], ["Tea is free"]]
    assert api.post("/query", json={"session_id": "x", "question": "price?"}).status_code == 404
    assert api.post("/brief", json={"session_id": first}).status_code == 200


def test_api_errors_have_no_details(api, ai):
    session = upload(api).json()["session_id"]
    ai.error = groq_error(401, "bad key detail")
    response = api.post("/query", json={"session_id": session, "question": "price?"})
    assert response.status_code == 502 and "detail:" not in response.text and "bad key" not in response.text


def test_api_refuses_large_and_empty_files(api, monkeypatch):
    assert upload(api, b"").status_code == 400
    monkeypatch.setattr(backend, "MAX_UPLOAD_MB", 0)
    assert upload(api).status_code == 413
