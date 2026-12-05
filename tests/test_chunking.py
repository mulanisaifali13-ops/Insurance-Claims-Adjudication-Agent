from app.ingestion.chunking import CHUNKING_VERSION, chunk_structure, chunk_text, split_sections
from app.ingestion.documents import FORM_PATTERN, LogicalDocument, is_spanish, split_html


def test_chunk_text_adds_contextual_header_and_metadata():
    chunks = chunk_text("Coverage applies only to a covered collision.", source_id="tx_policy",
                        document="Texas Personal Auto Policy", url="https://example.com/policy.pdf", section="PART D",
                        page=12, metadata={"state": "TX", "doc_type": "policy", "form_id": "TX 01-PAP-003 (09-20)"})
    assert len(chunks) == 1
    assert chunks[0].text.startswith("Document: Texas Personal Auto Policy | Form: TX 01-PAP-003 (09-20) | Section: PART D")
    assert chunks[0].metadata["chunking_version"] == CHUNKING_VERSION
    assert chunks[0].metadata["state"] == "TX"


def test_chunk_ids_are_unique_for_different_sections():
    first = chunk_text("Collision coverage applies.", source_id="p", document="P", url=None, section="PART D", page=12)
    second = chunk_text("Collision coverage applies.", source_id="p", document="P", url=None, section="EXCLUSIONS", page=12)
    assert first[0].chunk_id != second[0].chunk_id


def test_long_sections_split_with_overlap():
    words = " ".join(f"w{i}" for i in range(1000))
    chunks = chunk_text(words, source_id="p", document="P", url=None, section="S", page=1, chunk_size=450, overlap=50)
    assert len(chunks) == 3
    assert chunks[1].text.split("\n")[1].split()[0] == "w400"


def _doc(lines):
    return LogicalDocument(source_id="p", parent_source_id="p", title="Policy", doc_type="policy", url="", state="TX",
                           pages=[(5, lines[:3]), (6, lines[3:])], metadata={"policy_id": "X"})


def test_sections_keep_part_path_and_span_pages():
    lines = ["PART D - COVERAGE FOR DAMAGE TO YOUR AUTO", "We will pay for direct and accidental loss to your covered auto "
             "including its equipment minus any applicable deductible shown in the declarations.",
             "EXCLUSIONS", "We will not pay for loss to your covered auto while used in any racing event or speed "
             "contest or while it is being used to carry persons for a fee."]
    sections = split_sections(_doc(lines))
    assert [s[0] for s in sections] == ["PART D - COVERAGE FOR DAMAGE TO YOUR AUTO",
                                        "PART D - COVERAGE FOR DAMAGE TO YOUR AUTO > EXCLUSIONS"]
    assert sections[1][1] == 5  # heading on page 5, body continues on page 6
    chunks = chunk_structure(_doc(lines))
    assert all(c.metadata["doc_type"] == "policy" and c.metadata["parent_source_id"] == "p" for c in chunks)


def test_form_numbers_and_language_detection():
    assert FORM_PATTERN.search("TX 01-DD-042 (09-20) Page 1 of 1").groups() == ("TX 01", "DD", "042", "09", "20")
    assert is_spanish(["La compañía de seguros tiene que darle una copia de esta Declaración de Derechos junto con "
                       "su póliza. Es importante leer y entender su póliza para que usted pueda saber que la "
                       "reclamación de los derechos del consumidor es por la ley de seguro de la compañía."])
    assert not is_spanish(["We will pay for direct and accidental loss to your covered auto. " * 4])


def test_statute_html_splits_top_level_subsections(tmp_path):
    html = ("<html><body><div class='Section'>626.9743 Claim settlement practices. — (1) This section applies to "
            "motor vehicle claims. (2) An insurer may not recommend that a claimant use their own policy. (a) nested "
            "item. (3) Repairs must restore the vehicle.</div></body></html>")
    path = tmp_path / "s.html"
    path.write_text(html, encoding="utf-8")
    doc = split_html(path, {"id": "fl", "title": "FL 626.9743", "doc_type": "regulation", "url": "u", "state": "FL"})[0]
    lines = doc.pages[0][1]
    assert "626.9743(1)" in lines and "626.9743(3)" in lines
    assert any(line.startswith("(2) An insurer") and "(a) nested" in line for line in lines)
