import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ownllm.rag import Retriever, chunk_document, redact_pii  # noqa: E402


def test_chunks_keep_sections():
    chunks = chunk_document("doc", "# A\nalpha text\n# B\nbeta text")
    assert [c.citation for c in chunks] == ["doc > A", "doc > B"]


def test_retrieval_finds_the_right_section():
    r = Retriever.from_folder(ROOT / "docs" / "sample")
    top = r.search("Are brake pads covered?", k=1)[0][0]
    assert top.citation == "extended_warranty > Exclusions"


def test_pii_redaction():
    text = "VIN 1HGCM82633A004352, phone (555) 123-4567, jane@example.com, SSN 123-45-6789, policy 123456789"
    red = redact_pii(text)
    for secret in ["1HGCM82633A004352", "123-4567", "jane@example.com", "123-45-6789", "123456789"]:
        assert secret not in red


def test_pii_in_question_does_not_cause_refusal():
    from ownllm.rag import answer

    r = Retriever.from_folder(ROOT / "docs" / "sample")
    result = answer("My VIN is 1HGCM82633A004352. Is my transmission covered?", r)
    assert not result["refused"]
    assert "extended_warranty > Covered parts" in [c["source"] for c in result["citations"]]
