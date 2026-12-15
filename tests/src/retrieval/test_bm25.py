from src.config import Settings
from src.retrieval.bm25 import Bm25Encoder, encode_query, term_index, tokenize


def test_tokens_are_lowercase_without_accents_or_stopwords() -> None:
    assert tokenize("Qual é a Política de Férias?") == ["politica", "ferias"]


def test_identifiers_are_kept_whole_and_split() -> None:
    assert tokenize("POL-TI-01 e C04") == ["pol-ti-01", "pol", "ti", "01", "c04"]
    assert tokenize("R$ 750.000,00") == ["r", "750.000,00", "750", "000", "00"]


def test_term_index_is_stable_32_bit() -> None:
    assert term_index("ferias") == term_index("ferias")
    assert 0 <= term_index("ferias") < 2**32


def test_document_weights_saturate_with_term_frequency() -> None:
    encoder = Bm25Encoder(avg_doc_len=4, settings=Settings())
    once = encoder.encode_document("férias prazo aviso saldo")
    many = encoder.encode_document("férias férias férias férias")
    weight = dict(zip(once.indices, once.values, strict=True))[term_index("ferias")]
    weight_many = dict(zip(many.indices, many.values, strict=True))[term_index("ferias")]
    assert weight == 1.0
    assert weight < weight_many < Settings().bm25_k1 + 1


def test_longer_documents_get_lower_weights() -> None:
    encoder = Bm25Encoder(avg_doc_len=4, settings=Settings())
    short = encoder.encode_document("férias prazo")
    long = encoder.encode_document("férias prazo aviso saldo abono escala gestor")
    assert (
        long.values[long.indices.index(term_index("ferias"))]
        < short.values[short.indices.index(term_index("ferias"))]
    )


def test_query_has_unit_weight_per_unique_term() -> None:
    vector = encode_query("férias férias C04")
    assert sorted(vector.values) == [1.0, 1.0]
    assert encode_query("de que").indices == []
