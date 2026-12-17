from app.retrieval import Bm25Index, Chunk, split_into_chunks, tokenize


def test_short_text_is_one_chunk():
    assert split_into_chunks("A short document about buses.") == ["A short document about buses."]


def test_long_text_is_split_with_overlap():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = split_into_chunks(text, target_words=100, overlap_words=20)
    assert len(chunks) >= 3
    first = chunks[0].split()
    second = chunks[1].split()
    assert first[-20:] == second[:20]  # the overlap is really there


def test_tokenize_drops_stopwords_and_case():
    assert tokenize("The Council APPROVED the new bus") == ["council", "approved", "new", "bus"]


def test_bm25_ranks_the_relevant_chunk_first():
    chunks = [
        Chunk(id=0, document="a.txt", text="The library opens at nine and closes at six."),
        Chunk(id=1, document="b.txt", text="The council approved the bus network after two years of consultation."),
        Chunk(id=2, document="c.txt", text="Parking permits cost forty euros a year."),
    ]
    index = Bm25Index(chunks)
    hits = index.search("when was the bus network approved")
    assert hits, "expected at least one hit"
    assert hits[0][0].document == "b.txt"


def test_empty_query_returns_nothing():
    index = Bm25Index([Chunk(id=0, document="a.txt", text="anything at all")])
    assert index.search("") == []
