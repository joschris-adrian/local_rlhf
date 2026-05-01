def test_faiss_index_build(tmp_path):
    import faiss, numpy as np
    dim = 5
    index = faiss.IndexFlatL2(dim)
    vecs = np.random.rand(10, dim).astype("float32")
    index.add(vecs)
    assert index.ntotal == 10
