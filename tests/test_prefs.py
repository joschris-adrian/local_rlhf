def test_pref_pair_structure(tmp_path):
    import json
    sample = {"prompt": "Test", "better": "Good answer", "worse": "Bad answer"}
    path = tmp_path / "prefs.jsonl"
    with open(path, "w") as f:
        f.write(json.dumps(sample) + "\n")
    with open(path) as f:
        obj = json.loads(f.readline())
    assert obj["better"] != obj["worse"]
