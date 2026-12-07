import hashlib
import io

import pytest

from drew.drawer.weights import Weights, WeightsError, check, fetch, sha256_of, version_of

CONTENT = b"tiny weights"
SHA256 = hashlib.sha256(CONTENT).hexdigest()
TINY = Weights("tiny.bin", "https://example.com/tiny.bin", SHA256)


@pytest.fixture
def served(monkeypatch):
    """Answers downloads with CONTENT, or whatever a test sets, and records the URLs asked for"""
    server = {"body": CONTENT, "urls": []}

    def urlopen(url, timeout, context):
        """Stands in for the download"""
        server["urls"].append(url)

        return io.BytesIO(server["body"])

    monkeypatch.setattr("drew.drawer.weights.urlopen", urlopen)

    return server


class TestWeights:
    @pytest.mark.parametrize(
        "file, url, sha256, problem",
        [
            ("../tiny.bin", TINY.url, SHA256, "plain file name"),
            ("a/tiny.bin", TINY.url, SHA256, "plain file name"),
            (".tiny", TINY.url, SHA256, "plain file name"),
            ("tiny.bin", "http://example.com/tiny.bin", SHA256, "https"),
            ("tiny.bin", TINY.url, SHA256.upper(), "SHA-256"),
            ("tiny.bin", TINY.url, SHA256[:12], "SHA-256"),
        ],
    )
    def test_refuses_a_file_url_or_hash_it_cant_trust(self, file, url, sha256, problem):
        with pytest.raises(ValueError, match=problem):
            Weights(file, url, sha256)


class TestSha256Of:
    def test_hashes_the_file(self, tmp_path):
        (tmp_path / "tiny.bin").write_bytes(CONTENT)

        assert sha256_of(tmp_path / "tiny.bin") == SHA256


class TestCheck:
    def test_returns_the_path_of_a_good_copy(self, tmp_path):
        (tmp_path / "tiny.bin").write_bytes(CONTENT)

        assert check(TINY, tmp_path) == tmp_path / "tiny.bin"

    @pytest.mark.parametrize("content, problem", [(None, "missing"), (b"swapped", "doesn't match")])
    def test_refuses_a_missing_or_swapped_file(self, tmp_path, content, problem):
        if content is not None:
            (tmp_path / "tiny.bin").write_bytes(content)

        with pytest.raises(WeightsError, match=problem):
            check(TINY, tmp_path)


class TestFetch:
    def test_downloads_and_keeps_a_matching_file(self, tmp_path, served):
        path = fetch(TINY, tmp_path / "weights")

        assert path.read_bytes() == CONTENT
        assert served["urls"] == [TINY.url]
        assert [item.name for item in path.parent.iterdir()] == ["tiny.bin"]

    def test_skips_the_download_when_a_good_copy_is_there(self, tmp_path, served):
        (tmp_path / "tiny.bin").write_bytes(CONTENT)
        fetch(TINY, tmp_path)

        assert served["urls"] == []

    def test_replaces_a_copy_that_doesnt_match(self, tmp_path, served):
        (tmp_path / "tiny.bin").write_bytes(b"old")
        fetch(TINY, tmp_path)

        assert (tmp_path / "tiny.bin").read_bytes() == CONTENT

    def test_keeps_nothing_from_a_download_that_doesnt_match(self, tmp_path, served):
        served["body"] = b"tampered"

        with pytest.raises(WeightsError, match="doesn't match"):
            fetch(TINY, tmp_path)

        assert list(tmp_path.iterdir()) == []

    def test_stops_a_download_over_the_size_limit(self, tmp_path, served, monkeypatch):
        monkeypatch.setattr("drew.drawer.weights.MAX_WEIGHTS_BYTES", 4)
        monkeypatch.setattr("drew.drawer.weights.CHUNK_BYTES", 2)

        with pytest.raises(WeightsError, match="over 4 bytes"):
            fetch(TINY, tmp_path)

        assert list(tmp_path.iterdir()) == []


class TestVersionOf:
    def test_is_empty_for_a_model_without_weights(self):
        assert version_of(()) == ""

    def test_changes_with_any_of_the_hashes(self):
        other = Weights("other.bin", "https://example.com/other.bin", "0" * 64)
        changed = Weights("other.bin", "https://example.com/other.bin", "1" * 64)
        version = version_of((TINY, other))

        assert len(version) == 12
        assert version == version_of((TINY, other))
        assert version != version_of((TINY, changed))
