import json

import numpy as np
import pytest

from drew_training.drawings.codec import MAX_TOKENS, VOCAB_SIZE, decode, encode
from drew_training.drawings.dataset import (
    INDEX_FILE,
    MAX_SUBJECTS,
    META_FILE,
    PARTS,
    SPLIT_FILE,
    TOKENS_FILE,
    Skipped,
    assign_parts,
    load_dataset,
    load_split,
    tokenize,
    write_dataset,
    write_split,
)
from drew_training.drawings.drawing import GRID_SIZE, MAX_STROKES
from drew_training.drawings.fit import fit

CORNER = [[[0, 100, 100], [0, 0, 50]]]
CORNER_AND_DOT = [[[0, 100, 100], [0, 0, 50]], [[50], [25]]]
DOT = [[[50], [25]]]
TOO_MANY_STROKES = [[[0], [0]]] * (MAX_STROKES + 1)


def doodle(drawing: list, recognized: bool = True, key_id: int = 1) -> dict:
    """Builds a Quick, Draw! doodle as its file holds it"""
    return {"key_id": str(key_id), "recognized": recognized, "drawing": drawing}


def line(drawing: list, recognized: bool = True, key_id: int = 1) -> str:
    """Builds one line of a Quick, Draw! subject file"""
    return json.dumps(doodle(drawing, recognized, key_id))


def tokens_of(drawing: list) -> list[int]:
    """Returns the tokens a doodle's drawing becomes once fitted"""
    return encode(fit(drawing))


@pytest.fixture
def written(tmp_path):
    """Writes a small dataset of two subjects, with one doodle of each kind left out"""
    doodles = {
        "cat": [line(CORNER, key_id=11), line(DOT, recognized=False, key_id=12), line(CORNER_AND_DOT, key_id=13)],
        "sun": [line(TOO_MANY_STROKES, key_id=21), line(DOT, key_id=22)],
    }
    meta = write_dataset(tmp_path, doodles)

    return tmp_path, meta


class TestTokenize:
    def test_returns_the_tokens_of_the_fitted_doodle(self):
        assert tokenize(doodle(CORNER_AND_DOT)) == tokens_of(CORNER_AND_DOT)

    @pytest.mark.parametrize(
        ("skipped", "reason"),
        [
            (doodle(CORNER, recognized=False), "unrecognized"),
            (doodle(TOO_MANY_STROKES), f"rejected by fit: A drawing has at most {MAX_STROKES} strokes."),
            (doodle(CORNER_AND_DOT), "over 6 tokens"),
        ],
        ids=["unrecognized", "rejected by fit", "too long"],
    )
    def test_leaves_out_a_doodle_naming_why(self, skipped, reason):
        with pytest.raises(Skipped) as error:
            tokenize(skipped, max_tokens=6)

        assert str(error.value) == reason

    def test_keeps_a_doodle_of_exactly_the_most_tokens(self):
        length = len(tokens_of(CORNER_AND_DOT))

        assert tokenize(doodle(CORNER_AND_DOT), max_tokens=length) == tokens_of(CORNER_AND_DOT)


class TestWriteDataset:
    def test_writes_the_kept_sequences_back_to_back_as_16_bit_integers(self, written):
        folder, _ = written
        tokens = np.fromfile(folder / TOKENS_FILE, dtype="<u2")

        assert tokens.tolist() == tokens_of(CORNER) + tokens_of(CORNER_AND_DOT) + tokens_of(DOT)

    def test_indexes_where_each_sequence_starts_its_length_subject_and_key_id(self, written):
        folder, _ = written
        index = np.load(folder / INDEX_FILE)
        corner, corner_and_dot = len(tokens_of(CORNER)), len(tokens_of(CORNER_AND_DOT))

        assert index.tolist() == [
            (0, corner, 0, 11),
            (corner, corner_and_dot, 0, 13),
            (corner + corner_and_dot, len(tokens_of(DOT)), 1, 22),
        ]

    def test_records_the_counts_and_settings_in_the_meta(self, written):
        folder, meta = written
        tokens = len(tokens_of(CORNER)) + len(tokens_of(CORNER_AND_DOT)) + len(tokens_of(DOT))

        assert json.loads((folder / META_FILE).read_text(encoding="utf-8")) == meta
        assert meta["subjects"] == ["cat", "sun"]
        assert (meta["drawings"], meta["tokens"]) == (3, tokens)
        assert (meta["grid_size"], meta["vocab_size"], meta["max_tokens"]) == (GRID_SIZE, VOCAB_SIZE, MAX_TOKENS)
        assert meta["counts"] == {
            "cat": {"kept": 2, "skipped": {"unrecognized": 1}},
            "sun": {"kept": 1, "skipped": {f"rejected by fit: A drawing has at most {MAX_STROKES} strokes.": 1}},
        }

    def test_writes_an_empty_dataset_when_nothing_is_kept(self, tmp_path):
        meta = write_dataset(tmp_path, {"cat": [line(DOT, recognized=False)]})

        assert (meta["drawings"], meta["tokens"]) == (0, 0)
        assert np.load(tmp_path / INDEX_FILE).size == 0

    def test_refuses_more_subjects_than_the_index_can_number(self, tmp_path):
        with pytest.raises(ValueError):
            write_dataset(tmp_path, {f"subject {i}": [] for i in range(MAX_SUBJECTS + 1)})

    def test_numbers_subjects_past_256(self, tmp_path):
        doodles = {f"subject {i}": [line(DOT, key_id=i)] if i >= 298 else [] for i in range(300)}
        write_dataset(tmp_path, doodles)
        dataset = load_dataset(tmp_path)

        assert dataset.index["subject"].tolist() == [298, 299]
        assert [dataset.subjects[s] for s in dataset.index["subject"]] == ["subject 298", "subject 299"]

    def test_leaves_no_meta_when_a_run_fails_partway(self, written):
        folder, _ = written

        with pytest.raises(json.JSONDecodeError):
            write_dataset(folder, {"cat": [line(DOT), "not json"]})

        assert not (folder / META_FILE).exists()

    def test_removes_the_split_of_the_dataset_it_replaces(self, written):
        folder, _ = written
        write_split(folder)
        write_dataset(folder, {"cat": [line(DOT)]})

        assert not (folder / SPLIT_FILE).exists()


class TestLoadDataset:
    def test_opens_what_write_dataset_wrote(self, written):
        folder, meta = written
        dataset = load_dataset(folder)

        assert dataset.subjects == ["cat", "sun"]
        assert dataset.meta == meta
        assert len(dataset.index) == 3
        assert dataset.tokens.tolist() == tokens_of(CORNER) + tokens_of(CORNER_AND_DOT) + tokens_of(DOT)

    def test_reads_the_tokens_from_disk_without_letting_them_change(self, written):
        dataset = load_dataset(written[0])

        assert isinstance(dataset.tokens, np.memmap)
        assert not dataset.tokens.flags.writeable

    def test_opens_an_empty_dataset(self, tmp_path):
        write_dataset(tmp_path, {"cat": []})
        dataset = load_dataset(tmp_path)

        assert (dataset.tokens.size, dataset.index.size) == (0, 0)

    @pytest.mark.parametrize(
        ("change", "value"),
        [("grid_size", GRID_SIZE * 2), ("vocab_size", VOCAB_SIZE + 1), ("max_tokens", MAX_TOKENS + 1)],
    )
    def test_refuses_a_dataset_written_for_other_settings(self, written, change, value):
        folder, meta = written
        (folder / META_FILE).write_text(json.dumps({**meta, change: value}), encoding="utf-8")

        with pytest.raises(ValueError):
            load_dataset(folder)

    def test_refuses_a_tokens_file_cut_short(self, written):
        folder, _ = written
        tokens_path = folder / TOKENS_FILE
        tokens_path.write_bytes(tokens_path.read_bytes()[:-2])

        with pytest.raises(ValueError):
            load_dataset(folder)

    def test_refuses_an_index_that_disagrees_with_the_meta(self, written):
        folder, _ = written
        np.save(folder / INDEX_FILE, np.load(folder / INDEX_FILE)[:-1])

        with pytest.raises(ValueError):
            load_dataset(folder)

    def test_refuses_a_folder_whose_run_never_finished(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_dataset(tmp_path)


class TestDatasetSequence:
    @pytest.mark.parametrize(("i", "drawing"), [(0, CORNER), (1, CORNER_AND_DOT), (2, DOT)])
    def test_returns_the_tokens_of_one_drawing(self, written, i, drawing):
        dataset = load_dataset(written[0])

        assert dataset.sequence(i).tolist() == tokens_of(drawing)

    def test_gives_tokens_that_decode_back_to_the_fitted_drawing(self, written):
        dataset = load_dataset(written[0])

        assert decode(dataset.sequence(1).tolist()) == fit(CORNER_AND_DOT)


class TestAssignParts:
    def test_splits_close_to_95_25_25(self):
        sizes = np.bincount(assign_parts(range(1, 100_001)), minlength=len(PARTS)) / 100_000

        assert sizes.tolist() == pytest.approx([0.95, 0.025, 0.025], abs=0.003)

    def test_keeps_the_parts_the_split_was_made_with(self):
        assert np.bincount(assign_parts(range(1, 100_001))).tolist() == [95_052, 2_478, 2_470]

    def test_decides_by_the_key_id_alone_whatever_comes_with_it(self):
        key_ids = list(range(1_000, 2_000))
        parts = assign_parts(key_ids)

        assert assign_parts(reversed(key_ids)).tolist() == parts[::-1].tolist()
        assert [assign_parts([key_id])[0] for key_id in key_ids[:50]] == parts[:50].tolist()

    def test_gives_a_part_to_any_64_bit_key_id(self):
        parts = assign_parts([0, 2**63, 2**64 - 1])

        assert parts.dtype == np.uint8
        assert set(parts.tolist()) <= {0, 1, 2}


class TestWriteSplit:
    def test_saves_each_drawings_part_and_returns_the_sizes(self, written):
        folder, meta = written
        sizes = write_split(folder)
        parts = np.load(folder / SPLIT_FILE)

        assert parts.tolist() == assign_parts([11, 13, 22]).tolist()
        assert sizes == {name: int(np.count_nonzero(parts == number)) for number, name in enumerate(PARTS)}
        assert sum(sizes.values()) == meta["drawings"]

    def test_refuses_a_folder_whose_dataset_never_finished(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            write_split(tmp_path)


class TestLoadSplit:
    def test_returns_each_drawing_in_exactly_one_part(self, written):
        folder, _ = written
        write_split(folder)
        split = load_split(folder)

        assert list(split) == list(PARTS)
        assert sorted(np.concatenate(list(split.values())).tolist()) == [0, 1, 2]
        assert split["train"].tolist() == np.flatnonzero(assign_parts([11, 13, 22]) == 0).tolist()

    def test_refuses_a_split_that_doesnt_cover_the_dataset(self, written):
        folder, _ = written
        np.save(folder / SPLIT_FILE, np.zeros(2, dtype=np.uint8))

        with pytest.raises(ValueError):
            load_split(folder)
