import random
from itertools import combinations
from pathlib import Path

import pytest

from drew_training.drawings.codec import decode
from drew_training.drawings.dataset import MAX_SUBJECTS, META_FILE, load_dataset
from drew_training.drawings.drawing import MAX_STROKES
from drew_training.scenes.caption import count_caption, relation_caption
from drew_training.scenes.dataset import (
    HELD_OUT_SHARE,
    LAYOUTS,
    Scene,
    held_out,
    sample_scene,
    scene_caption,
    write_scenes,
)
from drew_training.scenes.layout import COUNTS, Relation
from drew_training.text import caption
from drew_training.text.caption import load_names

SUBJECTS = sorted(load_names(Path(caption.__file__).parent / "names.toml"))
PAIRS = list(combinations(SUBJECTS, 2))
# Three one-stroke doodles that keep 5, 4 and 3 points once fitted, so a scene's strokes show which doodle each is
SQUARE = [[[0, 100, 100, 0, 0], [0, 0, 100, 100, 0]]]
TRIANGLE = [[[0, 100, 50, 0], [100, 100, 0, 100]]]
VEE = [[[0, 50, 100], [0, 100, 0]]]
# A doodle of 42 strokes: two of them make a scene over the stroke limit
BUSY = [[[x * 10, x * 10 + 5], [y * 10, y * 10 + 5]] for x in range(7) for y in range(6)]
POOL_SUBJECTS = SUBJECTS[:40]
POOLS = {subject: [SQUARE, TRIANGLE, VEE] for subject in POOL_SUBJECTS}
COUNTABLE = POOL_SUBJECTS[:10]
SEEDS = range(300)


class TestHeldOut:
    @pytest.mark.parametrize(("first", "second"), PAIRS[::600])
    def test_holds_out_every_arrangement_of_a_pair_side_by_side_together(self, first: str, second: str) -> None:
        answers = {
            held_out(first, second, Relation.LEFT_OF),
            held_out(second, first, Relation.LEFT_OF),
            held_out(first, second, Relation.RIGHT_OF),
            held_out(second, first, Relation.RIGHT_OF),
            held_out(first, second, Relation.NEXT_TO),
            held_out(second, first, Relation.NEXT_TO),
        }

        assert len(answers) == 1

    @pytest.mark.parametrize(("first", "second"), PAIRS[::600])
    def test_holds_out_every_arrangement_of_a_pair_one_above_the_other_together(self, first: str, second: str) -> None:
        answers = {
            held_out(first, second, Relation.ABOVE),
            held_out(second, first, Relation.ABOVE),
            held_out(first, second, Relation.BELOW),
            held_out(second, first, Relation.BELOW),
        }

        assert len(answers) == 1

    @pytest.mark.parametrize("relation", [Relation.LEFT_OF, Relation.ABOVE])
    def test_holds_out_about_its_share_of_pairs(self, relation: Relation) -> None:
        share = sum(held_out(first, second, relation) for first, second in PAIRS) / len(PAIRS)

        assert share == pytest.approx(HELD_OUT_SHARE, abs=0.005)

    def test_decides_rows_and_columns_apart(self) -> None:
        differing = [pair for pair in PAIRS if held_out(*pair, Relation.LEFT_OF) != held_out(*pair, Relation.ABOVE)]

        assert differing

    def test_decides_each_count_apart(self) -> None:
        differing = [subject for subject in SUBJECTS if len({held_out(subject, subject, n) for n in COUNTS}) > 1]

        assert differing

    @pytest.mark.parametrize(
        ("first", "second", "layout", "held"),
        [
            ("The Eiffel Tower", "ambulance", Relation.LEFT_OF, True),
            ("The Eiffel Tower", "ambulance", Relation.ABOVE, False),
            ("The Eiffel Tower", "cat", Relation.ABOVE, True),
            ("bed", "bed", 2, True),
            ("cat", "cat", 2, False),
        ],
    )
    def test_keeps_the_same_held_out_pictures(
        self, first: str, second: str, layout: Relation | int, held: bool
    ) -> None:
        result = held_out(first, second, layout)

        assert result == held


def sample_scenes(pools=POOLS, held: bool = False) -> list[Scene]:
    """Returns one scene per seed from the pools"""
    return [sample_scene(pools, COUNTABLE, random.Random(seed), held) for seed in SEEDS]


def center(stroke: list[tuple[int, int]]) -> tuple[float, float]:
    """Returns the middle of a stroke's bounding box"""
    xs, ys = zip(*stroke, strict=True)

    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


class TestSampleScene:
    def test_draws_every_layout(self) -> None:
        layouts = {scene.layout for scene in sample_scenes()}

        assert layouts == set(LAYOUTS)

    def test_names_two_different_subjects_for_a_relation(self) -> None:
        scenes = [scene for scene in sample_scenes() if isinstance(scene.layout, Relation)]

        assert all(scene.first != scene.second for scene in scenes)

    def test_draws_a_count_of_one_countable_subject(self) -> None:
        scenes = [scene for scene in sample_scenes() if scene.layout in COUNTS]

        assert all(scene.first == scene.second and scene.first in COUNTABLE for scene in scenes)

    @pytest.mark.parametrize("held", [False, True])
    def test_gives_only_pictures_held_out_or_not_as_asked(self, held: bool) -> None:
        scenes = sample_scenes(held=held)

        assert all(held_out(scene.first, scene.second, scene.layout) == held for scene in scenes)

    def test_draws_each_copy_of_a_count_from_a_different_doodle(self) -> None:
        scenes = [scene for scene in sample_scenes() if scene.layout in COUNTS]
        points = [sorted(len(stroke) for stroke in decode(scene.tokens)) for scene in scenes]

        assert all(len(set(lengths)) == len(lengths) for lengths in points)

    @pytest.mark.parametrize("relation", list(Relation))
    def test_draws_the_first_named_subject_where_the_relation_puts_it(self, relation: Relation) -> None:
        scenes = [scene for scene in sample_scenes() if scene.layout == relation]
        centers = [[center(stroke) for stroke in decode(scene.tokens)] for scene in scenes]
        expected = {
            Relation.LEFT_OF: lambda first, second: first[0] < second[0],
            Relation.RIGHT_OF: lambda first, second: first[0] > second[0],
            Relation.ABOVE: lambda first, second: first[1] < second[1],
            Relation.BELOW: lambda first, second: first[1] > second[1],
            Relation.NEXT_TO: lambda first, second: abs(first[1] - second[1]) < 4,
        }[relation]

        assert scenes
        assert all(expected(first, second) for first, second in centers)

    def test_tries_again_when_a_doodle_is_rejected(self) -> None:
        pools = {subject: [SQUARE, [], TRIANGLE] for subject in POOL_SUBJECTS}

        scenes = sample_scenes(pools)

        assert len(scenes) == len(SEEDS)

    def test_tries_again_when_a_scene_is_too_big(self) -> None:
        pools = {subject: [SQUARE, BUSY, TRIANGLE] for subject in POOL_SUBJECTS}

        scenes = sample_scenes(pools)

        assert all(len(decode(scene.tokens)) <= MAX_STROKES for scene in scenes)

    def test_raises_when_no_scene_can_be_drawn(self) -> None:
        pools = {subject: [[], [], []] for subject in POOL_SUBJECTS}

        with pytest.raises(RuntimeError):
            sample_scene(pools, COUNTABLE, random.Random(0))

    def test_gives_the_same_scene_for_the_same_seed(self) -> None:
        first = sample_scene(POOLS, COUNTABLE, random.Random(7))
        second = sample_scene(POOLS, COUNTABLE, random.Random(7))

        assert first == second


class TestWriteScenes:
    def test_writes_a_dataset_that_load_dataset_opens(self, tmp_path: Path) -> None:
        meta = write_scenes(tmp_path, POOLS, COUNTABLE, 30, random.Random(0))

        dataset = load_dataset(tmp_path)

        assert meta["drawings"] == len(dataset.index) == 30
        assert dataset.subjects == POOL_SUBJECTS

    def test_stores_each_scene_as_sample_scene_draws_it(self, tmp_path: Path) -> None:
        rng = random.Random(3)
        expected = [sample_scene(POOLS, COUNTABLE, rng) for _ in range(30)]

        write_scenes(tmp_path, POOLS, COUNTABLE, 30, random.Random(3))
        dataset = load_dataset(tmp_path)
        stored = [
            Scene(
                LAYOUTS[row["layout"]],
                dataset.subjects[row["first"]],
                dataset.subjects[row["second"]],
                dataset.sequence(i).tolist(),
            )
            for i, row in enumerate(dataset.index)
        ]

        assert stored == expected

    @pytest.mark.parametrize("held", [False, True])
    def test_records_whether_its_scenes_are_held_out(self, tmp_path: Path, held: bool) -> None:
        meta = write_scenes(tmp_path, POOLS, COUNTABLE, 10, random.Random(0), held)

        dataset = load_dataset(tmp_path)

        assert meta["held"] is held
        assert all(
            held_out(dataset.subjects[row["first"]], dataset.subjects[row["second"]], LAYOUTS[row["layout"]]) == held
            for row in dataset.index
        )

    def test_counts_the_scenes_of_each_layout(self, tmp_path: Path) -> None:
        meta = write_scenes(tmp_path, POOLS, COUNTABLE, 100, random.Random(0))

        layouts = load_dataset(tmp_path).index["layout"].tolist()

        assert meta["counts"] == {str(layout): layouts.count(i) for i, layout in enumerate(LAYOUTS)}

    def test_refuses_more_subjects_than_the_index_can_number(self, tmp_path: Path) -> None:
        pools = {str(i): [SQUARE] for i in range(MAX_SUBJECTS + 1)}

        with pytest.raises(ValueError):
            write_scenes(tmp_path, pools, [], 1, random.Random(0))

    def test_leaves_no_meta_when_it_stops_halfway(self, tmp_path: Path) -> None:
        write_scenes(tmp_path, POOLS, COUNTABLE, 5, random.Random(0))
        pools = {subject: [[], [], []] for subject in POOL_SUBJECTS}

        with pytest.raises(RuntimeError):
            write_scenes(tmp_path, pools, COUNTABLE, 5, random.Random(0))

        assert not (tmp_path / META_FILE).exists()


class TestSceneCaption:
    @pytest.mark.parametrize("relation", list(Relation))
    def test_captions_a_relation_as_relation_caption_does(self, relation: Relation) -> None:
        captions = [scene_caption(relation, ["cat"], ["tree"], random.Random(seed)) for seed in SEEDS]

        assert captions == [relation_caption(["cat"], ["tree"], relation, random.Random(seed)) for seed in SEEDS]

    @pytest.mark.parametrize("count", COUNTS)
    def test_captions_a_count_with_only_its_countable_names(self, count: int) -> None:
        captions = [scene_caption(count, ["grass", "sheep"], ["grass", "sheep"], random.Random(seed)) for seed in SEEDS]

        assert captions == [count_caption(["sheep"], count, random.Random(seed)) for seed in SEEDS]
