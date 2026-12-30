import base64
import json

import numpy as np
import pytest
import torch

from drew_training.drawings.codec import VOCAB_SIZE, SpecialToken, decode
from drew_training.export.cases import RecordingDecoder, half_base64, sampling_case, tokenizer_cases, write_cases
from drew_training.model.sampler import Pen, Settings, adjust, advance, allowed, pick
from drew_training.text.vocab import MAX_WORDS, PAD_ID, Vocab

from .conftest import WORD_WIDTH, WORDS

VOCAB = Vocab(
    ids={word: i for i, word in enumerate(["a", "cat", "dog", "on", "the", "hat"], start=1)},
    vectors=np.zeros((WORDS, WORD_WIDTH), dtype=np.float16),
)
SETTINGS = [Settings(), Settings(guidance=0.0, temperature=1.0, top_p=1.0, cache=False)]


def unpack(text: str, steps: int) -> torch.Tensor:
    """Returns base64 16-bit logits as one row pair a step"""
    values = np.frombuffer(base64.b64decode(text), dtype="<f2").astype(np.float32)

    return torch.from_numpy(values.copy()).reshape(steps, 2, VOCAB_SIZE)


def replay(case: dict) -> list[int]:
    """Draws a case's tokens again from its logits and numbers alone, as the page's loop does"""
    settings = Settings(**case["settings"])
    logits = unpack(case["logits"], case["steps"])
    pen, tokens = Pen(), [SpecialToken.START]
    for (conditional, unconditional), uniform in zip(logits, case["uniforms"], strict=True):
        mask = allowed(pen, case["max_tokens"])
        row = adjust(conditional[None].double(), unconditional[None].double(), mask[None], settings)[0]
        tokens.append(pick(row, uniform))
        pen = advance(pen, tokens[-1], case["max_tokens"])

    return tokens


class TestHalfBase64:
    def test_gives_the_values_as_little_endian_16_bit_floats(self):
        values = torch.tensor([[0.5, -2.0], [1e-3, 65504.0]])

        text = half_base64(values)

        assert np.frombuffer(base64.b64decode(text), dtype="<f2").tolist() == values.half().flatten().tolist()


class TestTokenizerCases:
    def test_gives_each_prompts_words_and_ids(self):
        cases = tokenizer_cases(VOCAB, ["A Cat, on the HAT!", "zebra cat"])

        assert cases["cases"] == [
            {"prompt": "A Cat, on the HAT!", "words": ["a", "cat", "on", "the", "hat"], "ids": [1, 2, 4, 5, 6]},
            {"prompt": "zebra cat", "words": ["zebra", "cat"], "ids": [2]},
        ]

    def test_gives_only_the_words_the_prompts_use(self):
        cases = tokenizer_cases(VOCAB, ["the cat", "zebra"])

        assert cases["vocab"] == {"cat": 2, "the": 5}


class TestRecordingDecoder:
    def test_returns_the_last_tokens_logits_rounded_to_16_bits(self, encoder, transformer):
        prefix = encoder(torch.zeros(1, MAX_WORDS, dtype=torch.long))
        tokens = torch.tensor([[SpecialToken.START, 10, 11]])

        logits = RecordingDecoder(transformer)(prefix, tokens)

        assert torch.equal(logits[:, 0], transformer(prefix, tokens)[:, -1].half().float())

    def test_keeps_each_calls_logits(self, encoder, transformer):
        prefix = encoder(torch.zeros(1, MAX_WORDS, dtype=torch.long))
        recorder = RecordingDecoder(transformer)

        outputs = [recorder(prefix, torch.tensor([[SpecialToken.START] * n])) for n in (1, 2)]

        assert [step.tolist() for step in recorder.steps] == [output[:, 0].tolist() for output in outputs]


class TestSamplingCase:
    @pytest.mark.parametrize("settings", SETTINGS)
    def test_draws_a_drawing_whose_strokes_are_its_tokens_decoded(self, encoder, transformer, settings):
        case = sampling_case(encoder, transformer, VOCAB, "a cat on the hat", settings, seed=0)

        assert case["strokes"] == [[list(point) for point in stroke] for stroke in decode(case["tokens"])]

    @pytest.mark.parametrize("settings", SETTINGS)
    def test_records_one_row_pair_and_one_number_a_step(self, encoder, transformer, settings):
        case = sampling_case(encoder, transformer, VOCAB, "the dog", settings, seed=1)

        assert case["steps"] == len(case["tokens"]) - 1 == len(case["uniforms"])
        assert unpack(case["logits"], case["steps"]).shape == (case["steps"], 2, VOCAB_SIZE)

    @pytest.mark.parametrize("settings", SETTINGS)
    @pytest.mark.parametrize("seed", range(4))
    def test_holds_all_another_loop_needs_to_draw_the_same_tokens(self, encoder, transformer, settings, seed):
        case = sampling_case(encoder, transformer, VOCAB, "a cat", settings, seed)

        assert replay(case) == case["tokens"]

    def test_records_the_prompts_ids_and_settings(self, encoder, transformer):
        case = sampling_case(encoder, transformer, VOCAB, "A zebra on the hat", SETTINGS[1], seed=0)

        assert case["ids"] == [1, 4, 5, 6]
        assert case["settings"] == {"guidance": 0.0, "temperature": 1.0, "top_p": 1.0}
        assert case["max_tokens"] == transformer.config.max_tokens

    def test_draws_an_empty_prompt(self, encoder, transformer):
        case = sampling_case(encoder, transformer, VOCAB, "", Settings(), seed=0)

        assert case["ids"] == []
        assert case["tokens"][-1] == SpecialToken.END


class TestWriteCases:
    def test_writes_json_that_reads_back(self, tmp_path):
        cases = {"cases": [{"prompt": "café ☕", "ids": [1, PAD_ID]}]}
        path = tmp_path / "fixtures" / "cases.json"

        size = write_cases(path, cases)

        assert json.loads(path.read_text(encoding="utf-8")) == cases
        assert size == path.stat().st_size
