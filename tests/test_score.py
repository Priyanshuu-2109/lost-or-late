import os

import numpy as np
import pytest
import torch

from src import score
from src.data import build_question
from tests.tiny import LEXICON, made_up_rows


def check_last_tokens(tokenizer, question):
    for version, key in (("devanagari", "deva"), ("romanized", "roman")):
        prompt = score.build_prompt(tokenizer, question, version)
        text, offsets, start_from = prompt["text"], prompt["offsets"], 0
        for word, position, length in zip(question["words"], prompt["positions"], prompt["lengths"]):
            # Find each word again by searching the text in order, independent of the stored spans.
            start = text.index(word[key], start_from)
            end = start_from = start + len(word[key])
            a, b = offsets[position]
            assert a < end <= b                                   # the word ends inside this token
            assert position + 1 == len(offsets) or offsets[position + 1][1] > end or offsets[position + 1][0] >= end
            assert offsets[position - length + 1][0] <= start     # and the count reaches its start


def test_position_is_the_last_token_of_the_word(scorer, questions):
    for question in questions:
        check_last_tokens(scorer.tokenizer, question)


def test_one_start_token_and_single_token_labels(scorer, questions):
    tok = scorer.tokenizer
    for version in ("english", "devanagari", "romanized"):
        ids = score.build_prompt(tok, questions[0], version)["ids"]
        assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
    ids = score.alone_prompt(tok, "भारत")["ids"]
    assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
    assert len(set(score.label_ids(tok))) == 4
    with pytest.raises(ValueError):
        score.encode(tok, tok.bos_token * 2 + "x")


def test_versions_differ_only_in_the_question_text(scorer, questions):
    def frame(version):
        text = score.build_prompt(scorer.tokenizer, questions[0], version)["text"]
        for field in questions[0][version]:
            text = text.replace(field, "#", 1)
        return text
    assert frame("devanagari") == frame("romanized") == frame("english")


def test_scores_match_the_full_model(scorer, questions):
    ids = score.build_prompt(scorer.tokenizer, questions[0], "romanized")["ids"]
    with torch.no_grad():
        logits = scorer.model(input_ids=torch.tensor([ids])).logits[0, -1, scorer.labels]
    assert np.allclose(scorer.score(ids), logits.numpy(), atol=1e-4)


def test_margin():
    assert score.margin([1.0, 3.0, 2.0, 0.0], 1) == 1.0
    assert score.margin([1.0, 3.0, 2.0, 0.0], 0) == -2.0


def test_float16_is_refused():
    with pytest.raises(ValueError):
        score.load_gemma({}, "float16", "nowhere")


@pytest.mark.skipif(not os.environ.get("GEMMA_TOKENIZER"), reason="set GEMMA_TOKENIZER to the real tokenizer folder")
def test_positions_with_the_real_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ["GEMMA_TOKENIZER"])
    assert len(set(score.label_ids(tok))) == 4
    for row in made_up_rows(30):
        check_last_tokens(tok, build_question(row, LEXICON))
