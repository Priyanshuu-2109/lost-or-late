import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def scorer():
    from tests.tiny import tiny_scorer
    return tiny_scorer()


@pytest.fixture(scope="session")
def questions():
    from src.data import build_question
    from tests.tiny import LEXICON, made_up_rows
    return [build_question(r, LEXICON) for r in made_up_rows(12)]
