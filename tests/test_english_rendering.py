"""English rendering for the first bilingual generator."""

import re

import pytest
from sympy import Rational, simplify
from sympy.parsing.latex import parse_latex

from csat_forge import generate, verify
from csat_forge.cli import main


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_conditional_probability_english_keeps_the_seeded_answer(seed):
    english = generate("conditional_prob", seed=seed, lang="en")
    korean = generate("conditional_prob", seed=seed)
    assert korean == generate("conditional_prob", seed=seed, lang="ko")
    assert english["spec"] == korean["spec"]
    assert verify(english)
    en, ko = english["completion"], korean["completion"]
    assert en["choices"] == ko["choices"]
    assert en["answer"] == ko["answer"]
    assert en["trap_map"] == ko["trap_map"]

    # Independently re-solve from the percentages in the rendered question.
    boys, girls, boys_glasses, girls_glasses = map(int, re.findall(r"(\d+)\\%", en["question"]))
    assert boys + girls == 100
    expected = Rational(girls * girls_glasses, boys * boys_glasses + girls * girls_glasses)
    answer_index = int(en["answer"].split("번", 1)[0]) - 1
    assert simplify(parse_latex(en["choices"][answer_index].strip("$")) - expected) == 0
    assert en["question"].endswith("what is the probability that the student is a girl?")
    assert "Answer: choice" in en["explanation"]


def test_cli_renders_an_english_problem(capsys):
    assert main(["gen", "--topic", "conditional_prob", "--seed", "0", "--lang", "en"]) == 0
    output = capsys.readouterr().out
    assert "At a school" in output
    assert "Answer:" in output
    assert not re.search(r"[\uac00-\ud7a3]", output)


def test_english_requires_a_supported_topic(capsys):
    with pytest.raises(ValueError, match="conditional_prob"):
        generate("log_equation", seed=0, lang="en")
    with pytest.raises(SystemExit) as error:
        main(["gen", "--lang", "en"])
    assert error.value.code == 2
    assert "--lang en requires --topic conditional_prob" in capsys.readouterr().err
