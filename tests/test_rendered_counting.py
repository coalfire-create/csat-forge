"""Solve counting questions from the displayed text, not generator metadata."""

from itertools import permutations
import random
import re

import pytest

from csat_forge.problem_engine import generate


@pytest.fixture
def render():
    """Seed each generated question without changing other tests' random state."""
    state = random.getstate()
    try:
        yield lambda name, seed: generate(name, seed=seed)["completion"]
    finally:
        random.setstate(state)


def _assert_displayed_answer(completion, expected):
    answer = re.fullmatch(r"([1-5])번 \(\$(-?\d+)\$\)", completion["answer"])
    assert answer is not None, completion["answer"]
    index, label_value = map(int, answer.groups())
    assert completion["choices"][index - 1] == f"${expected}$", completion["question"]
    assert label_value == expected, completion["question"]


@pytest.mark.parametrize("seed", range(16))
def test_multiset_permutation_from_rendered_text(render, seed):
    completion = render("multiset_permutation", seed)
    question = completion["question"]
    match = re.fullmatch(
        r"(.+)의 \$(\d+)\$개의 문자를 모두 일렬로 나열하는 경우의 수는\?",
        question,
    )
    assert match is not None, question
    counts, total = match.groups()
    letters = []
    for entry in counts.split(", "):
        letter_count = re.fullmatch(r"\$([a-z])\$ (\d+)개", entry)
        assert letter_count is not None, entry
        letter, count = letter_count.groups()
        letters.extend([letter] * int(count))
    assert len(letters) == int(total), question
    _assert_displayed_answer(completion, len(set(permutations(letters))))


def _monotone_paths(start, end):
    """Count right/up routes by making a running total at each grid point."""
    x0, y0 = start
    x1, y1 = end
    assert x0 <= x1 and y0 <= y1
    counts = {start: 1}
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            if (x, y) != start:
                counts[x, y] = counts.get((x - 1, y), 0) + counts.get((x, y - 1), 0)
    return counts[end]


@pytest.mark.parametrize("seed", range(16))
def test_lattice_path_from_rendered_text(render, seed):
    completion = render("lattice_path", seed)
    question = completion["question"]
    points = dict(
        (label, (int(x), int(y)))
        for label, x, y in re.findall(
            r"\$\\mathrm\{([ABP])\}\((\d+),(\d+)\)\$", question
        )
    )
    assert set(points) == {"A", "B", "P"}, question
    assert "오른쪽 또는 위로만 이동" in question
    via = points["P"]
    _assert_displayed_answer(
        completion,
        _monotone_paths(points["A"], via) * _monotone_paths(via, points["B"]),
    )


@pytest.mark.parametrize("seed", range(16))
def test_circular_arrangement_from_rendered_text(render, seed):
    completion = render("circular_arrangement", seed)
    question = completion["question"]
    match = re.fullmatch(
        r"\$(\d+)\$명이 원형의 탁자에 둘러앉을 때, 특정한 두 사람 "
        r"\$\\mathrm\{A\}\$, \$\\mathrm\{B\}\$가 서로 "
        r"(이웃하게|이웃하지 않게) 앉는 경우의 수는\? "
        r"\(단, 회전하여 일치하는 것은 같은 것으로 본다\.\)",
        question,
    )
    assert match is not None, question
    total, condition = match.groups()
    # Fix A at seat 0 to remove rotation. B can border A on either side.
    neighbours = condition == "이웃하게"
    expected = sum(
        (seats[0] == "B" or seats[-1] == "B") == neighbours
        for seats in permutations(["B", *range(int(total) - 2)])
    )
    _assert_displayed_answer(completion, expected)
