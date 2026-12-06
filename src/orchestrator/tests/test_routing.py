import pytest

from routing import parse_prompt


@pytest.mark.parametrize(("text", "defective", "good"), [
    ("sort anomalies in red plate", "red", "blue"),
    ("sort anomalies in the blue plate", "blue", "red"),
    ("put the good cubes in the red plate", "blue", "red"),
    ("defective cubes go in blue and good ones in red", "blue", "red"),
    ("red plate for the anomalies, blue plate for the good ones", "red", "blue"),
    ("mets les cubes défectueux dans l'assiette bleue", "blue", "red"),
    ("les bons cubes dans le rouge", "blue", "red"),
    ("sort in the blue plate", "blue", "red"),
])
def test_prompt_gives_a_plate_to_each_verdict(text, defective, good):
    r = parse_prompt(text)
    assert (r.defective, r.good, r.understood) == (defective, good, True)


def test_unknown_prompt_falls_back_and_says_so():
    r = parse_prompt("do something nice")
    assert (r.defective, r.good, r.understood) == ("red", "blue", False)


def test_instruction_is_one_of_the_two_the_policy_was_trained_on():
    r = parse_prompt("sort anomalies in red plate")
    assert r.instruction_for(True) == "sort the inspected cube in the red plate"
    assert r.instruction_for(False) == "sort the inspected cube in the blue plate"
