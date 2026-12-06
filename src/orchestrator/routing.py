"""Turn the operator's sentence into a plate for each verdict, and into the sort policy's instruction.

    "sort anomalies in red plate"  ->  defective: red, good: blue
    "good cubes go to the red plate"  ->  good: red, defective: blue

The Pi0.5 sort policy was trained on exactly two instructions (72 and 62 episodes):
    "sort the inspected cube in the blue plate"
    "sort the inspected cube in the red plate"
so the orchestrator never forwards the operator's sentence: it picks one of those two.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PLATES = ("red", "blue")
SORT_INSTRUCTION = "sort the inspected cube in the {plate} plate"

_PLATE_WORDS = {"red": "red", "rouge": "red", "blue": "blue", "bleu": "blue", "bleue": "blue"}
_DEFECT = r"anomal\w*|defect\w*|d[ée]fectu\w*|d[ée]faut\w*|bad|broken|damaged|faulty|mauvais\w*|ab[iî]m\w*|cass\w*"
_GOOD = r"good|normal\w*|ok|clean|intact\w*|valid\w*|healthy|bons?|bonnes?|sains?|conformes?"
_TOKEN = re.compile(rf"(?P<defect>\b(?:{_DEFECT})\b)|(?P<good>\b(?:{_GOOD})\b)|(?P<plate>\b(?:{'|'.join(_PLATE_WORDS)})\b)", re.I)


@dataclass(frozen=True)
class Routing:
    defective: str
    good: str
    understood: bool  # False: nothing usable in the sentence, the default routing is used
    note: str

    def plate_for(self, defective: bool) -> str:
        return self.defective if defective else self.good

    def instruction_for(self, defective: bool) -> str:
        return SORT_INSTRUCTION.format(plate=self.plate_for(defective))

    def as_dict(self) -> dict:
        return {"defective": self.defective, "good": self.good, "understood": self.understood, "note": self.note}


def _other(plate: str) -> str:
    return PLATES[1] if plate == PLATES[0] else PLATES[0]


def parse_prompt(text: str, default_defective: str = "red") -> Routing:
    """Each plate colour is given to the closest verdict word before it ("anomalies in red"), else after it."""
    kinds = [(m.lastgroup, m.group(0).lower()) for m in _TOKEN.finditer(text or "")]
    assigned: dict[str, str] = {}
    for i, (kind, word) in enumerate(kinds):
        if kind != "plate":
            continue
        plate = _PLATE_WORDS[word]
        before = next((k for k, _ in reversed(kinds[:i]) if k != "plate"), None)
        after = next((k for k, _ in kinds[i + 1 :] if k != "plate"), None)
        verdict = before if before and before not in assigned else after if after and after not in assigned else before
        if verdict and verdict not in assigned:
            assigned[verdict] = plate

    if "defect" in assigned and "good" in assigned and assigned["defect"] != assigned["good"]:
        return Routing(assigned["defect"], assigned["good"], True, "both plates given")
    if "defect" in assigned:
        return Routing(assigned["defect"], _other(assigned["defect"]), True, "good cubes go to the other plate")
    if "good" in assigned:
        return Routing(_other(assigned["good"]), assigned["good"], True, "defective cubes go to the other plate")
    plates = [_PLATE_WORDS[w] for k, w in kinds if k == "plate"]
    if plates:  # "sort in the red plate": no verdict word, read it as where the defective ones go
        return Routing(plates[0], _other(plates[0]), True, "no verdict word: read as the plate for defective cubes")
    return Routing(default_defective, _other(default_defective), False, "not understood: default routing")
