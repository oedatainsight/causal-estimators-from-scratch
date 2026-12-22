"""Re-run the worked notebook and check that its saved outputs are current.

A notebook is JSON with code cells that print, so this needs no Jupyter: run
the cells in order in one namespace and compare what they print.
"""

import contextlib
import io
import json
from pathlib import Path

import causal_estimators

NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "one_dataset_every_estimator.ipynb"
CELLS = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
CODE = [cell for cell in CELLS if cell["cell_type"] == "code"]


def test_saved_outputs_match_a_fresh_run():
    namespace = {}
    for number, cell in enumerate(CODE, start=1):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec("".join(cell["source"]), namespace)
        saved = "".join("".join(output["text"]) for output in cell["outputs"])
        assert printed.getvalue() == saved, f"code cell {number}"


def test_uses_every_estimator():
    source = "\n".join("".join(cell["source"]) for cell in CODE)
    # compare() covers difference in means, regression, IPW, AIPW, matching and
    # the T-learner; the rest have to be called by name.
    for name in (
        "compare",
        "t_learner",
        "s_learner",
        "difference_in_differences",
        "wald_estimate",
        "two_stage_least_squares",
    ):
        assert hasattr(causal_estimators, name)
        assert f"{name}(" in source, name
