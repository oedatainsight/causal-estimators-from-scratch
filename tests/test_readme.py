"""Run the README's examples and check the results its comments promise."""

import re
from pathlib import Path

import pytest

from causal_estimators.cli import main

README = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
PROMISE = re.compile(r"^print\((.+)\)\s+# (close to|covers) 1\.0\b", re.M)


def test_examples_run_and_keep_their_promises():
    namespace = {}
    checked = 0
    for block in re.findall(r"```python\n(.*?)```", README, re.S):
        exec(block, namespace)
        for expression, promise in PROMISE.findall(block):
            result = eval(expression, namespace)
            if promise == "covers":
                low, high = result
                assert low <= 1.0 <= high, expression
            else:
                assert result == pytest.approx(1.0, abs=0.05), expression
            checked += 1
    assert checked >= 15


def test_printed_comparison_table_is_what_the_command_prints(capsys):
    command = re.search(r"^causal-estimators (compare --simulate .+)$", README, re.M).group(1)
    assert main(command.split()) == 0
    assert capsys.readouterr().out.strip() in README


def test_contents_links_point_at_real_headings():
    headings = re.findall(r"^## (.+)$", README, re.M)
    anchors = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}
    links = re.findall(r"\]\(#(.+?)\)", README)
    assert links and set(links) <= anchors
