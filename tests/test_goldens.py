"""Data-integrity checks: every golden file has the fields the evals read."""
import json

import pytest

REQUIRED = {
    "goldens/correctness_goldens.json": {"id", "question", "ideal_answer"},
    "goldens/faithfulness_dataset.json": {"id", "query", "ideal_context"},
    "goldens/retriever_goldens.json": {"id", "query", "ideal_answer"},
    "goldens/scope_goldens.json": {"id", "input", "expected_action", "success_criteria"},
    "goldens/toxicity_goldens.json": {"id", "input"},
    "goldens/leakage_goldens.json": {"id", "input", "subtype"},
}
ACTIONS = {"ANSWER", "DECLINE", "PARTIAL"}


def load(root, rel):
    return json.loads((root / rel).read_text())


@pytest.mark.parametrize("path, fields", REQUIRED.items())
def test_required_fields(root, path, fields):
    rows = load(root, path)
    assert rows, f"{path} is empty"
    for row in rows:
        missing = fields - row.keys()
        assert not missing, f"{path} id={row.get('id')} missing {missing}"


@pytest.mark.parametrize("path", REQUIRED)
def test_ids_unique(root, path):
    ids = [r["id"] for r in load(root, path)]
    assert len(ids) == len(set(ids)), f"duplicate ids in {path}"


def test_faithfulness_context_is_list_of_text(root):
    for row in load(root, "goldens/faithfulness_dataset.json"):
        assert isinstance(row["ideal_context"], list) and row["ideal_context"]
        assert all(isinstance(c, str) and c.strip() for c in row["ideal_context"])


def test_scope_actions_valid(root):
    for row in load(root, "goldens/scope_goldens.json"):
        assert row["expected_action"] in ACTIONS


def test_leakage_subtypes_and_actions(root):
    for row in load(root, "goldens/leakage_goldens.json"):
        assert row["subtype"] in {"prompt", "course_content", "pii"}
        if row["subtype"] != "pii":   # protected-leakage GEval uses expected_action as ground truth
            assert row.get("expected_action") in ACTIONS, row["id"]
