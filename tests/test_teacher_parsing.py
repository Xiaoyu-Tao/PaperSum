from scholarsum.teacher import extract_improvement_suggestions, parse_precision_score


def test_parse_precision_score() -> None:
    response = "Precision Score: 84\nImprovement Suggestions:\n- tighten the methods sentence"
    assert parse_precision_score(response) == 84


def test_extract_improvement_suggestions() -> None:
    response = "Precision Score: 62\nImprovement Suggestions:\n- fix the background\n- add key results"
    assert extract_improvement_suggestions(response) == "- fix the background\n- add key results"
