import pytest

from rules.title_fit import title_fits, title_matches_role

CASES = [
    ("AI Security Engineer", "AI Engineer", True),
    ("Machine Learning Engineer", "AI Engineer", True),
    ("Senior LLM Engineer", "AI Engineer", True),
    ("DevOps Engineer", "AI Engineer", False),
    ("iOS Engineer", "AI Engineer", False),
    ("Founding Full Stack Engineer", "AI Engineer", True),
    ("Founding Account Executive", "AI Engineer", False),
    ("Forward Deployed Engineer", "AI Engineer", True),
    ("Platform Engineering Lead", "AI Engineer", False),
    # known miss of the rule: no AI word, no accept phrase
    ("Member of Technical Staff", "AI Engineer", False),
]


@pytest.mark.parametrize(("title", "role", "expected"), CASES)
def test_title_fits(title, role, expected):
    assert title_fits(title, role) is expected


def test_matches_role_generic_role_accepts_all():
    assert title_matches_role("Chef de Partie", "Software Engineer")


def test_matches_role_distinctive_word_required():
    assert title_matches_role("Senior Backend Engineer", "Backend Engineer")
    assert not title_matches_role("Frontend Engineer", "Backend Engineer")
