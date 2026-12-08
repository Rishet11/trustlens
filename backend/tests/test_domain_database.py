import pytest

from app.agents.domain_reputation import get_domain_reputation


@pytest.mark.parametrize(
    ("domain", "expected_score", "expected_category"),
    [
        ("reuters.com", 0.95, "news"),
        ("apnews.com", 0.95, "news"),
        ("cdc.gov", 0.95, "health"),
        ("some.agency.gov", 0.90, "government"),
        ("nature.com", 0.95, "science"),
        ("stanford.edu", 0.85, "academic"),
        ("github.com", 0.90, "tech"),
        ("gist.github.com", 0.90, "tech"),
        ("random-blog.com", 0.5, "unknown"),
        ("example.com", 0.20, "placeholder"),
    ],
)
def test_domain_reputation(domain, expected_score, expected_category):
    result = get_domain_reputation(domain)
    assert abs(result["score"] - expected_score) < 0.01
    assert result["category"] == expected_category
