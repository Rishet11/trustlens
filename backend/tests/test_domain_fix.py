import pytest

from app.agents.domain_reputation import get_domain_score


@pytest.mark.parametrize(
    ("domain", "expected_score"),
    [
        ("wikipedia.org", 0.9),
        ("en.wikipedia.org", 0.9),
        ("www.wikipedia.org", 0.9),
        ("evil.wikipedia.org.fake.com", 0.5),
        ("wikipedia.org.evil.com", 0.5),
        ("fakewikipedia.org", 0.5),
        ("github.com", 0.9),
        ("gist.github.com", 0.9),
        ("evil.github.com.fake.org", 0.5),
    ],
)
def test_domain_score_matches_only_exact_domains_and_subdomains(domain, expected_score):
    assert get_domain_score(domain) == expected_score
