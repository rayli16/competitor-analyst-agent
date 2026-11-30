"""Recent news in /analyze: news searches ask Tavily for the past year, only
results that came with a publication date can be cited as news, and the date
in the report comes from the search result, never from the model."""

from datetime import date
from types import SimpleNamespace
from typing import get_args

import pytest
from anthropic.types import ToolUseBlock
from pydantic import ValidationError

from app import agent
from app.models import AnalysisRequest
from app.prompts import build_synthesis_message, extract_dated_urls, format_result, parse_published_date
from app.tools.tavily_search import TavilySearchClient
from evals.search_cache import CachedSearchClient

# ---- search client ----


class RecordingTavily:
    def __init__(self, api_key):
        self.kwargs = None

    def search(self, query, **kwargs):
        self.kwargs = kwargs
        return {
            "results": [
                {"title": "T", "url": "https://a.example", "content": "c", "published_date": "Sat, 12 Sep 2026 05:41:21 GMT"},
                {"title": "U", "url": "https://b.example", "content": "c"},
            ]
        }


def recording_client():
    fakes = []
    client = TavilySearchClient(api_keys=["k"], client_factory=lambda api_key: fakes.append(RecordingTavily(api_key)) or fakes[-1])
    return client, fakes[0]


def test_news_search_asks_for_the_past_year_and_keeps_dates():
    client, fake = recording_client()
    results = client.search("Acme", topic="news")
    assert fake.kwargs["topic"] == "news" and fake.kwargs["time_range"] == "year"
    assert results[0]["published_date"] == "Sat, 12 Sep 2026 05:41:21 GMT"
    assert "published_date" not in results[1]


def test_general_search_is_unchanged():
    client, fake = recording_client()
    client.search("Acme")
    assert "topic" not in fake.kwargs and "time_range" not in fake.kwargs


# ---- dates ----


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Sat, 12 Sep 2026 05:41:21 GMT", date(2026, 9, 12)),
        ("2026-05-09T00:00:00Z", date(2026, 5, 9)),
        ("", None),
        (None, None),
        ("last Tuesday", None),
    ],
)
def test_parse_published_date(raw, expected):
    assert parse_published_date(raw) == expected


def test_only_the_line_under_the_title_counts_as_the_date():
    dated = format_result({"title": "A", "url": "https://a.example", "content": "c", "published_date": "2026-09-12"})
    # A page whose own text mentions a date, with no published_date from Tavily.
    undated = format_result({"title": "B", "url": "https://b.example", "content": "Published: 2026-01-01"})
    assert extract_dated_urls([("q", dated + "\n\n" + undated)]) == {"https://a.example": date(2026, 9, 12)}


# ---- synthesis schema ----


def news_urls(response_type) -> tuple[str, ...]:
    claim = get_args(response_type.model_fields["recent_news"].annotation)[0]
    return get_args(claim.model_fields["source_url"].annotation)


def test_only_dated_sources_can_be_cited_as_news():
    findings = [
        ("q", format_result({"title": "A", "url": "https://a.example", "content": "c", "published_date": "2026-09-12"})),
        ("q", format_result({"title": "B", "url": "https://b.example", "content": "c"})),
    ]
    message, response_type = build_synthesis_message("Analyze Acme", findings)
    assert news_urls(response_type) == ("https://a.example",)
    assert "https://a.example (published 2026-09-12)" in message
    with pytest.raises(ValidationError):
        response_type.model_validate(
            {
                "competitor_name": "Acme",
                "summary": "s",
                "products": [],
                "pricing_signals": [],
                "regional_presence": [],
                "recommended_actions": [],
                "recent_news": [{"event": "e", "source_url": "https://b.example"}],
            }
        )


def test_without_dated_sources_the_model_is_not_asked_for_news():
    findings = [("q", format_result({"title": "B", "url": "https://b.example", "content": "c"}))]
    _, response_type = build_synthesis_message("Analyze Acme", findings)
    assert "recent_news" not in response_type.model_fields


# ---- end to end through /analyze ----


class NewsSearch:
    """General searches return an undated page; news searches return two dated posts."""

    def __init__(self):
        self.topics = []

    def search(self, query, max_results=5, topic="general"):
        self.topics.append(topic)
        if topic == "news":
            return [
                {"title": "Old", "url": "https://acme.example/old", "content": "c", "published_date": "Fri, 16 Jan 2026 00:00:00 GMT"},
                {"title": "New", "url": "https://acme.example/new", "content": "c", "published_date": "Sat, 12 Sep 2026 05:41:21 GMT"},
            ]
        return [{"title": "Home", "url": "https://acme.example", "content": "c"}]


class NewsLLM:
    """One turn with a general and a news search, then finish_research; the
    report cites the older post first."""

    def __init__(self):
        self.turns = 0

    def complete_with_tools(self, system_prompt, messages, tools):
        self.turns += 1
        if self.turns == 1:
            return SimpleNamespace(
                content=[
                    ToolUseBlock(type="tool_use", id="s1", name="search", input={"query": "Acme products"}),
                    ToolUseBlock(type="tool_use", id="n1", name="search_news", input={"query": "Acme"}),
                ]
            )
        return SimpleNamespace(content=[ToolUseBlock(type="tool_use", id="f", name="finish_research", input={})])

    def complete_structured(self, system_prompt, message, output_format, output_config=None):
        return output_format.model_validate(
            {
                "competitor_name": "Acme",
                "summary": "s",
                "products": [{"claim": "c", "source_url": "https://acme.example"}],
                "pricing_signals": [],
                "regional_presence": [],
                "recommended_actions": [],
                "recent_news": [
                    {"event": "Exhibited at a trade show", "source_url": "https://acme.example/old"},
                    {"event": "Signed a distributor", "source_url": "https://acme.example/new"},
                ],
            }
        )


def test_report_news_is_dated_by_code_newest_first(monkeypatch):
    search = NewsSearch()
    monkeypatch.setattr(agent, "tavily_client", search)
    report = agent.run_agentic_analysis(NewsLLM(), AnalysisRequest(competitor_name="Acme"))
    assert search.topics == ["general", "news"]
    assert [(n.event, n.published_date) for n in report.recent_news] == [
        ("Signed a distributor", date(2026, 9, 12)),
        ("Exhibited at a trade show", date(2026, 1, 16)),
    ]
    assert report.warnings == []


# ---- eval cache ----


def test_cache_keeps_news_and_general_results_apart(tmp_path):
    search = NewsSearch()
    cache = CachedSearchClient(search, tmp_path / "c.json")
    general = cache.search("Acme")
    news = cache.search("Acme", topic="news")
    assert general != news and search.topics == ["general", "news"]
