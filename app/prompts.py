import re
from datetime import date
from email.utils import parsedate_to_datetime

from app.models import AnalysisRequest, AnalysisResponse, build_sourced_response_type

# Separate agent's identity from the specific task
SYSTEM_PROMPT = (
    "You are a competitive intelligence analyst. Given a competitor's name "
    "(and optionally its official website and a focus area), produce a "
    "structured analysis. Be concrete; prefer stating information is "
    "unavailable over inventing figures. Before including a claim, confirm "
    "it's supported by the research findings provided. If you can't find "
    "support for a specific detail, omit it or state it's unavailable "
    "rather than approximating."
)


def build_user_message(request: AnalysisRequest) -> str:
    lines = [f"Analyze the competitor: {request.competitor_name}"]
    # url/focus are optional on the request, so only include what's present.
    if request.competitor_url:
        lines.append(f"Official website (for disambiguation): {request.competitor_url}")
    if request.focus:
        lines.append(f"Focus specifically on: {request.focus}")
    return "\n".join(lines)


# Separate from SYSTEM_PROMPT: this drives research turns (tool use, no
# output schema); SYSTEM_PROMPT still drives only the final synthesis call.
RESEARCH_SYSTEM_PROMPT = (
    "You are a competitive intelligence analyst gathering information about "
    "a competitor using web search. For questions where current information "
    "would change the answer, search before answering rather than answering "
    "from memory. Use search for products, pricing signals, and regional "
    "presence, and search_news for recent news, at most 3 searches per turn. "
    "Once you have enough to cover those areas, call finish_research instead "
    "of replying in text — "
    "the report is written in "
    "a separate step from your search results, so any analysis you write "
    "here is discarded."
)


# Matches the title line dispatch() writes per result: "TITLE (URL)". Anchored
# to the end of the line, not searched anywhere in the text, so a URL merely
# quoted inside a page's own content can't be mistaken for a searched source.
_URL_IN_TITLE_LINE = re.compile(r"\((https?://[^\s)]+)\)\s*$")


_PUBLISHED_LINE = re.compile(r"^Published: (\d{4}-\d{2}-\d{2})$")


def parse_published_date(raw: str | None) -> date | None:
    # Tavily sends RFC 2822 ("Sat, 12 Sep 2026 05:41:21 GMT"); accept ISO
    # too in case that changes. Unparseable means undated, not an error.
    if not raw:
        return None
    try:
        return parsedate_to_datetime(raw).date()
    except (TypeError, ValueError):
        pass
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        return None


def format_result(result: dict[str, str]) -> str:
    # The title line is what extract_source_urls reads; the Published line
    # right under it is what extract_dated_urls reads. It's written even when
    # there's no date, so page content never sits in that position: a page
    # starting with "Published: <date>" would otherwise pass as dated.
    published = parse_published_date(result.get("published_date"))
    return "\n".join(
        [
            f"{result['title']} ({result['url']})",
            f"Published: {published.isoformat() if published else 'unknown'}",
            result["content"],
        ]
    )


def extract_dated_urls(findings: list[tuple[str, str]]) -> dict[str, date]:
    """URL -> publication date, for results that came with one. Only the line
    directly under a result's title line counts, so a date inside page
    content is never read as the publication date."""
    dated: dict[str, date] = {}
    for _, result in findings:
        for block in result.split("\n\n"):
            lines = block.split("\n")
            url = _URL_IN_TITLE_LINE.search(lines[0])
            published = _PUBLISHED_LINE.match(lines[1]) if len(lines) > 1 else None
            if url and published:
                dated.setdefault(url.group(1), date.fromisoformat(published.group(1)))
    return dated


def extract_source_urls(findings: list[tuple[str, str]]) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for _, result in findings:
        for block in result.split("\n\n"):
            first_line = block.split("\n", 1)[0]
            match = _URL_IN_TITLE_LINE.search(first_line)
            if match and match.group(1) not in seen:
                seen.add(match.group(1))
                urls.append(match.group(1))
    return urls


def build_synthesis_message(
    user_message: str, findings: list[tuple[str, str]]
) -> tuple[str, type[AnalysisResponse]]:
    urls = extract_source_urls(findings)
    if not urls:
        # There's no enum to build from zero URLs, and an unconstrained schema
        # would let the model cite anything — so no sources means no
        # synthesis. run_agentic_analysis checks first and reports no_sources.
        raise ValueError("build_synthesis_message needs at least one retrieved source URL")
    dated = extract_dated_urls(findings)
    sections = [f"Search: {query}\nFindings: {result}" for query, result in findings]
    sources = "\n".join(f"- {url} (published {dated[url]})" if url in dated else f"- {url}" for url in urls)
    message = (
        user_message
        + "\n\nResearch findings:\n\n"
        + "\n\n".join(sections)
        + "\n\nAvailable sources (cite only these, exactly as written; "
        + "only sources with a publication date can be cited in recent_news):\n"
        + sources
    )
    # response_type is dynamically narrowed to this run's real URLs — the
    # schema itself won't accept a source_url that wasn't actually found.
    return message, build_sourced_response_type(urls, news_urls=list(dated))
