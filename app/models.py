from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, create_model

from app.diagnostics import ResponseWarning

class AnalysisRequest(BaseModel):
    """ 
    Input for analysis. Agent gathers its own data
    Users just input the name and optionally the URL and focus
    """
    competitor_name: str = Field(
        description="Name of the competitor to analyze"
        )
    competitor_url: str | None = Field(
        default=None, 
        description="URL of Competitor's official website, used to disambiguate the target (Optional)"
        )
    focus: str | None = Field(
        default=None,
        description="Optional area to focus on, e.g. 'pricing strategy', 'product'"
        )

class SourcedClaim(BaseModel):
    claim: str = Field(description="A specific factual claim about the competitor")
    source_url: str = Field(
        description="The exact URL from the provided sources that supports this claim, copied verbatim",
        json_schema_extra={"format": "uri"},
    )


class PricingClaim(BaseModel):
    # product's description allows a company-wide value too — otherwise a
    # signal like "quote-based, no published pricing" has nowhere honest to
    # go once product is required.
    product: str = Field(
        description=(
            "The specific product or product line this price applies to, or the "
            "company/brand name if the signal is company-wide rather than "
            "product-specific (e.g. 'quote-based, no published pricing')."
        )
    )
    price_signal: str = Field(description="The observed price or pricing indicator for this product")
    source_url: str = Field(
        description="The exact URL from the provided sources that supports this claim, copied verbatim",
        json_schema_extra={"format": "uri"},
    )


class NewsClaim(BaseModel):
    event: str = Field(
        description=(
            "What happened, in one sentence: e.g. exhibited at a trade show, "
            "signed a distributor, entered a market, launched a product."
        )
    )
    source_url: str = Field(
        description="The exact URL of a dated source that reports this event, copied verbatim",
        json_schema_extra={"format": "uri"},
    )


class NewsItem(NewsClaim):
    # Filled in by code from the search result, never by the model, so a
    # date can't be invented or misremembered.
    published_date: date = Field(description="Publication date of the source")


RECENT_NEWS_DESCRIPTION = (
    "Dated events about this competitor from the past year, each citing a dated "
    "source. Leave out anything not about this company, such as market reports "
    "or supplier listings. Empty if no dated source reports an event."
)


class AnalysisResponse(BaseModel):

    """ Structured output of the analysis """

    competitor_name: str = Field(
        description="The competitor analyzed, echoed back for traceability"
    )
    # Deliberately unsourced: a synthesis of many claims below, not one
    # verifiable fact — a single citation here would overclaim.
    summary: str = Field(
        description="High-level overview of the competitor's market position"
    )
    products: list[SourcedClaim] = Field(
        description="Product lines or key products offered, each with a source"
    )
    pricing_signals: list[PricingClaim] = Field(
        description="Per-product pricing signals, each with a source"
    )
    regional_presence: list[SourcedClaim] = Field(
        description="Markets, regions, or customer segments where they operate, each with a source"
    )
    # Deliberately unsourced: the model's own judgment/advice, not a
    # verifiable fact — there's nothing to cite a URL for.
    recommended_actions: list[str] = Field(
        description="Concrete suggested responses based on the findings"
    )


class AnalysisReport(AnalysisResponse):
    # What /analyze returns. A subclass rather than a field on
    # AnalysisResponse, because AnalysisResponse is also the schema the model
    # fills in — warnings are written by code, and the model never sees them.
    # recent_news is added to the model's schema only when a run has dated
    # sources (an enum can't be empty); its dates are always added by code.
    recent_news: list[NewsItem] = Field(
        default_factory=list, description=RECENT_NEWS_DESCRIPTION + " Newest first."
    )
    warnings: list[ResponseWarning] = Field(
        default_factory=list,
        description="Anything that makes this report incomplete — empty when the run went cleanly",
    )


def build_sourced_response_type(urls: list[str], news_urls: list[str] = ()) -> type[AnalysisResponse]:
    # Literal[tuple(urls)] becomes a real JSON Schema "enum" — the model's
    # source_url is constrained to exactly these values, not any string.
    url_type = Literal[tuple(urls)]
    dynamic_claim = create_model(
        "SourcedClaim",
        __base__=SourcedClaim,
        source_url=(url_type, SourcedClaim.model_fields["source_url"]),
    )
    dynamic_pricing = create_model(
        "PricingClaim",
        __base__=PricingClaim,
        source_url=(url_type, PricingClaim.model_fields["source_url"]),
    )
    fields = {
        "products": (list[dynamic_claim], AnalysisResponse.model_fields["products"]),
        "pricing_signals": (list[dynamic_pricing], AnalysisResponse.model_fields["pricing_signals"]),
        "regional_presence": (list[dynamic_claim], AnalysisResponse.model_fields["regional_presence"]),
    }
    if news_urls:
        # Narrower than url_type: only results that came with a publication
        # date, so every news item can be dated from its source.
        dynamic_news = create_model(
            "NewsClaim",
            __base__=NewsClaim,
            source_url=(Literal[tuple(news_urls)], NewsClaim.model_fields["source_url"]),
        )
        fields["recent_news"] = (list[dynamic_news], Field(description=RECENT_NEWS_DESCRIPTION))
    return create_model("AnalysisResponse", __base__=AnalysisResponse, **fields)