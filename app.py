"""Earnings research workspace with grounded Q&A and local source browsing."""

import csv
import json
import logging
import os
import re
from datetime import datetime
from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode

import streamlit as st
import pandas as pd
from openai import OpenAIError
from pinecone.exceptions import PineconeException
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFError, TTFont
from reportlab.platypus import LayoutError, Paragraph, SimpleDocTemplate, Spacer

import config
from src.graph import Source, State
from src.comparison import Comparison, Evidence, generate_comparison
from src.charts import create_revenue_chart, is_chart_request

logger = logging.getLogger(__name__)


TOPICS = {
    "Demand & growth": (
        "What changed in customer demand and the sources of growth?",
        "Separate pricing, sales volume, product mix, and management expectations.",
    ),
    "Outlook & guidance": (
        "Did management revise its outlook or the assumptions behind it?",
        "Check that statements refer to the same future period and metric.",
    ),
    "Costs & margins": (
        "What changed in cost pressures and expected profitability?",
        "Distinguish temporary pressures from ongoing spending and investment.",
    ),
    "Risks & analyst concerns": (
        "Which uncertainties received new or greater attention?",
        "Use the actual question and response, not tone alone.",
    ),
}


def fiscal_span(symbol: str, year: int, quarter: int | None = None) -> str:
    first_month = config.FISCAL_YEAR_START_MONTH[symbol]
    first_year = year - int(first_month != 1)
    offset = 0 if quarter is None else (quarter - 1) * 3
    months = []
    for delta in (offset, offset + (11 if quarter is None else 2)):
        calendar_year, month = divmod(first_year * 12 + first_month - 1 + delta, 12)
        months.append(datetime(calendar_year, month + 1, 1).strftime("%b %Y"))
    return " - ".join(months)


def period(record: dict) -> str:
    return (
        f"FY{record['year']} Q{record['quarter']} "
        f"({fiscal_span(record['symbol'], record['year'], record['quarter'])})"
    )


def call_date(value: str) -> str:
    return datetime.fromisoformat(value).strftime("%d %b %Y")


def highlighted_text(text: str, query: str) -> str:
    parts = []
    end = 0
    if query:
        for match in re.finditer(re.escape(query), text, flags=re.IGNORECASE):
            parts.extend([
                escape(text[end:match.start()]),
                f"<mark>{escape(match.group())}</mark>",
            ])
            end = match.end()
    parts.append(escape(text[end:]))
    return '<div style="white-space:pre-wrap;overflow-wrap:anywhere">' + "".join(parts) + "</div>"


def ask_agent(question: str) -> State:
    from scripts.create_index import connect_index, create_client
    from src.graph import build_graph
    from src.llm import create_chat_model, create_embeddings

    client = create_client()
    index = connect_index(client)
    try:
        graph = build_graph(
            index, create_embeddings(), create_chat_model(),
            namespace=config.FIXED_NAMESPACE, mode="dense",
            backend="pinecone", client=client,
        )
        return graph.invoke({"question": question})
    finally:
        index.close()


def transcript_url(record: dict, turn: int | None = None, *, source: Source | None = None) -> str:
    params = {"transcript": record["transcript_id"]}
    if turn is not None and source is not None:
        raise ValueError("A transcript link cannot select both a turn and a chunk.")
    if turn is not None:
        params["turn"] = str(turn)
    if source is not None:
        namespace = source["metadata"].get("namespace", config.FIXED_NAMESPACE)
        if namespace not in config.CHUNK_PATHS or source["transcript_id"] != record["transcript_id"]:
            raise ValueError("Answer source has an invalid namespace or transcript.")
        params.update({"chunk": source["id"], "namespace": namespace})
    return "?" + urlencode(params) + (
        "#referenced-passage" if turn is not None or source is not None else ""
    )


def linked_answer(result: State, records: list[dict]) -> str:
    available = {record["transcript_id"]: record for record in records}
    sources = {source["id"]: source for source in result["sources"]}
    parts = []
    end = 0
    for citation in re.finditer(r"\[([^\[\]\n]+#chunk_\d+)\]", result["answer"]):
        source = sources.get(citation.group(1))
        if source is None or source["transcript_id"] not in available:
            raise ValueError("Answer source is not in the transcript manifest.")
        record = available[source["transcript_id"]]
        label = f"{config.COMPANY_NAMES[record['symbol']]} | {period(record)}"
        parts.extend([
            escape(result["answer"][end:citation.start()]),
            f'<a href="{escape(transcript_url(record, source=source), quote=True)}" target="_blank" '
            f'rel="noopener noreferrer">{escape(label)}</a>',
        ])
        end = citation.end()
    parts.append(escape(result["answer"][end:]))
    return '<div class="financial-answer">' + "".join(parts) + "</div>"


def render_query(records: list[dict]) -> None:
    st.subheader("Search & ask")
    st.caption(
        "Ask a standalone question across all 40 indexed calls. Include the company "
        "and fiscal period; comparison selections below do not restrict this search. "
        "Q&A uses Azure OpenAI and hosted Pinecone reranking. Revenue charts "
        "check each requested quarter's transcript directly."
    )
    with st.form("agent_query"):
        question = st.text_input(
            "Your financial question", key="agent_question",
            placeholder="What was Apple's revenue in Q4 fiscal 2024?",
        )
        submitted = st.form_submit_button("Search & answer", type="primary")
    if submitted:
        st.session_state.pop("qa_result", None)
        st.session_state.pop("qa_chart", None)
        st.session_state.pop("qa_question", None)
        if not question.strip():
            st.warning("Enter a question before searching.")
        else:
            try:
                with st.spinner("Retrieving evidence and checking the answer..."):
                    if is_chart_request(question):
                        chart = create_revenue_chart(question.strip(), records, read_transcript)
                    else:
                        result = ask_agent(question.strip())
                        linked_answer(result, records)
            except (OpenAIError, PineconeException, OSError, ValueError) as error:
                logger.error("Financial Q&A request failed: %s", type(error).__name__)
                st.error(
                    f"Search failed ({type(error).__name__}). "
                    + (str(error) if isinstance(error, ValueError) else
                       "Check Azure/Pinecone configuration, connectivity and quota, then retry.")
                    + " No answer was generated."
                )
            else:
                if is_chart_request(question):
                    st.session_state["qa_chart"] = chart
                else:
                    st.session_state["qa_result"] = result
                st.session_state["qa_question"] = question.strip()
    if "qa_chart" in st.session_state:
        rows = st.session_state["qa_chart"]
        company = config.COMPANY_NAMES[rows[0]["record"]["symbol"]]
        st.subheader(f"{company} | Quarterly revenue")
        st.caption("Total reported company revenue, USD billions. Fiscal quarter labels; not calendar quarters.")
        frame = pd.DataFrame({
            "Fiscal quarter": [row["period"] for row in rows],
            "Revenue (USD billions)": [row["revenue"] for row in rows],
        })
        st.vega_lite_chart(frame, {
            "mark": {"type": "line", "point": True},
            "encoding": {
                "x": {"field": "Fiscal quarter", "type": "ordinal", "sort": frame["Fiscal quarter"].tolist()},
                "y": {"field": "Revenue (USD billions)", "type": "quantitative", "scale": {"zero": False}},
                "tooltip": [
                    {"field": "Fiscal quarter", "type": "ordinal"},
                    {"field": "Revenue (USD billions)", "type": "quantitative", "format": ".1f"},
                ],
            },
            "config": {"axis": {"labelFont": "Arial", "titleFont": "Arial"}},
        }, width="stretch")
        missing = [row["period"] for row in rows if row["revenue"] is None]
        if missing:
            st.warning("No verified revenue for: " + ", ".join(missing) + ". Missing points are not estimated.")
        with st.expander("Chart data and transcript sources"):
            st.dataframe(frame, hide_index=True)
            for row in rows:
                if row["revenue"] is not None:
                    st.markdown(
                        f"**{row['period']}: ${row['revenue']:g} billion** "
                        f"[Open transcript]({transcript_url(row['record'])})"
                    )
                    with st.expander(f"Supporting passage | {row['period']}"):
                        st.text(row["quote"])
        if st.button("Clear chart", key="clear_chart"):
            st.session_state.pop("qa_chart", None)
            st.session_state.pop("qa_question", None)
            st.rerun()
    if "qa_result" in st.session_state:
        result = st.session_state["qa_result"]
        st.caption(f"Question: {st.session_state['qa_question']}")
        st.markdown(linked_answer(result, records), unsafe_allow_html=True)
        with st.expander("How the answer was checked"):
            st.write(result["grade_reason"])
            st.write(
                "The agent can search again once with a rewritten query if the "
                "first set of passages is insufficient. This is an evidence-search "
                "retry, not a network retry."
            )
            st.write(f"Additional evidence searches: {result['retries']}")
        available = {record["transcript_id"]: record for record in records}
        for number, source in enumerate(result["sources"], start=1):
            record = available[source["transcript_id"]]
            with st.expander(f"Evidence excerpt {number}"):
                st.link_button(
                    f"Open full transcript: {config.COMPANY_NAMES[record['symbol']]} | {period(record)}",
                    transcript_url(record, source=source),
                )
                st.text(source["text"])
        if st.button("Clear answer", key="clear_answer"):
            st.session_state.pop("qa_result", None)
            st.session_state.pop("qa_question", None)
            st.rerun()


def read_manifest(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            symbol = row["symbol"]
            year, quarter = int(row["year"]), int(row["quarter"])
            if not re.fullmatch(r"[A-Z0-9.-]+", symbol) or not 1 <= quarter <= 4:
                raise ValueError("Invalid company or fiscal quarter in the manifest.")
            if symbol not in config.COMPANY_NAMES or symbol not in config.FISCAL_YEAR_START_MONTH:
                raise ValueError("Company display name or fiscal calendar is not configured.")
            records.append({
                "symbol": symbol,
                "year": year,
                "quarter": quarter,
                "date": row["date"],
                "transcript_id": f"{symbol}_{year}_Q{quarter}",
            })
    identifiers = [row["transcript_id"] for row in records]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("The manifest contains duplicate transcript IDs.")
    return sorted(records, key=lambda row: (row["symbol"], row["year"], row["quarter"]))


def read_transcript(record: dict) -> dict:
    path = (
        config.TRANSCRIPTS_DIR
        / record["symbol"]
        / f"{record['year']}_Q{record['quarter']}.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if any(payload[field] != record[field] for field in (
        "transcript_id", "symbol", "year", "quarter", "date"
    )):
        raise ValueError("Transcript metadata does not match the manifest.")
    turns = payload["structured_content"]
    if not isinstance(turns, list) or not turns:
        raise ValueError("Transcript has no speaker turns.")
    if any(
        not isinstance(turn, dict)
        or any(not isinstance(turn.get(field), str) for field in ("speaker", "text"))
        for turn in turns
    ):
        raise ValueError("Transcript contains malformed speaker turns.")
    return payload


def marked_transcript(text: str, start: int, end: int) -> str:
    return (
        '<div style="white-space:pre-wrap;overflow-wrap:anywhere">'
        + escape(text[:start])
        + '<mark id="referenced-passage" style="background:#fff3c4;color:#1f2937;'
        'scroll-margin-top:5rem">'
        + escape(text[start:end])
        + "</mark>"
        + escape(text[end:])
        + "</div>"
    )


def referenced_chunk(text: str, transcript_id: str, chunk_id: str, namespace: str) -> str:
    if namespace not in config.CHUNK_PATHS or not re.fullmatch(
        re.escape(transcript_id) + r"#chunk_[0-9]+", chunk_id,
    ):
        raise ValueError("The referenced chunk or namespace is invalid.")
    with config.CHUNK_PATHS[namespace].open(encoding="utf-8") as stream:
        chunks = [json.loads(line) for line in stream if line.strip()]
    chunks = sorted(
        (chunk for chunk in chunks if chunk["metadata"]["transcript_id"] == transcript_id),
        key=lambda chunk: chunk["metadata"]["chunk_index"],
    )
    if not any(chunk["id"] == chunk_id for chunk in chunks):
        raise ValueError("The referenced chunk is not in this transcript.")
    cursor = 0
    for chunk in chunks:
        if chunk["metadata"]["strategy"] != namespace or not chunk["text"].strip():
            raise ValueError("The referenced chunk has invalid source metadata or text.")
        pattern = r"\s+".join(re.escape(word) for word in chunk["text"].split())
        match = re.compile(pattern).search(text, cursor)
        if match is None:
            raise ValueError("The referenced chunk does not match the original transcript.")
        if chunk["id"] == chunk_id:
            return marked_transcript(text, match.start(), match.end())
        cursor = match.start() + 1
    raise ValueError("The referenced chunk could not be located.")


def referenced_transcript(text: str, turns: list[dict], turn: str) -> str:
    if not re.fullmatch(r"[1-9][0-9]*", turn) or int(turn) > len(turns):
        raise ValueError("The referenced passage is not in this transcript.")
    cursor = 0
    for item in turns[:int(turn)]:
        if not item["text"]:
            raise ValueError("The referenced passage has no source text.")
        pattern = r"\r?\n".join(
            re.escape(line) for line in item["text"].replace("\r\n", "\n").split("\n")
        )
        match = re.compile(pattern).search(text, cursor)
        if match is None:
            raise ValueError("The referenced passage does not match the original transcript file.")
        start, cursor = match.span()
        header_start = text.rfind("\n", 0, start) + 1
        if re.fullmatch(re.escape(item["speaker"]) + r"\s*:\s*", text[header_start:start]):
            start = header_start
    return marked_transcript(text, start, cursor)


def render_transcript(records: list[dict], transcript_id: str) -> None:
    record = next((row for row in records if row["transcript_id"] == transcript_id), None)
    if record is None:
        st.error("This transcript is not in the available corpus.")
        st.link_button("Back to search", "?")
        return
    path = config.TRANSCRIPTS_DIR / record["symbol"] / f"{record['year']}_Q{record['quarter']}.txt"
    try:
        content = path.read_bytes()
        text = content.decode("utf-8")
    except (OSError, UnicodeError) as error:
        logger.error("Transcript file could not be opened: %s", type(error).__name__)
        st.error(f"Cannot open the transcript file ({type(error).__name__}). Check the local export.")
        st.link_button("Back to search", "?")
        return
    st.subheader(config.COMPANY_NAMES[record["symbol"]])
    st.write(period(record))
    st.caption(f"Call date: {call_date(record['date'])} | Original file: {path.name}")
    st.link_button("Back to search", "?")
    st.download_button("Download transcript file", content, file_name=path.name, mime="text/plain")
    st.subheader("Full transcript")
    if "turn" in st.query_params or "chunk" in st.query_params:
        try:
            if "turn" in st.query_params and "chunk" in st.query_params:
                raise ValueError("The link selects both a turn and a chunk.")
            if "chunk" in st.query_params:
                html = referenced_chunk(
                    text, transcript_id, st.query_params["chunk"],
                    st.query_params.get("namespace", config.FIXED_NAMESPACE),
                )
            else:
                call = read_transcript(record)
                html = referenced_transcript(text, call["structured_content"], st.query_params["turn"])
        except (OSError, UnicodeError, ValueError, KeyError) as error:
            logger.error("Referenced transcript passage could not be opened: %s", type(error).__name__)
            st.error(f"Cannot open the referenced passage ({type(error).__name__}).")
            return
        st.html(
            html + """<script>
            requestAnimationFrame(() => {
                document.getElementById("referenced-passage")?.scrollIntoView({block: "start"});
            });
            </script>""",
            unsafe_allow_javascript=True,
        )
    else:
        st.text(text)


def worksheet(context: dict) -> str:
    earlier, later = context["calls"]
    lines = [
        "# Earnings research worksheet",
        "",
        "**AI-generated comparison; verify the supporting transcript quotes.**",
        "",
        f"Company: {later['company_name']} ({later['symbol']})",
        "",
        f"Earlier: {period(earlier)} | Call date: {call_date(earlier['date'])}",
        "",
        f"Later: {period(later)} | Call date: {call_date(later['date'])}",
        "",
        "## Findings",
    ]
    analysis: Comparison = context["analysis"]
    for finding in analysis.findings:
        lines.extend([
            "", f"### {finding.topic} | {finding.status}", finding.comparison,
            "",
            f"Earlier: {finding.earlier_summary if finding.earlier_evidence else 'No supporting statement found.'}",
            "",
            f"Later: {finding.later_summary if finding.later_evidence else 'No supporting statement found.'}",
            "",
        ])
        for evidence in [*finding.earlier_evidence, *finding.later_evidence]:
            lines.append(f'> {evidence.quote}\nSource: {evidence.turn_ref}')
    lines.extend(["", "## Management commitments"])
    for commitment in analysis.commitments:
        lines.extend(["", f"### {commitment.commitment} | {commitment.status}", commitment.explanation])
        for evidence in [*commitment.earlier_evidence, *commitment.later_evidence]:
            lines.append(f'> {evidence.quote}\nSource: {evidence.turn_ref}')
    lines.extend(["", "## Analyst concerns"])
    for concern in analysis.concerns:
        lines.extend(["", f"### {concern.topic}", concern.open_question])
        for evidence in [concern.question, *concern.response]:
            lines.append(f'> {evidence.quote}\nSource: {evidence.turn_ref}')
    lines.extend([
        "",
        "## Evidence checklist",
        "- Cite statements from both calls with speaker and turn reference.",
        "- Separate management claims from interpretation.",
        "- Check fiscal periods, units, and GAAP/non-GAAP definitions.",
        "- Missing search results do not prove a topic was not discussed.",
        "",
        "## Source transcripts",
        earlier["transcript_id"],
        later["transcript_id"],
    ])
    return "\n".join(lines) + "\n"


@st.cache_data(show_spinner=False)
def worksheet_pdf(markdown: str) -> bytes:
    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    regular, bold = fonts / "arial.ttf", fonts / "arialbd.ttf"
    if regular.is_file() and bold.is_file():
        if "Arial" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("Arial", str(regular)))
            pdfmetrics.registerFont(TTFont("Arial-Bold", str(bold)))
        body_font, heading_font = "Arial", "Arial-Bold"
    else:
        logger.warning("Arial fonts unavailable; using Helvetica for the PDF export.")
        body_font, heading_font = "Helvetica", "Helvetica-Bold"

    styles = getSampleStyleSheet()
    styles["BodyText"].fontName = body_font
    styles["BodyText"].fontSize = 10
    styles["BodyText"].leading = 14
    for name in ("Heading1", "Heading2", "Heading3"):
        styles[name].fontName = heading_font
    quote_style = ParagraphStyle(
        "Evidence", parent=styles["BodyText"], leftIndent=12,
        fontSize=9, leading=13, textColor=colors.HexColor("#333333"),
    )
    warning_style = ParagraphStyle(
        "Warning", parent=styles["BodyText"], fontName=heading_font,
    )
    story = []
    for line in markdown.splitlines():
        if not line.strip():
            story.append(Spacer(1, 6))
            continue
        style = styles["BodyText"]
        bullet = None
        if line.startswith("### "):
            line, style = line[4:], styles["Heading3"]
        elif line.startswith("## "):
            line, style = line[3:], styles["Heading2"]
        elif line.startswith("# "):
            line, style = line[2:], styles["Heading1"]
        elif line.startswith("> "):
            line, style = line[2:], quote_style
        elif line.startswith("- "):
            line, bullet = line[2:], "-"
        elif line.startswith("**") and line.endswith("**"):
            line, style = line[2:-2], warning_style
        story.append(Paragraph(escape(line), style, bulletText=bullet))

    output = BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm,
        title="Earnings research worksheet",
    )

    def page_number(canvas, doc):
        canvas.saveState()
        canvas.setFont(body_font, 9)
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=page_number, onLaterPages=page_number)
    return output.getvalue()


def source_viewer(call: dict, label: str) -> None:
    st.subheader(label)
    st.caption(period(call))
    st.caption(f"Call date: {call_date(call['date'])} | {call['transcript_id']}")
    query = st.text_input(
        "Search speaker or passage",
        key=f"search_{call['transcript_id']}",
        placeholder="Try: demand, guidance, or a speaker name",
    ).strip().casefold()
    turns = call["structured_content"]
    matches = [
        index for index, turn in enumerate(turns)
        if query in f"{turn['speaker']} {turn['text']}".casefold()
    ]
    st.caption(f"{len(matches)} of {len(turns)} speaker turns match. Literal search, not AI retrieval.")
    if not matches:
        st.info("No literal matches. Try another term; this is not evidence of absence.")
        return
    selected = st.selectbox(
        "Matching passage",
        matches,
        format_func=lambda index: (
            f"T{index + 1:03d} | {turns[index]['speaker']} | "
            f"{' '.join(turns[index]['text'].split())[:85]}"
        ),
        key=f"passage_{call['transcript_id']}_{query}",
    )
    st.code(f"[{call['transcript_id']}:T{selected + 1:03d}]", language=None)
    with st.container(border=True, height=280):
        text = f"{turns[selected]['speaker']}\n\n{turns[selected]['text']}"
        if query:
            st.html(highlighted_text(text, query))
        else:
            st.text(text)
    with st.expander("Surrounding speaker turns"):
        for index in range(max(0, selected - 1), min(len(turns), selected + 2)):
            text = f"T{index + 1:03d} | {turns[index]['speaker']}\n{turns[index]['text']}"
            if query:
                st.html(highlighted_text(text, query))
            else:
                st.text(text)


def render_workspace(context: dict) -> None:
    earlier, later = context["calls"]
    st.subheader(later["company_name"])
    st.caption(f"Earlier: {period(earlier)} | Later: {period(later)}")
    metrics = st.columns(2)
    metrics[0].metric("Source calls", "2")
    metrics[1].metric(
        "Speaker turns",
        str(sum(len(call["structured_content"]) for call in context["calls"])),
    )
    analysis: Comparison = context["analysis"]
    changes, commitments, concerns, sources = st.tabs([
        "Key changes", "Commitments", "Analyst concerns", "Source transcripts"
    ])
    with changes:
        for finding in analysis.findings:
            with st.container(border=True):
                st.subheader(finding.topic)
                st.write(f"**{finding.status}**")
                st.markdown(
                    f'<div class="financial-answer comparison-summary">{escape(finding.comparison)}</div>',
                    unsafe_allow_html=True,
                )
                left, right = st.columns(2)
                for column, call, summary, evidence in (
                    (left, earlier, finding.earlier_summary, finding.earlier_evidence),
                    (right, later, finding.later_summary, finding.later_evidence),
                ):
                    with column:
                        st.write(f"**{period(call)}**")
                        st.write(summary if evidence else "No supporting statement found in this call.")
                render_references(
                    [*finding.earlier_evidence, *finding.later_evidence], context["calls"],
                )
    with commitments:
        if not analysis.commitments:
            st.info("No explicit management commitments were found for the selected topics.")
        for commitment in analysis.commitments:
            with st.container(border=True):
                st.subheader(commitment.commitment)
                st.write(f"**{commitment.status}**")
                st.write(commitment.explanation)
                render_references(
                    [*commitment.earlier_evidence, *commitment.later_evidence], context["calls"],
                )
        st.caption("Reported outcomes reflect management statements. Missing later evidence is not proof of failure.")
    with concerns:
        if not analysis.concerns:
            st.info("No relevant analyst exchanges were found for the selected topics.")
        for concern in analysis.concerns:
            with st.container(border=True):
                st.subheader(concern.topic)
                st.write("**Analyst question**")
                st.write(concern.question.quote)
                st.write("**Management response**")
                if concern.response:
                    for response in concern.response:
                        st.write(response.quote)
                else:
                    st.write("No supporting response found in this call.")
                st.write(f"**Open research question:** {concern.open_question}")
                render_references([concern.question, *concern.response], context["calls"])
    with sources:
        st.caption(
            "Original local transcripts. Turn references are navigation IDs, not "
            "evidence that a comparison has been performed."
        )
        for column, call, label in zip(
            st.columns(2), context["calls"], ("Earlier call", "Later call")
        ):
            with column:
                source_viewer(call, label)

    st.divider()
    heading, export = st.columns([3, 1])
    heading.subheader("Research worksheet")
    heading.caption("Save this comparison and its supporting passages as a PDF.")
    try:
        pdf = worksheet_pdf(worksheet(context))
    except (OSError, ValueError, LayoutError, TTFError):
        logger.exception("Worksheet PDF export failed")
        export.error("Could not create the PDF. Please try again.")
    else:
        earlier = context["calls"][0]
        export.download_button(
            "Download worksheet (PDF)",
            pdf,
            file_name=(
                f"{later['symbol']}_FY{earlier['year']}_Q{earlier['quarter']}"
                f"_to_FY{later['year']}_Q{later['quarter']}_worksheet.pdf"
            ),
            mime="application/pdf",
            width="stretch",
        )


def render_references(evidence: list[Evidence], calls: tuple[dict, dict]) -> None:
    if not evidence:
        return
    st.write("**References**")
    seen = set()
    for item in evidence:
        if item.turn_ref in seen:
            continue
        seen.add(item.turn_ref)
        transcript_id, turn_id = item.turn_ref.rsplit(":T", 1)
        call = next(call for call in calls if call["transcript_id"] == transcript_id)
        speaker = call["structured_content"][int(turn_id) - 1]["speaker"]
        label = f"{call['company_name']} | {period(call)} | {speaker}"
        st.markdown(
            f'<a href="{escape(transcript_url(call, int(turn_id)), quote=True)}" '
            f'target="_blank" rel="noopener noreferrer">{escape(label)}</a>',
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(page_title="Earnings Lens", page_icon=":bar_chart:", layout="wide")
    st.markdown(
        """
        <style>
        .stApp { background: var(--background-color); }
        .stApp, .stApp :is(div, p, h1, h2, h3, h4, h5, h6, button, input, textarea,
                          label, li, pre, code),
        .stApp [data-baseweb="select"] div {
            font-family: Arial, sans-serif;
        }
        .financial-answer {
            font-family: Arial, sans-serif;
            font-size: 1.25rem;
            font-weight: 600;
            line-height: 1.7;
            color: var(--text-color);
            overflow-wrap: anywhere;
        }
        .financial-answer a { text-decoration: underline; font-weight: 600; }
        .comparison-summary { font-size: 1rem; line-height: 1.4; margin-bottom: 1rem; }
        .block-container { max-width: 1440px; padding-top: 1.5rem; }
        [data-testid="stMetric"] {
            border: 1px solid rgba(128,128,128,.25);
            border-radius: 12px; padding: 1rem;
        }
        h1 {
            letter-spacing: -.04em;
            font-size: clamp(1.6rem, 3vw, 2rem);
            overflow-wrap: break-word;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Earnings Lens")
    st.caption("Search financial answers. Compare quarters. Follow the evidence.")
    st.session_state.setdefault("context", None)
    if st.session_state["context"] is not None and "analysis" not in st.session_state["context"]:
        st.session_state["context"] = None
        st.info("Prepare comparison again to generate real findings for your selected calls.")

    try:
        records = read_manifest(config.MANIFEST_PATH)
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Cannot load the local corpus manifest ({type(error).__name__}).")
        st.code(r".\.venv\Scripts\python.exe scripts\explore.py", language=None)
        st.stop()
    if not records:
        st.warning("The corpus manifest is empty. Export transcripts before creating a comparison.")
        st.stop()
    if "transcript" in st.query_params:
        render_transcript(records, st.query_params["transcript"])
        return

    with st.sidebar:
        st.header("Earnings Lens")
        st.caption("Financial Q&A / Transcript research")
        st.divider()
        st.markdown("**Your research workflow**")
        st.write("1. Ask a financial question")
        st.write("2. Choose two fiscal quarters")
        st.write("3. Verify the source passages")
        st.write("4. Prepare a research brief")
        st.divider()
        st.metric("Local transcripts", len(records))
        st.caption("Historical corpus, not a live earnings feed.")
        st.caption("Companies: " + ", ".join(
            config.COMPANY_NAMES[symbol] for symbol in sorted({row["symbol"] for row in records})
        ))

    render_query(records)
    st.divider()
    st.caption("Prepare comparison analyzes both selected calls with Azure OpenAI. Quotes are checked against the originals; verify interpretations.")
    with st.expander("Comparison setup", expanded=st.session_state["context"] is None):
        company_column, earlier_column, later_column = st.columns(3)
        company = company_column.selectbox(
            "Company", sorted({row["symbol"] for row in records}),
            format_func=lambda symbol: config.COMPANY_NAMES[symbol], key="company",
        )
        available = [row for row in records if row["symbol"] == company]
        if len(available) < 2:
            st.warning("This company needs at least two available quarters for a comparison.")
            st.session_state["context"] = None
            st.stop()
        later_index = later_column.selectbox(
            "Later fiscal quarter",
            list(range(1, len(available))),
            index=len(available) - 2,
            format_func=lambda index: period(available[index]),
            key=f"later_{company}",
        )
        earlier_index = earlier_column.selectbox(
            "Earlier fiscal quarter",
            list(range(later_index)),
            index=later_index - 1,
            format_func=lambda index: period(available[index]),
            key=f"earlier_{company}_{later_index}",
        )
        selected = (available[earlier_index], available[later_index])
        st.caption(
            f"Call dates: {call_date(selected[0]['date'])} / {call_date(selected[1]['date'])}. "
            "Month spans are approximate fiscal-calendar guides, not exact reporting dates."
        )
        st.caption(" | ".join(
            f"FY{year}: {fiscal_span(company, year)}"
            for year in sorted({row["year"] for row in selected})
        ))
        st.markdown("**Research focus**")
        focus_columns = st.columns(2)
        topics = [
            topic for index, topic in enumerate(TOPICS)
            if focus_columns[index % 2].checkbox(
                topic, value=True, key=f"focus_{index}",
            )
        ]
        signature = tuple(row["transcript_id"] for row in selected) + tuple(topics)
        if st.session_state.get("selection") != signature:
            st.session_state["selection"] = signature
            st.session_state["context"] = None
        st.caption("Select topics above, then open the comparison workspace.")
        if st.button(
            "Prepare comparison", type="primary", disabled=not topics,
            key="prepare_comparison",
        ):
            st.session_state["context"] = None
            try:
                calls = (read_transcript(selected[0]), read_transcript(selected[1]))
            except (OSError, ValueError, KeyError, TypeError) as error:
                st.error(
                    f"Cannot open the selected transcripts ({type(error).__name__}). "
                    "Check the local exports and manifest before retrying."
                )
            else:
                try:
                    with st.spinner("Comparing both transcripts and verifying supporting quotes..."):
                        analysis = generate_comparison(calls, topics)
                except (OpenAIError, OSError, ValueError) as error:
                    logger.error("Comparison generation failed: %s", type(error).__name__)
                    st.error(
                        f"Comparison failed ({type(error).__name__}). Check Azure configuration "
                        "and quota, then retry. No comparison findings were generated."
                    )
                else:
                    st.session_state["context"] = {"calls": calls, "topics": topics, "analysis": analysis}
        if not topics:
            st.warning("Choose at least one research topic.")

    if st.session_state["context"] is None:
        st.info("Choose your scope, then prepare a comparison to open the research workspace.")
        columns = st.columns(3)
        for column, title, description in zip(
            columns,
            ("Spot the shift", "Check the promise", "Verify the evidence"),
            (
                "Compare explanations of demand, costs, and outlook.",
                "Trace management targets and timelines between calls.",
                "Read original passages alongside their speaker and call date.",
            ),
        ):
            with column.container(border=True):
                st.markdown(f"#### {title}")
                st.write(description)
    else:
        render_workspace(st.session_state["context"])
    st.caption("Research support, not investment advice. Management statements are not independently verified facts.")


if __name__ == "__main__":
    main()
