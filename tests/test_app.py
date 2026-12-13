import base64
import csv
from html import unescape
import json
import re
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from streamlit.testing.v1 import AppTest

import app
import config
from src.comparison import Comparison, Concern, Evidence, Finding


class AppTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.manifest = root / "manifest.csv"
        self.transcripts = root / "transcripts"
        records = []
        for symbol in ("AAA", "BBB"):
            directory = self.transcripts / symbol
            directory.mkdir(parents=True)
            for quarter in (1, 2, 3):
                record = {
                    "symbol": symbol, "year": 2024, "quarter": quarter,
                    "date": f"2024-0{quarter + 1}-01 17:00:00",
                }
                records.append(record)
                payload = {
                    **record,
                    "transcript_id": f"{symbol}_2024_Q{quarter}",
                    "company_name": f"{symbol} Example Company",
                    "structured_content": [
                        {"speaker": "CEO", "text": f"Demand statement for {symbol} quarter {quarter}."},
                        {"speaker": "Analyst", "text": "What about costs?"},
                        {"speaker": "CFO", "text": "Our cost response."},
                    ],
                }
                (directory / f"2024_Q{quarter}.json").write_text(
                    json.dumps(payload), encoding="utf-8"
                )
                (directory / f"2024_Q{quarter}.txt").write_text(
                    f"Full transcript for {symbol} quarter {quarter}.\nOriginal complete text.",
                    encoding="utf-8", newline="\n",
                )
        with self.manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        settings = patch.multiple(
            config, MANIFEST_PATH=self.manifest, TRANSCRIPTS_DIR=self.transcripts,
            COMPANY_NAMES={**config.COMPANY_NAMES, "AAA": "AAA Example Company", "BBB": "BBB Example Company"},
            FISCAL_YEAR_START_MONTH={**config.FISCAL_YEAR_START_MONTH, "AAA": 1, "BBB": 1},
        )
        settings.start()
        self.addCleanup(settings.stop)
        self.ui = AppTest.from_file(str(config.ROOT_DIR / "app.py"), default_timeout=15)
        self.index = Mock()
        self.graph = Mock()
        self.graph.invoke.return_value = {
            "answer": "Revenue was $94.9 billion [AAA_2024_Q3#chunk_000]",
            "sources": [{
                "id": "AAA_2024_Q3#chunk_000", "transcript_id": "AAA_2024_Q3",
                "text": "Revenue was $94.9 billion.", "metadata": {},
            }],
            "retries": 0, "grade_reason": "Revenue evidence is sufficient.",
        }
        for name, value in (
            ("scripts.create_index.create_client", Mock()),
            ("scripts.create_index.connect_index", self.index),
            ("src.llm.create_embeddings", Mock()),
            ("src.llm.create_chat_model", Mock()),
            ("src.graph.build_graph", self.graph),
        ):
            patcher = patch(name, return_value=value)
            mock = patcher.start()
            if name == "src.graph.build_graph":
                self.build_graph = mock
            self.addCleanup(patcher.stop)
        patcher = patch("src.comparison.generate_comparison", side_effect=self.comparison)
        self.generate_comparison = patcher.start()
        self.addCleanup(patcher.stop)

    def comparison(self, calls, topics):
        earlier, later = calls
        return Comparison(
            findings=[
                Finding(
                    topic=topic, status="Changed",
                    earlier_summary="Earlier demand statement.",
                    later_summary="Later demand statement.",
                    comparison="Demand statements changed between the selected calls.",
                    earlier_evidence=[Evidence(
                        turn_ref=f"{earlier['transcript_id']}:T001",
                        quote=earlier["structured_content"][0]["text"],
                    )],
                    later_evidence=[Evidence(
                        turn_ref=f"{later['transcript_id']}:T001",
                        quote=later["structured_content"][0]["text"],
                    )],
                ) for topic in topics
            ],
            commitments=[],
            concerns=[Concern(
                topic="Costs",
                question=Evidence(turn_ref=f"{later['transcript_id']}:T002", quote="What about costs?"),
                response=[Evidence(turn_ref=f"{later['transcript_id']}:T003", quote="Our cost response.")],
                open_question="Will costs change next quarter?",
            )],
        )

    def prepare(self):
        self.ui.run()
        self.ui.button(key="prepare_comparison").click().run()
        self.assertFalse(self.ui.exception)

    def test_selects_latest_two_and_opens_real_sources(self):
        self.prepare()
        context = self.ui.session_state["context"]
        self.assertEqual([call["quarter"] for call in context["calls"]], [2, 3])
        self.assertEqual(len(self.ui.tabs), 4)
        self.assertTrue(any("AAA_2024_Q2:T001" in item.value for item in self.ui.code))
        references = [
            item.value for item in self.ui.markdown
            if 'href="?transcript=' in item.value and "&amp;turn=" in item.value
        ]
        self.assertTrue(any(
            "transcript=AAA_2024_Q3&amp;turn=1#referenced-passage" in link
            and 'target="_blank"' in link and "CEO" in link
            for link in references
        ))
        self.assertTrue(any(item.value == "**References**" for item in self.ui.markdown))
        self.assertFalse(any("Supporting passage |" in item.label for item in self.ui.expander))
        self.assertIn("Demand statements changed", app.worksheet(context))
        download = self.ui.get("download_button")[0]
        self.assertEqual(download.proto.label, "Download worksheet (PDF)")
        pdf = app.worksheet_pdf(app.worksheet(context))
        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertTrue(pdf.rstrip().endswith(b"%%EOF"))
        self.assertFalse(any("Supporting statement will appear here" in item.value for item in self.ui.caption))
        self.generate_comparison.assert_called_once()

    def test_pdf_preserves_literal_quotes_and_paginates_long_evidence(self):
        markdown = (
            "# Earnings research worksheet\n\n"
            "## Findings\n"
            "> Revenue <reported> & sales were $94.9 billion.\n\n"
            + "> " + "Supporting evidence continued. " * 3000
            + "\n\n## Source transcripts\nAAPL_2024_Q4"
        )
        pdf = app.worksheet_pdf(markdown)
        streams = []
        for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf, re.S):
            data = match[1].strip()
            if data.endswith(b"~>"):
                data = base64.a85decode(data, adobe=True)
            streams.append(zlib.decompress(data))
        text = b"".join(re.findall(
            rb"\(((?:\\.|[^\\)])*)\)\s*Tj", b"\n".join(streams),
        ))
        self.assertTrue(b"Revenue <reported> & sales were $94.9 billion." in text)
        self.assertTrue(b"AAPL_2024_Q4" in text)
        self.assertGreater(len(re.findall(rb"/Type\s*/Page\b", pdf)), 1)

    def test_search_filters_turns_and_handles_no_matches(self):
        self.prepare()
        self.ui.text_input(key="search_AAA_2024_Q2").input("cost").run()
        self.assertFalse(self.ui.exception)
        self.assertEqual(
            len(self.ui.selectbox(key="passage_AAA_2024_Q2_cost").options), 2
        )
        self.ui.text_input(key="search_AAA_2024_Q2").input("no such phrase").run()
        self.assertFalse(self.ui.exception)
        self.assertTrue(any("No literal matches" in item.value for item in self.ui.info))
        self.generate_comparison.assert_called_once()

    def test_comparison_failure_clears_previous_results_and_reports_error(self):
        self.prepare()
        self.generate_comparison.side_effect = ValueError("invalid quote")
        self.ui.button(key="prepare_comparison").click().run()
        self.assertFalse(self.ui.exception)
        self.assertIsNone(self.ui.session_state["context"])
        self.assertTrue(any("No comparison findings were generated" in item.value for item in self.ui.error))

    def submit_question(self, question):
        self.ui.text_input(key="agent_question").input(question)
        next(button for button in self.ui.button if button.label == "Search & answer").click().run()

    def test_agent_query_works_without_comparison_and_preserves_answer_on_scope_change(self):
        self.ui.run()
        self.graph.invoke.assert_not_called()
        self.submit_question("What was Apple's revenue in Q4 fiscal 2024?")
        self.assertFalse(self.ui.exception)
        self.graph.invoke.assert_called_once_with({
            "question": "What was Apple's revenue in Q4 fiscal 2024?",
        })
        self.assertEqual(self.build_graph.call_args.kwargs["backend"], "pinecone")
        self.assertEqual(self.build_graph.call_args.kwargs["namespace"], config.FIXED_NAMESPACE)
        self.assertEqual(self.build_graph.call_args.kwargs["mode"], "dense")
        self.index.close.assert_called_once()
        self.assertTrue(any("Revenue was $94.9 billion." in item.value for item in self.ui.text))
        answer = next(item.value for item in self.ui.markdown if 'class="financial-answer"' in item.value)
        self.assertIn("?transcript=AAA_2024_Q3", answer)
        self.assertIn("AAA Example Company", answer)
        self.assertNotIn("#chunk_", answer)
        self.assertFalse(any("Retrieval retries:" in item.value for item in self.ui.caption))
        self.ui.selectbox(key="company").select("BBB").run()
        self.assertFalse(self.ui.exception)
        self.assertIsNone(self.ui.session_state["context"])
        self.assertIn("qa_result", self.ui.session_state)
        self.graph.invoke.assert_called_once()
        self.ui.button(key="prepare_comparison").click().run()
        self.assertEqual(self.ui.session_state["context"]["calls"][1]["symbol"], "BBB")

    def test_empty_query_and_failure_do_not_leave_a_stale_answer(self):
        self.ui.run()
        self.submit_question(" ")
        self.graph.invoke.assert_not_called()
        self.assertTrue(any("Enter a question" in item.value for item in self.ui.warning))
        self.submit_question("Revenue?")
        self.graph.invoke.side_effect = ValueError("invalid evidence")
        self.submit_question("Different question?")
        self.assertFalse(self.ui.exception)
        self.assertNotIn("qa_result", self.ui.session_state)
        self.assertTrue(any("No answer was generated" in item.value for item in self.ui.error))
        self.assertEqual(self.index.close.call_count, 2)

    def test_plot_request_renders_chart_instead_of_a_prose_agent_answer(self):
        record = app.read_manifest(self.manifest)[0]
        rows = [{
            "record": {**record, "quarter": quarter, "transcript_id": f"AAA_2024_Q{quarter}"},
            "period": f"FY2024 Q{quarter}", "revenue": float(quarter * 10),
            "quote": f"Total revenue was {quarter * 10} billion.",
        } for quarter in (1, 2, 3)]
        with patch("src.charts.create_revenue_chart", return_value=rows) as chart:
            self.ui.run()
            self.submit_question("Plot a trend graph of Apple's revenue")
            self.assertFalse(self.ui.exception)
            chart.assert_called_once()
            self.graph.invoke.assert_not_called()
            self.assertEqual(len(self.ui.get("vega_lite_chart")), 1)
            self.assertNotIn("qa_result", self.ui.session_state)
            self.ui.selectbox(key="company").select("BBB").run()
            chart.assert_called_once()
            self.ui.button(key="clear_chart").click().run()
            self.assertNotIn("qa_chart", self.ui.session_state)

    def test_refusal_renders_without_sources_and_can_be_cleared(self):
        self.graph.invoke.return_value = {
            "answer": "Not found in the indexed transcripts.", "sources": [],
            "retries": 1, "grade_reason": "No evidence.",
        }
        self.ui.run()
        self.submit_question("What did Tesla report?")
        self.assertFalse(self.ui.exception)
        self.assertTrue(any("Not found in the indexed transcripts." in item.value for item in self.ui.markdown))
        self.ui.button(key="clear_answer").click().run()
        self.assertNotIn("qa_result", self.ui.session_state)
        self.graph.invoke.assert_called_once()

    def test_highlighting_escapes_content_and_matches_literal_text(self):
        highlighted = app.highlighted_text("<script>Demand & demand</script>", "demand")
        self.assertIn("&lt;script&gt;", highlighted)
        self.assertNotIn("<script>", highlighted)
        self.assertEqual(highlighted.count("<mark>"), 2)
        self.assertIn("&amp;", highlighted)
        self.assertIn("<mark>a.b</mark>", app.highlighted_text("a.b axb", "a.b"))
        self.assertEqual(app.call_date("2024-10-31 17:00:00"), "31 Oct 2024")

    def test_transcript_link_opens_complete_original_file_without_agent_request(self):
        self.ui.query_params["transcript"] = "AAA_2024_Q3"
        self.ui.run()
        self.assertFalse(self.ui.exception)
        self.assertTrue(any(
            item.value == "Full transcript for AAA quarter 3.\nOriginal complete text."
            for item in self.ui.text
        ))
        self.assertFalse(self.ui.text_input)
        self.graph.invoke.assert_not_called()

    def test_reference_route_highlights_the_selected_original_passage(self):
        text = (
            "CEO: Demand statement for AAA quarter 3.\n"
            "Analyst: What about costs?\nCFO: Our cost response."
        )
        (self.transcripts / "AAA" / "2024_Q3.txt").write_text(
            text, encoding="utf-8", newline="\n",
        )
        self.ui.query_params.update({"transcript": "AAA_2024_Q3", "turn": "2"})
        self.ui.run()
        self.assertFalse(self.ui.exception)
        html = next(
            item.proto.body for item in self.ui.get("html")
            if '<mark id="referenced-passage"' in item.proto.body
        ).split("<script>", 1)[0]
        selected = re.search(r'<mark\b[^>]*>(.*?)</mark>', html, re.S)[1]
        self.assertEqual(unescape(selected), "Analyst: What about costs?")
        self.assertEqual(unescape(re.sub(r"<[^>]+>", "", html)), text)
        self.graph.invoke.assert_not_called()

    def test_qa_citation_opens_and_highlights_its_chunk_without_another_model_call(self):
        text = "Introduction.\r\nRevenue was $94.9 billion.\r\nEnd of transcript."
        (self.transcripts / "AAA" / "2024_Q3.txt").write_bytes(text.encode("utf-8"))
        path = Path(self.temporary.name) / "fixed.jsonl"
        path.write_text(json.dumps({
            "id": "AAA_2024_Q3#chunk_000", "text": "Revenue was $94.9 billion.",
            "metadata": {
                "transcript_id": "AAA_2024_Q3", "chunk_index": 0,
                "strategy": config.FIXED_NAMESPACE,
            },
        }) + "\n", encoding="utf-8")
        with patch.dict(config.CHUNK_PATHS, {config.FIXED_NAMESPACE: path}):
            self.ui.run()
            self.submit_question("What was revenue?")
            source = self.ui.session_state["qa_result"]["sources"][0]
            answer = next(
                item.value for item in self.ui.markdown
                if 'class="financial-answer"' in item.value
            )
            url = unescape(re.search(r'href="([^"]+)"', answer)[1])
            self.assertEqual(urlsplit(url).fragment, "referenced-passage")
            self.ui.query_params.update({
                key: values[0] for key, values in parse_qs(urlsplit(url).query).items()
            })
            self.ui.run()
            self.assertFalse(self.ui.exception)
            html = next(
                item.proto.body for item in self.ui.get("html")
                if '<mark id="referenced-passage"' in item.proto.body
            ).split("<script>", 1)[0]
            selected = re.search(r'<mark\b[^>]*>(.*?)</mark>', html, re.S)[1]
            self.assertEqual(unescape(selected), source["text"])
            self.assertEqual(unescape(re.sub(r"<[^>]+>", "", html)), text)
            self.graph.invoke.assert_called_once()

    def test_chunk_selection_preserves_namespace_and_repeated_passage_position(self):
        text = "Revenue <total> & sales.\r\nMiddle passage.\r\nRevenue <total> & sales."
        paths = {}
        for namespace, chunks in (
            (config.FIXED_NAMESPACE, ["Revenue <total> & sales.", "Revenue <total> & sales."]),
            (config.SEMANTIC_NAMESPACE, ["Revenue <total> & sales.", "Middle passage."]),
        ):
            path = Path(self.temporary.name) / f"{namespace}.jsonl"
            path.write_text("\n".join(json.dumps({
                "id": f"AAA_2024_Q3#chunk_{index:03d}", "text": chunk,
                "metadata": {
                    "transcript_id": "AAA_2024_Q3", "chunk_index": index, "strategy": namespace,
                },
            }) for index, chunk in enumerate(chunks)), encoding="utf-8")
            paths[namespace] = path
        with patch.dict(config.CHUNK_PATHS, paths):
            fixed = app.referenced_chunk(
                text, "AAA_2024_Q3", "AAA_2024_Q3#chunk_001", config.FIXED_NAMESPACE,
            )
            semantic = app.referenced_chunk(
                text, "AAA_2024_Q3", "AAA_2024_Q3#chunk_001", config.SEMANTIC_NAMESPACE,
            )
            self.assertIn("Middle passage.", fixed.split("<mark")[0])
            selected = re.search(r'<mark\b[^>]*>(.*?)</mark>', semantic, re.S)[1]
            self.assertEqual(unescape(selected), "Middle passage.")
            self.assertEqual(unescape(re.sub(r"<[^>]+>", "", fixed)), text)
            for chunk, namespace in (
                ("AAA_2024_Q3#chunk_999", config.FIXED_NAMESPACE),
                ("BBB_2024_Q3#chunk_001", config.FIXED_NAMESPACE),
                ("AAA_2024_Q3#chunk_001", "../.env"),
            ):
                with self.subTest(chunk=chunk, namespace=namespace), self.assertRaises(ValueError):
                    app.referenced_chunk(text, "AAA_2024_Q3", chunk, namespace)

    def test_reference_selection_handles_repeated_passages_and_invalid_turns(self):
        turns = [
            {"speaker": "CEO", "text": "<growth> & demand."},
            {"speaker": "CEO", "text": "<growth> & demand."},
        ]
        text = "CEO: <growth> & demand.\nCEO: <growth> & demand.\nEnd of transcript."
        html = app.referenced_transcript(text, turns, "2")
        self.assertIn("CEO: &lt;growth&gt; &amp; demand.", html.split("<mark")[0])
        self.assertEqual(unescape(re.sub(r"<[^>]+>", "", html)), text)
        for turn in ("0", "-1", "3", "unknown"):
            with self.subTest(turn=turn), self.assertRaises(ValueError):
                app.referenced_transcript(text, turns, turn)
        with self.assertRaisesRegex(ValueError, "does not match"):
            app.referenced_transcript("Different original file.", turns, "1")

        original = "CEO : First line.\r\nSecond line.\r\nAnalyst: Next question."
        html = app.referenced_transcript(
            original, [{"speaker": "CEO", "text": "First line.\nSecond line."}], "1",
        )
        selected = re.search(r'<mark\b[^>]*>(.*?)</mark>', html, re.S)[1]
        self.assertEqual(unescape(selected), "CEO : First line.\r\nSecond line.")
        self.assertEqual(unescape(re.sub(r"<[^>]+>", "", html)), original)

    def test_transcript_route_rejects_unknown_ids_and_reports_missing_files(self):
        self.ui.query_params["transcript"] = "../.env"
        self.ui.run()
        self.assertFalse(self.ui.exception)
        self.assertTrue(any("not in the available corpus" in item.value for item in self.ui.error))
        self.ui.query_params["transcript"] = "AAA_2024_Q3"
        (self.transcripts / "AAA" / "2024_Q3.txt").unlink()
        self.ui.run()
        self.assertFalse(self.ui.exception)
        self.assertTrue(any("Cannot open the transcript file" in item.value for item in self.ui.error))
        self.graph.invoke.assert_not_called()

    def test_linked_answer_escapes_text_and_rejects_unknown_source(self):
        result = self.graph.invoke.return_value
        result["answer"] = "<script>alert(1)</script> [AAA_2024_Q3#chunk_000]"
        rendered = app.linked_answer(result, app.read_manifest(self.manifest))
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        result["sources"][0]["transcript_id"] = "UNKNOWN"
        with self.assertRaisesRegex(ValueError, "not in the transcript manifest"):
            app.linked_answer(result, app.read_manifest(self.manifest))
    def test_later_quarter_constrains_earlier_and_topics_are_required(self):
        self.ui.run()
        self.ui.selectbox(key="later_AAA").select(1).run()
        self.assertEqual(
            self.ui.selectbox(key="earlier_AAA_1").options,
            ["FY2024 Q1 (Jan 2024 - Mar 2024)"],
        )
        for checkbox in self.ui.checkbox:
            checkbox.uncheck()
        self.ui.run()
        self.assertTrue(self.ui.button(key="prepare_comparison").disabled)
        self.assertTrue(any("at least one research topic" in item.value for item in self.ui.warning))

    def test_missing_manifest_and_transcript_show_errors(self):
        self.manifest.unlink()
        self.ui.run()
        self.assertFalse(self.ui.exception)
        self.assertTrue(any("Cannot load" in item.value for item in self.ui.error))

    def test_company_names_and_fiscal_spans_use_company_calendar(self):
        self.ui.run()
        self.assertEqual(self.ui.selectbox(key="company").options, [
            "AAA Example Company", "BBB Example Company",
        ])
        self.assertEqual(app.fiscal_span("AAPL", 2024), "Oct 2023 - Sep 2024")
        self.assertEqual(app.fiscal_span("MSFT", 2024, 1), "Jul 2023 - Sep 2023")
        self.assertEqual(app.fiscal_span("NVDA", 2024, 4), "Nov 2023 - Jan 2024")
        self.assertEqual(app.fiscal_span("AMZN", 2024, 4), "Oct 2024 - Dec 2024")
        self.assertEqual(app.fiscal_span("JPM", 2024), "Jan 2024 - Dec 2024")

    def test_missing_selected_transcript_does_not_open_workspace(self):
        (self.transcripts / "AAA" / "2024_Q3.json").unlink()
        self.ui.run()
        self.ui.button(key="prepare_comparison").click().run()
        self.assertFalse(self.ui.exception)
        self.assertIsNone(self.ui.session_state["context"])
        self.assertTrue(any("Cannot open" in item.value for item in self.ui.error))


if __name__ == "__main__":
    unittest.main()
