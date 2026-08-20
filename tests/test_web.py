import argparse
from http.server import BaseHTTPRequestHandler
import json
import unittest
from unittest.mock import patch

from decodebench.web import (
    ASSETS,
    ChatRuntime,
    build_parser,
    encode_event,
    make_handler,
)
from decodebench.session import InferenceSession


class WebTests(unittest.TestCase):
    def test_web_parser_defaults_to_local_server(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 7860)
        self.assertFalse(args.no_open)
        self.assertEqual(args.attention_backend, "sdpa")
        self.assertTrue(args.compile_model)

    def test_stream_event_is_compact_ndjson(self) -> None:
        encoded = encode_event({"type": "delta", "text": "hello"})
        self.assertTrue(encoded.endswith(b"\n"))
        self.assertEqual(
            json.loads(encoded),
            {"type": "delta", "text": "hello"},
        )

    def test_all_declared_assets_exist(self) -> None:
        from decodebench.web import WEB_ROOT

        for filename, _ in ASSETS.values():
            self.assertTrue((WEB_ROOT / filename).is_file(), filename)

    def test_methodology_page_is_routed_and_documents_experiments(self) -> None:
        from decodebench.web import WEB_ROOT

        self.assertIn("/methodology", ASSETS)
        self.assertIn("/methodology/", ASSETS)
        html = (WEB_ROOT / "methodology.html").read_text(encoding="utf-8")
        self.assertIn("Optimization work", html)
        self.assertIn("Measurement procedure", html)
        self.assertIn("Recorded experiments", html)
        self.assertIn("Current conclusions", html)
        self.assertNotIn("—", html)
        for artifact in (WEB_ROOT.parent.parent / "results").glob("*.json"):
            self.assertIn(artifact.name, html)

    def test_frontend_uses_shared_windows_ten_theme(self) -> None:
        from decodebench.web import WEB_ROOT

        index = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
        methodology = (WEB_ROOT / "methodology.html").read_text(
            encoding="utf-8"
        )
        styles = (WEB_ROOT / "styles.css").read_text(encoding="utf-8")

        self.assertIn("--accent: #107c41", styles)
        self.assertIn('"Segoe UI"', styles)
        self.assertNotIn("window-controls", index)
        self.assertIn("K</span><sup>3</sup>", index)
        for html in (index, methodology):
            self.assertIn('class="topbar"', html)
            self.assertIn('href="/methodology"', html)

    def test_frontend_handles_compiled_runtime_status(self) -> None:
        from decodebench.web import WEB_ROOT

        html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
        javascript = (WEB_ROOT / "app.js").read_text(encoding="utf-8")

        self.assertIn('id="runtime-value"', html)
        self.assertIn('id="reuse-value"', html)
        self.assertIn("status.inference_mode", javascript)
        self.assertIn('status.state === "warming"', javascript)
        self.assertIn("status.compile_fallback_error", javascript)

    def test_reset_restores_only_system_prompt(self) -> None:
        args = argparse.Namespace(
            system_prompt="Be concise.",
            model="model",
            attention_backend="sdpa",
            device="cpu",
            dtype="float16",
            max_context=128,
            max_new_tokens=8,
            thinking=False,
            seed=0,
        )
        runtime = ChatRuntime(args)
        runtime.messages.append({"role": "user", "content": "Hi"})
        self.assertTrue(runtime.reset())
        self.assertEqual(
            runtime.messages,
            [{"role": "system", "content": "Be concise."}],
        )


    def test_load_publishes_model_and_tokenizer(self) -> None:
        args = build_parser().parse_args(["--device", "cpu"])
        model = object()
        tokenizer = object()
        runtime = ChatRuntime(args)

        with patch(
            "decodebench.web.load_model_and_tokenizer",
            return_value=(model, tokenizer),
        ):
            runtime.load()

        self.assertEqual(runtime.state, "ready")
        self.assertIs(runtime.model, model)
        self.assertIs(runtime.tokenizer, tokenizer)
        self.assertEqual(runtime.device_name, "cpu")
        self.assertIsInstance(runtime.session, InferenceSession)
        status = runtime.status()
        self.assertTrue(status["compile_requested"])
        self.assertEqual(status["inference_mode"], "eager-fallback")
        self.assertIsNotNone(status["compile_fallback_error"])
        self.assertEqual(status["cached_prompt_tokens"], 0)

    def test_make_handler_returns_request_handler_type(self) -> None:
        args = build_parser().parse_args(["--device", "cpu"])
        runtime = ChatRuntime(args)

        handler_type = make_handler(runtime)

        self.assertTrue(issubclass(handler_type, BaseHTTPRequestHandler))

if __name__ == "__main__":
    unittest.main()
