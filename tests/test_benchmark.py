"""Unit tests for profiler.benchmark module."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from profiler.benchmark import (
    MODEL_PRESETS,
    BenchmarkHardwareSnapshot,
    BenchmarkRun,
    ModelInfo,
    PromptResult,
    SummaryStats,
    compute_summary,
    format_summary_table,
    main,
    parse_streaming_chunks,
    run_benchmark,
    run_prompt,
)


class TestParseStreamingResponse:
    """Test SSE chunk parsing logic."""

    def test_basic_chunks(self):
        lines = [
            'data: {"choices":[{"delta":{"content":"Hello"}}]}',
            'data: {"choices":[{"delta":{"content":" world"}}]}',
            'data: {"choices":[{"delta":{"content":"!"}}]}',
            "data: [DONE]",
        ]
        count, pieces = parse_streaming_chunks(lines)
        assert count == 3
        assert pieces == ["Hello", " world", "!"]
        assert "".join(pieces) == "Hello world!"

    def test_empty_deltas_skipped(self):
        lines = [
            'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            'data: {"choices":[{"delta":{"content":"Yes"}}]}',
            'data: {"choices":[{"delta":{"content":""}}]}',
            "data: [DONE]",
        ]
        count, pieces = parse_streaming_chunks(lines)
        # Empty string content is falsy, so it should be skipped
        assert count == 1
        assert pieces == ["Yes"]

    def test_non_data_lines_ignored(self):
        lines = [
            ": heartbeat",
            "",
            'data: {"choices":[{"delta":{"content":"OK"}}]}',
            "data: [DONE]",
        ]
        count, pieces = parse_streaming_chunks(lines)
        assert count == 1
        assert pieces == ["OK"]

    def test_malformed_json_skipped(self):
        lines = [
            "data: {not valid json}",
            'data: {"choices":[{"delta":{"content":"fine"}}]}',
            "data: [DONE]",
        ]
        count, pieces = parse_streaming_chunks(lines)
        assert count == 1
        assert pieces == ["fine"]

    def test_done_stops_processing(self):
        lines = [
            'data: {"choices":[{"delta":{"content":"A"}}]}',
            "data: [DONE]",
            'data: {"choices":[{"delta":{"content":"B"}}]}',
        ]
        count, pieces = parse_streaming_chunks(lines)
        assert count == 1
        assert pieces == ["A"]


class TestBenchmarkResultSerialization:
    """Test BenchmarkRun round-trip serialization."""

    def _make_run(self) -> BenchmarkRun:
        return BenchmarkRun(
            timestamp="2026-03-29_12-00-00",
            hardware_info=BenchmarkHardwareSnapshot(
                gpu_name="NVIDIA A10",
                gpu_vram_total_mb=23028,
                gpu_vram_used_before_mb=512,
                gpu_vram_used_after_mb=8192,
                system_ram_total_mb=65536,
                system_ram_used_mb=4096,
            ),
            model_info=ModelInfo(
                model_id="Qwen/Qwen3.5-35B-A3B",
                quant_type="Q4_K_M",
                backend="llamacpp",
            ),
            prompt_results=[
                PromptResult(
                    prompt_name="short",
                    prompt_text="What is 2+2?",
                    ttft_ms=45.2,
                    tokens_per_second=82.3,
                    total_tokens=12,
                    wall_clock_s=0.146,
                    generation_text="4",
                ),
                PromptResult(
                    prompt_name="medium",
                    prompt_text="Explain CPUs",
                    ttft_ms=102.5,
                    tokens_per_second=65.1,
                    total_tokens=210,
                    wall_clock_s=3.225,
                    prompt_eval_time_ms=80.0,
                    generation_text="A CPU works by...",
                ),
            ],
            summary=SummaryStats(
                avg_ttft_ms=73.85,
                avg_tokens_per_second=73.7,
                total_prompts=2,
                successful_prompts=2,
                total_wall_clock_s=3.371,
            ),
        )

    def test_serialize_to_json(self):
        run = self._make_run()
        d = run.to_dict()
        text = json.dumps(d)
        assert '"timestamp"' in text
        assert '"hardware_info"' in text
        assert '"prompt_results"' in text

    def test_round_trip(self):
        run = self._make_run()
        d = run.to_dict()
        text = json.dumps(d)
        restored_d = json.loads(text)
        restored = BenchmarkRun.from_dict(restored_d)

        assert restored.timestamp == run.timestamp
        assert restored.hardware_info.gpu_name == "NVIDIA A10"
        assert restored.hardware_info.gpu_vram_total_mb == 23028
        assert restored.model_info.model_id == "Qwen/Qwen3.5-35B-A3B"
        assert restored.model_info.backend == "llamacpp"
        assert len(restored.prompt_results) == 2
        assert restored.prompt_results[0].prompt_name == "short"
        assert restored.prompt_results[0].ttft_ms == 45.2
        assert restored.prompt_results[1].prompt_eval_time_ms == 80.0
        assert restored.summary.avg_ttft_ms == 73.85
        assert restored.summary.successful_prompts == 2

    def test_all_fields_present(self):
        run = self._make_run()
        d = run.to_dict()
        assert "timestamp" in d
        assert "hardware_info" in d
        assert "model_info" in d
        assert "prompt_results" in d
        assert "summary" in d
        hw = d["hardware_info"]
        for key in [
            "gpu_name", "gpu_vram_total_mb", "gpu_vram_used_before_mb",
            "gpu_vram_used_after_mb", "system_ram_total_mb", "system_ram_used_mb",
        ]:
            assert key in hw

    def test_error_field_serializes(self):
        pr = PromptResult(prompt_name="fail", error="Connection refused")
        d = pr.to_dict()
        assert d["error"] == "Connection refused"
        restored = PromptResult(**d)
        assert restored.error == "Connection refused"


class TestFormatSummaryTable:
    """Test that the summary table has expected columns and structure."""

    def _make_results(self):
        results = [
            PromptResult(
                prompt_name="short",
                ttft_ms=40.0,
                tokens_per_second=80.0,
                total_tokens=10,
                wall_clock_s=0.125,
            ),
            PromptResult(
                prompt_name="medium",
                ttft_ms=100.0,
                tokens_per_second=60.0,
                total_tokens=200,
                wall_clock_s=3.333,
            ),
        ]
        summary = compute_summary(results)
        return results, summary

    def test_contains_column_headers(self):
        results, summary = self._make_results()
        table = format_summary_table(results, summary)
        assert "Prompt" in table
        assert "TTFT(ms)" in table
        assert "Tok/s" in table
        assert "Tokens" in table
        assert "Wall(s)" in table
        assert "Status" in table

    def test_contains_prompt_names(self):
        results, summary = self._make_results()
        table = format_summary_table(results, summary)
        assert "short" in table
        assert "medium" in table

    def test_contains_average_row(self):
        results, summary = self._make_results()
        table = format_summary_table(results, summary)
        assert "AVERAGE" in table

    def test_shows_ok_status(self):
        results, summary = self._make_results()
        table = format_summary_table(results, summary)
        assert "OK" in table

    def test_shows_fail_status(self):
        results = [
            PromptResult(prompt_name="broken", error="timeout"),
        ]
        summary = compute_summary(results)
        table = format_summary_table(results, summary)
        assert "FAIL" in table

    def test_summary_stats_correct(self):
        results, summary = self._make_results()
        assert summary.avg_ttft_ms == 70.0
        assert summary.avg_tokens_per_second == 70.0
        assert summary.total_prompts == 2
        assert summary.successful_prompts == 2


def _chunk(delta: dict, finish_reason: str | None = None) -> dict:
    return {"choices": [{"delta": delta, "finish_reason": finish_reason}]}


class _FakeServer:
    """Minimal OpenAI-compatible SSE server for exercising run_prompt/run_benchmark."""

    def __init__(self, chunks: list[dict] | None = None, status: int = 200, body: bytes = b""):
        self.requests: list[tuple[str, dict]] = []
        self.chunks = chunks or []
        self.status = status
        self.body = body
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                outer.requests.append((self.path, json.loads(raw or b"{}")))
                if outer.status != 200:
                    self.send_response(outer.status)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(outer.body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in outer.chunks:
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def log_message(self, format, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    @property
    def base_url(self) -> str:
        host, port = self.httpd.server_address
        return f"http://{host}:{port}"


class TestMuseGlimmerPreset:
    """Muse-Glimmer is an opt-in benchmark preset with its own request settings."""

    def test_preset_is_preconfigured(self):
        preset = MODEL_PRESETS["muse-glimmer"]
        assert preset.base_url == "http://127.0.0.1:8020"
        assert preset.model == "muse-glimmer"
        assert preset.max_tokens >= 4096
        assert preset.timeout_s == 600.0
        assert preset.reasoning_effort == "low"
        assert preset.separate_reasoning is True

    def test_preset_sends_settings_and_splits_reasoning(self):
        chunks = [
            _chunk({"reasoning_content": "Let me think."}),
            _chunk({"reasoning_content": " 2+2=4."}),
            _chunk({"content": "4"}),
            _chunk({}, "stop"),
        ]
        with _FakeServer(chunks) as server:
            result = run_prompt(
                server.base_url + "/v1",
                "short",
                "What is 2+2?",
                model="muse-glimmer",
                max_tokens=4096,
                timeout_s=600.0,
                reasoning_effort="low",
                separate_reasoning=True,
            )

        assert result.error is None
        assert result.generation_text == "4"
        assert result.total_tokens == 1
        assert result.reasoning_tokens == 2
        path, payload = server.requests[0]
        assert path == "/v1/chat/completions"
        assert payload["model"] == "muse-glimmer"
        assert payload["max_tokens"] == 4096
        assert payload["reasoning_effort"] == "low"
        assert payload["stream"] is True
        for key in ("temperature", "top_p", "top_k"):
            assert key not in payload

    def test_length_without_content_is_a_clear_error(self):
        chunks = [
            _chunk({"reasoning_content": "thinking"}),
            _chunk({"reasoning_content": "more thinking"}),
            _chunk({}, "length"),
        ]
        with _FakeServer(chunks) as server:
            result = run_prompt(
                server.base_url,
                "short",
                "What is 2+2?",
                model="muse-glimmer",
                max_tokens=16,
                reasoning_effort="low",
                separate_reasoning=True,
            )

        assert result.total_tokens == 0
        assert result.generation_text == ""
        assert result.reasoning_tokens == 2
        assert result.error is not None
        assert "finish_reason=length" in result.error
        assert "max_tokens=16" in result.error

    def test_truncated_answer_is_an_error(self):
        chunks = [
            _chunk({"reasoning_content": "thinking"}),
            _chunk({"content": "4"}),
            _chunk({}, "length"),
        ]
        with _FakeServer(chunks) as server:
            result = run_prompt(
                server.base_url,
                "short",
                "What is 2+2?",
                model="muse-glimmer",
                max_tokens=32,
                reasoning_effort="low",
                separate_reasoning=True,
            )

        assert result.generation_text == "4"
        assert result.total_tokens == 1
        assert result.error is not None
        assert "truncated" in result.error
        assert "finish_reason=length" in result.error

    def test_default_mode_keeps_existing_reasoning_fallback(self):
        chunks = [
            _chunk({"reasoning_content": "hidden"}),
            _chunk({"content": "answer"}),
            _chunk({}, "stop"),
        ]
        with _FakeServer(chunks) as server:
            result = run_prompt(server.base_url, "short", "hi", model="some-model")

        assert result.generation_text == "hiddenanswer"
        assert result.total_tokens == 2
        assert result.reasoning_tokens == 0
        assert result.error is None
        _, payload = server.requests[0]
        assert payload["max_tokens"] == 1024
        assert "reasoning_effort" not in payload

    def test_run_benchmark_uses_preset(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            "profiler.benchmark.collect_hardware_info",
            lambda: BenchmarkHardwareSnapshot(),
        )
        monkeypatch.setattr("profiler.benchmark.get_gpu_info", lambda: ("N/A", 0, 0))
        chunks = [
            _chunk({"reasoning_content": "thinking"}),
            _chunk({"content": "4"}),
            _chunk({}, "stop"),
        ]
        with _FakeServer(chunks) as server:
            run = run_benchmark(
                server.base_url,
                ["short"],
                str(tmp_path),
                preset=MODEL_PRESETS["muse-glimmer"],
            )

        assert run.model_info.model_id == "muse-glimmer"
        _, payload = server.requests[0]
        assert payload["model"] == "muse-glimmer"
        assert payload["max_tokens"] == 4096
        assert payload["reasoning_effort"] == "low"
        assert run.prompt_results[0].generation_text == "4"
        assert run.prompt_results[0].reasoning_tokens == 1
        json_files = list(tmp_path.glob("*.json"))
        assert len(json_files) == 1
        saved = json.loads(json_files[0].read_text())
        assert saved["prompt_results"][0]["reasoning_tokens"] == 1
        log_text = next(tmp_path.glob("*.log")).read_text()
        assert "Reasoning tokens: 1" in log_text


class TestBenchmarkCli:
    """CLI resolves the preset without making it the default."""

    def _capture(self, monkeypatch, argv, tmp_path):
        captured = {}

        def fake_run_benchmark(base_url, prompt_names, output_dir, **kwargs):
            captured.update(
                base_url=base_url,
                prompt_names=prompt_names,
                output_dir=output_dir,
                **kwargs,
            )

        monkeypatch.setattr("profiler.benchmark.run_benchmark", fake_run_benchmark)
        monkeypatch.setattr(
            sys,
            "argv",
            ["profiler.benchmark", "--prompts", "short", "--output-dir", str(tmp_path), *argv],
        )
        main()
        return captured

    def test_without_preset_defaults_unchanged(self, monkeypatch, tmp_path):
        captured = self._capture(monkeypatch, [], tmp_path)
        assert captured["base_url"] == "http://localhost:8080"
        assert captured["preset"] is None
        assert captured["max_tokens"] is None

    def test_preset_selects_its_server(self, monkeypatch, tmp_path):
        captured = self._capture(monkeypatch, ["--preset", "muse-glimmer"], tmp_path)
        assert captured["base_url"] == "http://127.0.0.1:8020"
        assert captured["preset"] is MODEL_PRESETS["muse-glimmer"]

    def test_base_url_overrides_preset_and_accepts_v1(self, monkeypatch, tmp_path):
        captured = self._capture(
            monkeypatch,
            ["--preset", "muse-glimmer", "--base-url", "http://127.0.0.1:9999/v1"],
            tmp_path,
        )
        assert captured["base_url"] == "http://127.0.0.1:9999"

    def test_port_and_max_tokens_overrides(self, monkeypatch, tmp_path):
        captured = self._capture(
            monkeypatch,
            ["--preset", "muse-glimmer", "--port", "9000", "--max-tokens", "64"],
            tmp_path,
        )
        assert captured["base_url"] == "http://localhost:9000"
        assert captured["max_tokens"] == 64
