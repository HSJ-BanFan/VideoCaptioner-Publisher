# Offline test gate

Run from the repository root:

~~~sh
uv sync --frozen --python 3.12
uv run python scripts/test_offline.py
~~~

Both CI and the pre-publication quality job use this entry. It discovers all tests under tests/, so a new offline directory needs no workflow edit. It selects tests without integration or slow markers. A directory named test_integration is included; directory names do not determine service access.

The entry blocks Python socket connections, connection attempts, DNS lookup and UDP sends before collection. It removes inherited OPENAI_, WHISPER_, DEEPLX_, VIDEOCAPTIONER_ and ORCA_ environment settings. Existing fixtures provide deterministic LLM/TTS responses and isolate CLI configuration. Qt runs offscreen. On Windows, only the internal connection made by socketpair in the same thread is permitted for asyncio's wakeup pipe. General loopback service connections remain blocked. This Python guard does not sandbox subprocess executables; offline media tests use local FFmpeg, and CLI process tests use their existing offline fixtures.

## Classification

The Python 3.12 Windows run collected 1471 cases, ran 1440 and deselected 31. Every selected case passed. Counts below come from the executed suite and the separate collection of marked cases. Ubuntu also skips the existing Windows system-font contract. No service account, remote LLM, model download or external media service is needed for this gate.

| Directory | Offline cases | Excluded cases | Dependencies and exclusion reason |
| --- | ---: | ---: | --- |
| test_asr | 112 | 13 | Local data, chunking and mocked Parakeet boundaries; Bcut, Jianying and Whisper API transcription require remote services |
| test_cli | 524 | 0 | CLI fixtures and local FFmpeg, including the subprocess GUI-import isolation contract |
| test_core | 128 | 0 | Local URL and sidecar contracts |
| test_dubbing | 208 | 0 | NumPy, local FFmpeg and deterministic speech providers |
| test_integration | 4 | 0 | Real L1–L4 handoff, local FFmpeg and NumPy; LLM and speech boundaries replaced by in-process fakes |
| test_optimize | 3 | 0 | Existing mock_llm_client fixture; previously over-broad integration marker removed |
| test_publish | 50 | 0 | Local plans, dry runs, receipts, locking and offline process fixtures |
| test_skills | 30 | 0 | Local helper scripts and fixtures |
| test_split | 245 | 0 | Local split contracts and nine word-count/mock-LLM cases previously excluded |
| test_subtitle | 32 | 2 | Offscreen PyQt5/QFluentWidgets, local FFmpeg/fonts; real Google/Bing translation excluded |
| test_thread | 14 | 2 | Offscreen Qt and local media/error paths; two Faster Whisper cases require an optional executable and model |
| test_translate | 64 | 10 | Existing LLM mocks and local contracts; Google/Bing/DeepLX services plus the real LLM reflect case excluded |
| test_tts | 26 | 4 | Mocked provider contracts; real OpenAI/SiliconFlow cases explicitly marked integration |

The 31 excluded cases comprise 13 ASR service cases, nine Google/Bing/DeepLX translator cases, one real LLM reflect case, two subtitle translator cases, two local-model cases and four TTS service cases. Eight ASR service cases also carry slow; there are no additional slow-only exclusions. TTS credential skip conditions remain available for explicitly requested service runs.

Twenty-four cases formerly excluded by class-level integration markers were run with sockets blocked before reclassification: nine split cases, three optimize cases, eight local thread cases and four mocked LLM translation cases. Only the two actual local-model methods and the actual LLM reflect method retain integration within those mixed classes. The thread placeholder still only asserts its existing basic contract; the four joint tests provide the substantive L1–L4 coverage.

CI retains Ubuntu/Python 3.12, frozen uv installation, lint, types and build. FFmpeg is required for the media checks. libegl1 and libopengl0 provide the Qt rendering libraries when collecting and running the newly covered GUI tests. Python dependencies remain in the existing frozen project environment; optional Parakeet and Faster Whisper runtimes are not installed.

## Gate evidence

The original CI command, uv run pytest tests/test_cli tests/test_dubbing tests/test_publish -q, ran 782 cases and returned 0 even with a temporary failing test in tests/test_integration. The shared entry ran that same temporary test, checked that network connect/connect_ex, DNS and UDP were blocked and that inherited service credentials were cleared, then failed at the deliberate CI_GATE_PROBE assertion. Its complete run returned 1 with 1440 passed and one deliberate failure. The temporary file was deleted; the restored complete suite returned 0 with 1440 passed and 31 deselected. No probe or intentional failure is committed.

The existing marker-filtered baseline ran 1416, skipped four unconfigured real TTS cases and deselected 51. The new classification adds 24 proven offline cases and explicitly excludes the four real TTS cases, independently of credential availability. The selected test assertions were not relaxed.

The first Linux CI run exposed two host assumptions in existing tests: a Windows CRLF JSON checksum and a passthrough-policy fixture that required Windows font metrics. The checksum now uses decoded text with universal newline handling; its LF hash exactly matches the first Linux output. The policy test supplies the existing line_counter parameter with a fixed 1Z+2E measurement, while exercising real trigger and projection behavior. JSON content, projected timing, source-clock metadata, cue count and no-projector assertions remain enforced. Business code is unchanged. Linux also skips the existing optional frozen-artifact test when its local artifacts are absent.
