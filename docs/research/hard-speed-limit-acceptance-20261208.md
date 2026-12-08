# Hard dubbing speed limit

The configured `max_speed`, defaulting to 1.40, now limits measured effective shortening across native-rate synthesis and residual atempo. The reference is the initial trimmed audio at the selected voice and base synthesis rate. An explicit different `max_speed` remains configurable and is enforced by the same checks.

## Behavior

- Reject an overfast native replacement and retain the original audio and WordBoundary coordinates. This adds no further synthesis or translation request.
- Measure each fitted audio file before accepting it. Use exact rational arithmetic to compute the minimum allowed integer duration, then make bounded residual-tempo corrections for ffmpeg frame rounding.
- Reserve the minimum durations and inter-group gaps of later groups before borrowing time. Continuous dense speech therefore cannot consume all of the final group's feasible budget.
- Keep speech intact and non-overlapping. If a final group cannot fit within both the speed limit and final timeline, fail explicitly before assembling the finished output. There is no emergency 2.0x override.
- The CLI `strict` timing choice now respects the configured limit instead of implicitly increasing it to at least 2.0x. `natural` retains its tighter 1.25x default.

## Regression evidence

The three focused regressions were run against `d04247a` before production changes:

```text
test_final_group_cannot_bypass_hard_speed_limit
  Failed: DID NOT RAISE ValueError
test_measured_atempo_rounding_respects_speed_and_tail_limits
  AssertionError: (1400 / 992) <= 1.4
test_overfast_native_audio_falls_back_without_another_synthesis
  AssertionError: accepted native replacements 1 == 0
3 failed
```

They pass after the fix. The complete targeted offline acceptance suite passes **296 tests**, with one dependency deprecation warning. Ruff passes across `videocaptioner/` and the changed tests. Pyright reports **0 errors, 0 warnings** across translation, speech, dubbing, and CLI.

Tests run through `.audit/run_offline.py` with isolated HOME, USERPROFILE and application caches, blocked network connections, and Python `-B -X utf8`. The source-echo P0 contract tests are unchanged by this fix.

The former emergency-tail test now expects explicit failure. WordBoundary fixtures use native durations and final windows feasible under the hard cap; the overfast-native regression independently proves that the former excessive shortening is rejected. Dense native groups also assert the exact measured speed limit for every group.

## Frozen real-audio verification

`work-dir/e2e-F3lL98Pj90o-hardcap-final-20261208` replays all 197 groups of the accepted same-video sample through the new scheduling, fitting, subtitle alignment, audio assembly, and video mux code. It uses the frozen translated JSON and retained original/native TTS audio from `e2e-F3lL98Pj90o-v132-fix-20261207`. Network connects are blocked. There are **0 LLM calls and 0 TTS requests**; this verifies real audio fitting rather than a fresh provider response or a fresh translation.

| Check | Result |
| --- | ---: |
| Measured effective maximum, before report rounding | 1.3994097393015248x |
| Groups above 1.40x | 0 |
| Audio / subtitle overlaps | 0 / 0 |
| Tail overflow | 0ms |
| Maximum late onset | 660ms |
| WAV / full MP4 `ffmpeg -xerror` exits | 0 / 0 |
| Retained input files with unchanged SHA-256, size, and modification time | 643 |
| Compressed source video hash preserved | Yes |

The existing G158 nominal-window warning remains: 482ms overflow relative to its source slot. It does not exceed the speed cap, overlap the next group, or cross the final timeline. No overfast-native response occurred in the retained audio; that fallback path is covered by the focused regression.

The local `report.json`, `source-manifest.json`, `.dubbing.json`, full decoder logs, replay runner, synced SRT, WAV, and preview MP4 retain the evidence. The tested `pipeline.py` SHA-256 is `4c5b3fb7e7348a633c7a965ebf615c65e258f6c6ebfb9ef460e30914754519ef`.

`uv build` also passes for both the source distribution and wheel. The initial offline build lacked cached hatchling/hatch-vcs dependencies; the normal build obtained those build dependencies and completed. Runtime tests remain offline.
