# V1.3.2 pacing and native-rate acceptance

The three specified layers are implemented and verified on the same video. All offline gates pass. Both controlled production runs completed with zero audio overlap, zero subtitle overlap, zero tail overflow, and unchanged AV1 video packets. The overall 1.40x effective-speed goal remains unmet. Test B also has one additional split request and one short display cue.

## Revision and implementation

The starting revision was `63347d075dc3fe35a890eb3a5deed51c5393c029` on `feat/local-same-video-validation`. The historical listening baseline is `c0f5b07a411592d2d21bbc2cf1ebb3e58d4a44e6` in `work-dir/e2e-F3lL98Pj90o-natural-final-20261207`.

The ordered implementation commits are:

1. `af23567bc0008f89e8b9ada18c064fb1f96cc777`: read-only translation slot durations, default-off library keywords, default-on CLI pacing, hidden opt-out switches, and regressions.
2. `64b5f84df774c874319b45bd001b3accf94eef9b`: 1.40x default comfort ceiling, bounded early/lookahead borrowing, concurrent native-rate resynthesis, refreshed word coordinates, residual fitting, and transparent telemetry.
3. This acceptance document follows both implementation commits. No push, merge, release, or publication occurred.

The authoritative specification was `C:/Users/33308/.gemini/antigravity-cli/brain/e51740e8-7a44-4465-b316-58d7f2b23b5d/v1_3_2_dubbing_pacing_and_native_rate_spec.md`.

Library callers retain `include_slot_durations=False`. The CLI enables the read-only duration block by default. User translation JSON remains a dictionary of original strings. The prompts preserve full meaning and have no domain rules or character-count limits. The legacy standard prompt's technical-topic wording was removed.

One immutable `_GroupPlan` owns both native dry-run planning and final fitting. Native jobs return replacement groups; the scheduling thread adopts only valid audio that is more than 3% shorter. Equal native cache keys share a lock. Each candidate gets at most one resynthesis request. Disabled native rate, unsupported providers, low speeds, and `fit_mode="none"` make no additional synthesis calls.

`_raw_ms_to_final` divides refreshed word coordinates by `atempo_factor`. It never uses `effective_speed_factor`. Group `speed_factor` remains the residual atempo alias. Segment `speed_factor` reports the measured effective ratio. Both report rows also expose explicitly named native, atempo, effective, and method fields.

## Offline evidence

Layer 1 passed **128 tests** before its commit. The complete Section 6.2 suite passed **285 tests**, with one dependency deprecation warning. Ruff passed across all specified source and test directories. Pyright returned **0 errors, 0 warnings, 0 informations** across translation, speech, dubbing, and CLI modules.

The suite ran through a retained Python wrapper with isolated HOME, USERPROFILE, AppData, and socket blocking. Windows asyncio's own standard-library socketpair is permitted solely for its internal wakeup connection. Ordinary network connects remain blocked. The wrapper closes diskcache and logging handles before removing its temporary directory. Python invocations use `-B -X utf8`.

The source checks were:

```powershell
.\.venv\Scripts\ruff.exe check videocaptioner/core/translate videocaptioner/core/speech videocaptioner/core/dubbing videocaptioner/cli tests/test_translate tests/test_dubbing tests/test_cli
.\.venv\Scripts\pyright.exe videocaptioner/core/translate videocaptioner/core/speech videocaptioner/core/dubbing videocaptioner/cli
$env:PYTHONPATH=$PWD.Path
.\.venv\Scripts\python.exe -B -X utf8 .audit/run_offline.py -q tests/test_translate/test_p0_contracts.py tests/test_translate/test_echo_and_repair.py tests/test_translate/test_glossary_and_chapters.py tests/test_translate/test_cache_validation.py tests/test_dubbing tests/test_cli tests/test_split/test_sentence_grouper.py tests/test_split/test_natural_boundaries.py
git diff 63347d0 -- tests/test_translate/test_p0_contracts.py
```

The final command produces no diff. `test_p0_contracts.py` is untouched.

Regression coverage includes exact read-only slot rounding, invalid timestamps, default-off library behavior, pure user JSON, echo acceptance, cache separation, CLI forwarding, hidden switches, 450ms early borrowing, slack-aware push, dense back-to-back scheduling, final-group guards, provider speed overrides, the 1.15x candidate boundary, concurrent single-pass resynthesis, native cache reuse, failed/ineffective resynthesis fallback, the residual deadzone, both native word-coordinate modes, and honest report fields.

Two small baseline test adjustments were required. Ruff found unused imports and import ordering in `tests/test_cli/test_synthesize.py`; those imports were cleaned. The existing cache test used a 480ms final slot whose audio cannot fit at 2.0x. Its fixture now uses a feasible 680ms slot, while a separate regression proves that an impossible final slot fails without truncating audio. Final audio rounding can override the deadzone when otherwise it would cross the tail guard. Inputs that cannot fit even at the emergency speed ceiling fail explicitly.

The retained logs and wrapper are in `work-dir/e2e-F3lL98Pj90o-v132-full-20261207/offline/`.

## Controlled runs and timing

Test A froze the historical `subtitles_wayfinder.json` byte for byte. It made **0 LLM calls**. Test B started with a new empty `isolated_appdata`, copied the same `wayfinder_words.srt` and `source.info.json`, and ran the normal split/context/optimize/translate pipeline without a manual prompt.

Both runs used the existing lossless AV1 video stream from `e2e-F3lL98Pj90o-v13-20261207/dubbed_wayfinder_rawmux.mp4`, discarded its old Chinese audio, used audio replace, Yunxi, six TTS workers, and the new balanced 1.40x default. Test B used `anycodex/gpt-6.1-sol` at `http://127.0.0.1:3425/v1`. Source duration is 908.614s. Neither run repeats ASR.

| Timed operation | Historical baseline | Test A, frozen L2+L3 | Test B, full V1.3.2 |
| --- | ---: | ---: | ---: |
| Subtitle pipeline | 203.590s | 0s | 192.119s |
| TTS, fit, assembly, first mux | 120.437s | 130.580s | 142.405s |
| Native phase, included above | absent | 27.2103s | 20.1829s |
| Soft subtitle mux | 0.513s | 0.519s | 0.508s |
| Production stage sum | 324.540s | 131.099s | 335.032s |
| WAV decode | 0.149s | 0.172s | 0.162s |
| Full MP4 decode | 61.966s | 70.999s | 67.346s |

Test B took **414.026s** through historical hashes, preflight, production, decoding, metrics, and primary report creation. Its production and decode sum is 402.540s. Comparison-page creation is excluded.

Test A's production and decode sum is **202.270s**. Its first analysis helper failed because numpy was absent. Production and both decodes had already succeeded. The error is retained in `failure.json`; a standard-library finalization pass produced the report with **no additional production or synthesis calls**. Its stage timings are recovered from the original runner's printed measurements to millisecond precision. The original full wall clock is unavailable and is explicitly null in `clock.json`.

These are one A and one B observation, compared with one retained historical baseline. There is no repeated or interleaved benchmark and no statistical speedup claim. This machine has 12 logical processors; a during-A load sample was 67.6% and the before-B sample was 21.1%. Request counters and retained outputs prove that work occurred. The measurements do not isolate service latency or CPU contention. Historical timing is read from the existing reports, not rerun.

## LLM attempts and tokens

| Metric | Historical baseline | Test A | Test B |
| --- | ---: | ---: | ---: |
| HTTP attempts | 44 | 0 | 45 |
| HTTP 200 | 44 | 0 | 45 |
| HTTP errors | 0 | 0 | 0 |
| Prompt tokens | 59,386 | 0 | 65,778 |
| Completion tokens | 27,481 | 0 | 28,674 |
| Total tokens | 86,867 | 0 | 94,452 |
| Summed request wall time | 547.808s | 0s | 507.781s |

Test B's 45 attempts comprise seven split requests, two context scans, one glossary reduction, 17 optimizations, and 18 translations. One split response exceeded the existing 20-word budget by one word and triggered a feedback retry. There were zero exhausted split fallbacks and zero duration-driven translation rewrite requests. All 18 translations contain the read-only pacing block. The translation request count matches the historical baseline.

Total token use increased by **8.73%**. Prompt tokens increased by **10.76%**. Different split output, the retry, context/optimization output, and duration hints all contribute; this run does not isolate their shares. The subtitle wall time is lower in this observation, but the strict zero-extra-request target is not met.

## Dubbing and media evidence

| Metric | Historical baseline | Test A | Test B |
| --- | ---: | ---: | ---: |
| Logical speech groups | 197 | 197 | 197 |
| Source subtitle segments | 333 | 333 | 331 |
| Display cues | 363 | 363 | 361 |
| Native candidates / accepted | absent | 67 / 67 | 49 / 49 |
| Native fallback | absent | 0 | 0 |
| Native fresh synthesis requests | absent | 67 | 49 |
| Native raw cache hits | absent | 0 | 0 |
| Dry-run arithmetic | absent | 2.300ms | 2.147ms |
| Residual atempo P50 / P90 / P95 | 1.0355 / 1.3497 / 1.4841 | 1.0000 / 1.1041 / 1.1900 | 1.0000 / 1.1239 / 1.1587 |
| Residual atempo maximum | 2.0000 | 1.2200 | 1.2200 |
| Effective P50 / P90 / P95 | 1.0355 / 1.3497 / 1.4841 | 1.0219 / 1.4119 / 1.5143 | 1.0000 / 1.2885 / 1.4057 |
| Effective maximum | 2.0000 | 1.6678 | 1.6659 |
| Effective groups above 1.40x | 18, historical reported factor | 21 | 11 |
| Effective groups at least 1.50x | 8 | 12 | 5 |
| Groups reaching 2.0x, either reported factor | 2 | 0 | 0 |
| Maximum early / push borrowing | 180ms prior early limit | 450 / 284ms | 450 / 205ms |
| Group onset drift range | -180 to +376ms | -450 to +284ms | -450 to +205ms |
| Audio-file overlaps, all pairs | 0 | 0 | 0 |
| Subtitle overlaps | 0 | 0 | 0 |
| Display cues below 450ms | 0 | 0 | 1 |
| Audio timeline duration | 908614ms | 908614ms | 908614ms |
| Last threshold-detected active sample | historical detector differs | 907312ms | 907538ms |
| Tail overflow | 0ms | 0ms | 0ms |
| AAC bitrate | about 163.4kbps | 163.278kbps | 162.550kbps |
| WAV / full MP4 `ffmpeg -xerror` exit | 0 / 0 | 0 / 0 | 0 / 0 |

The last-active detector checks 16-bit PCM amplitude above 130 and is not a speech recognizer. It is separate from the exact placed-file and timeline tail checks. The AAC encoder target remains 192k; measured bitrate is within the requested approximate range.

Both generated videos preserve the compressed AV1 SHA-256 `28d129a042f888d3d1376fa531978c267f8da874122b36dca2fb894f9dcc83d8`. A second ffprobe comparison confirms identical video packet PTS, DTS, duration, and size sequences. Every synthesized segment text equals its input translation, and concatenated TTS lexical content matches the complete ordered segment text. This proves text binding, not pronunciation or independent speech recognition.

Test A checked **3,956** historical files. Test B checked **4,856**, including the completed Test A directory. File hashes, sizes, and modification times matched before and after each run. The original experimental directories were never written. Diagnostic and comparison additions after Test B are confined to its new output directory.

## Five baseline listening anchors

Groups are matched by the historical source start time. Test B's phrase near 7:16 is group 96; treating its unrelated group 97 as the same phrase would misreport the comparison. Factor order below is **native / atempo / effective**.

| Baseline anchor | Baseline atempo | Test A factors | Test A early / push | Test B matching group and factors | Test B early / push |
| --- | ---: | --- | ---: | --- | ---: |
| G20, 99.200s | 1.514x | 1.4000 / 1.0761 / 1.4947 | 450 / 7ms | G20: 1.0000 / 1.0000 / 1.0000 | 396 / 65ms |
| G28, 129.160s | 2.000x | 1.4000 / 1.2200 / 1.6542 | 0 / 284ms | G28: 1.2200 / 1.0000 / 1.1981 | 0 / 0ms |
| G97, 436.680s | 1.597x | 1.2200 / 1.2200 / 1.4548 | 450 / 18ms | G96: 1.1544 / 1.1791 / 1.2857 | 68 / 15ms |
| G194, 900.160s | 1.816x | 1.4000 / 1.2200 / 1.6501 | 0 / 105ms | G194: 1.2768 / 1.2200 / 1.5168 | 0 / 205ms |
| G196, 905.960s | 2.000x | 1.4000 / 1.1656 / 1.5785 | 450 / 10ms | G196: 1.2200 / 1.1163 / 1.3340 | 282 / 9ms |

Test A preserves both short-slot translations exactly:

- At 2:09, `How do you best use it?` remains `怎么用才能发挥它的最大作用？`. Test B produces `怎么用它最有效？`.
- At 15:06, `So, cheers, pals.` remains `那就谢谢大家啦，朋友们。`. Test B produces `谢啦，朋友们。`.

The inspected long examples retain their factual relations. The 8:25 sentence about prototypes preventing waterfall and large amounts of low-fidelity upfront planning becomes `而原型正是为了避免它变成瀑布式开发，也就是在前期做大量低保真的规划。` The 10:31 comparison of where two tools fit in the usual workflow becomes `换句话说，在我平时的流程里，Wayfinder 和 Grill with Docs 所处的环节完全一样。` These examples are fluent sentences and preserve the compared facts. They are samples, not an exhaustive bilingual quality certification.

## Open caveats

The specified final planner applies its ceiling to **residual atempo**, after native resynthesis. Its `max(comfort_cap, req_push)` rule can retain a 1.22x residual even when native speed was already near 1.40x. Honest effective telemetry exposes the resulting total speed. All five frozen Test A anchors exceed 1.40x effective. Test B improves four of those anchors below 1.40x, but G194 remains 1.5168x. The worst full-run group is G158 at 736.920s, with native 1.4000, atempo 1.2065, and effective 1.6659. Eliminating 2.0x atempo does not establish an overall 1.40x comfort ceiling.

Test B contains one **378ms** display cue, `在这儿`, at 436612-436990ms. It has no overlap. The sub-millisecond dry-run target is also unmet in these measurements, although the planner performs no audio or network work. No subjective listening, mixed-language pronunciation review, or independent recognition of TTS was performed. The worker was explicitly instructed to work alone, so no independent review verdict is claimed.

## Local artifacts and browser verification

The output directories are:

- Test A: `work-dir/e2e-F3lL98Pj90o-v132-l23-ablation-20261207/`
- Test B: `work-dir/e2e-F3lL98Pj90o-v132-full-20261207/`

Each contains `dubbed_wayfinder_preview.mp4`, `dubbed_wayfinder.wav`, `dubbed_wayfinder.srt`, `dubbed_wayfinder.dubbing.json`, `report.json`, `clock.json`, immutable production logs, configuration, and historical manifests. Test A additionally retains its first metric error and the standard-library recovery script. Test B contains the offline checks, both delivery audits, and comparison data.

Open `work-dir/e2e-F3lL98Pj90o-v132-full-20261207/compare.html` directly. Its three-version player preserves progress and has buttons for 0:00, 1:39, 2:09, 6:20, 7:16, and 15:00. Captions are embedded in the page and loaded through Blob URLs, so local-file origins do not prevent subtitles from appearing.

Chrome loaded all three 908.614s videos with no decoder error. It preserved 129.5s through all three switches and reached all six requested jump times. The full-run caption track contains 361 loaded cues. The final browser console was empty, and the screenshot was visually inspected. An earlier HTTP-only test used a server without byte ranges, which made seeking fail; that failed observation is retained. Direct local-file playback and the final caption implementation passed. This browser verification establishes playback and controls, not listening quality.

The retained live script pins the runtime commit and refuses existing output directories. Reproduction requires a new named output directory and the pinned runtime, without deleting or reusing a historical run. The comparison generator and audit scripts are retained with Test B.

## P1 and P2 fix addendum, 2026-12-07

Commit `563e2ba1065ce1886a529cba83fc9641ef7ab19f` fixes total-speed stacking and the nominal-overflow warning threshold. Phase C now deducts the native shortening already achieved, measured as initial trimmed duration / refreshed trimmed duration, from both its maximum and comfort budgets. The configured native rate is the fallback when duration evidence is unavailable. Phase B's 197 raw-audio dry-run plans are unchanged. `_GroupPlan.effective_push_ms` now supplies the warning threshold. The final-group emergency tail guard and WordBoundary coordinate mapping remain intact.

Failing-before regressions reproduced `1.2065 <= 1.02` failing, effective speed `1.675x`, and a false warning for a legitimate 585ms push. Four cases failed and two passed before the fix. All **40 pipeline tests** and the complete **291-test offline suite** pass afterward. Ruff passes over the Section 6.2 paths; Pyright reports **0 errors, 0 warnings**. `tests/test_translate/test_p0_contracts.py` still has zero diff. The six new cases cover measured native speed, fallback rate, dense native groups, and legitimate versus excessive push warnings. Logs are retained under the new run's `offline/` directory.

One fresh cold-cache dubbing run uses Test B's exact frozen JSON, with SHA-256 `8854ccbe3f31925718977368e52ec03cb751c4cedee92d867863c471fac3151e`, Yunxi, six workers, audio replace, native rate enabled, and `max_speed=1.40`. It makes **0 LLM calls and consumes 0 LLM tokens**. Its directory is `work-dir/e2e-F3lL98Pj90o-v132-fix-20261207`. There are 197 groups, and all 49 native candidates are accepted with zero fallbacks and zero native cache hits. The native phase takes 16.8361s, included in 138.261s dubbing. Soft mux takes 0.606s; production totals 138.866s. WAV and full-MP4 decode take 0.174s and 95.006s. Wall time through hashes, production, decoding, and report is 244.705s. This is one observation, with 12 logical processors and a 24.6% pre-run CPU sample, without a statistical timing claim.

| Metric | Frozen Test B before | Test B-fix |
| --- | ---: | ---: |
| atempo P50 / P90 / P95 / max | 1.0000 / 1.12392 / 1.15868 / 1.2200 | 1.0000 / 1.04924 / 1.11384 / 1.1611 |
| Effective P50 / P90 / P95 / max | 1.0000 / 1.28854 / 1.40568 / 1.6659 | 1.0000 / 1.21700 / 1.26712 / 1.3994 |
| atempo counts >1.40 / >1.45 / >=1.50 / ==2.00 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Effective counts >1.40 / >1.45 / >=1.50 / ==2.00 | 11 / 6 / 5 / 0 | 0 / 0 / 0 / 0 |
| Signed onset drift min / median / P90 / max | -450 / 0 / 54.4 / 205ms | -450 / 0 / 229.4 / 660ms |
| Absolute onset drift P90 | 343ms | 450ms |
| Onsets more than 1 second late | 0 | 0 |
| Audio overlaps / subtitle overlaps / tail overflow | 0 / 0 / 0ms | 0 / 0 / 0ms |
| WAV / full MP4 `ffmpeg -xerror` exit | 0 / 0 | 0 / 0 |
| AAC bitrate | 162.550kbps | 163.417kbps |
| Nominal-window warnings | 0 | 1 legitimate warning |

The eight exact comparisons below use unchanged group text and source starts. Factor order is **native / atempo / effective**. Drift is actual group start minus source group start.

| Group and source start | Test B factors | Test B-fix factors | Onset drift before / after |
| --- | --- | --- | ---: |
| G158, 736.920s | 1.4000 / 1.2065 / 1.6659 | 1.4000 / 1.0084 / 1.3992 | 0 / 0ms |
| G33, 150.000s | 1.4000 / 1.1965 / 1.6313 | 1.4000 / 1.0000 / 1.3775 | -309 / -309ms |
| G162, 753.120s | 1.3485 / 1.1924 / 1.5960 | 1.3485 / 1.0211 / 1.3659 | 16 / 210ms |
| G194, 900.160s | 1.2768 / 1.2200 / 1.5168 | 1.2768 / 1.0721 / 1.3437 | 10 / 304ms |
| G196, 905.960s | 1.2200 / 1.1163 / 1.3340 | 1.2200 / 1.0000 / 1.2065 | -282 / 173ms |
| G28, 129.160s | 1.2200 / 1.0000 / 1.1981 | 1.2200 / 1.0183 / 1.2050 | 3 / 236ms |
| G96, 436.680s | 1.1544 / 1.1791 / 1.2857 | 1.1544 / 1.0744 / 1.2000 | -68 / -68ms |
| G20, 99.200s | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | -396 / -396ms |

All groups are below 1.40x effective in this observation. Capping the residual budget trades some alignment for comfort; maximum late onset increases to **660ms**, with no multi-second drift. The one retained warning is G158, whose nominal overflow is **482ms** against an effective push budget of **406ms**. Its audio end crosses the computed hard end by 141ms, and the next group starts 547ms late. The planner preserves the speed ceiling and emits the warning rather than hiding that local budget overrun. `borrowed_push_ms`, measured relative to the natural end, peaks at 660ms; it is distinct from overflow relative to the group's nominal end.

The existing short cue `在这儿` changes from 378ms to **405ms**, still below 450ms. Subjective listening and mixed-language pronunciation remain unverified. Different cold TTS calls can vary slightly, and a requested native rate can overshoot its measured shortening target; no such effective-cap overshoot occurred here. An emergency final-group fit can still exceed the comfort ceiling when required to preserve zero truncation and zero tail overflow.

Both the compressed AV1 bytes and video packet PTS/DTS/duration/size sequence match the input. Segment text remains identical to the frozen translation. All **5,722 historical files**, including Test A and Test B, retain their hashes, sizes, modification times, and file set. The final WAV duration is 908614ms; the last sample above the documented amplitude threshold is at 908093ms. The checked audio ends before the source tail.

The new `report.json` includes complete before/after distributions and all eight group records. `plan-audit.json` reconstructs every final plan from retained durations and proves the warning uses its effective push threshold. The runner, comparison generator, browser probe, manifests, production logs, and offline checks are retained in the new directory.

Open `work-dir/e2e-F3lL98Pj90o-v132-fix-20261207/compare.html` to compare `c0f5b07`, Test B at `64b5f84`, and Test B-fix at `563e2ba`. Chrome preserved 129.5s across all three switches, reached the seven requested jumps at 0:00, 2:09, 2:30, 6:20, 12:16, 12:33, and 15:00, loaded 361 caption cues, and reported no decoder or console errors. The screenshot was visually inspected. No prior experiment directory was modified, and no push, merge, or publication occurred.
