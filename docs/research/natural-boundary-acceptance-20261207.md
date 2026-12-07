# Natural split and continuing-phrase repair observation

The goal is to repair generic source-conservation failures, mechanical fallback phrasing and pauses between continuing clauses, then verify the actual same-video pipeline. The fixes and one complete live run are delivered. The original all-groups 1.25× target and subjective naturalness are not accepted.

Runtime revision: `c0f5b07a411592d2d21bbc2cf1ebb3e58d4a44e6`, branch `feat/local-same-video-validation`. The original coordinator and its writers remained frozen. No push, merge or publication occurred.

## Code and regression evidence

Local commits in this round:

- `597de09`: failing source-conservation, fallback and utterance-boundary regressions.
- `cbaec6c`: exact permitted-whitespace validation, complete source-word reanchoring, existing sentence/clause rule fallback, bounded continuing-clause synthesis and source-owned final punctuation.
- `cdc3d34`: six failing closing-quote/bracket whitespace regressions found during actual testing.
- `c0f5b07`: permit whitespace at quoted/bracketed punctuation boundaries without permitting lexical or punctuation changes.

The source-word reanchoring path replaces approximate matching that could skip source words. Failed model responses retain the original source and use the existing sentence/clause grouper. Failed parallel chunks raise instead of yielding partial success. No domain-specific prompt rule, additional lexical list, duration-driven rewrite or valid same-text duration retry was introduced.

Continuing same-voice clauses can share a bounded 12-second/70-unit synthesis group. Complete source sentences, explicit questions/exclamations, speaker changes and source gaps of at least 350ms retain boundaries. Supplied ASCII abbreviation periods are preserved. Unfinished known source fragments do not receive a synthetic Chinese full stop. Provided closing quotation/question punctuation is retained; missing source quotation scope is not invented.

Verification:

- New initial cases: 13 failed and 4 passed before the implementation. Initial implementation: 165 passed. Final focused suite: **173 passed**.
- Closing punctuation cases: **6 failed before, 6 passed after**. Replaying six retained first split responses offline produced five valid responses and one genuine 21-word length violation, with zero new requests.
- Exact committed snapshot: **53 independent contracts passed**, plus three process-level CLI checks. All 366 source files matched their captured hashes before and after.
- Earlier quality suite: **19 passed, one obsolete exact-group assertion failed**. It expected cue 4 to be alone. Source cue 3 ends `and because of that,`; cue 4 completes that sentence; cue 5 starts a new complete sentence. Current `[3,4]` grouping preserves the required boundary before 5 and all three archived bad-seam checks. A separate source-boundary test passes. The original red result remains preserved.
- Ruff passed. Pyright on changed files returned zero errors/warnings. Full-repository Pyright retains one baseline error in `core/tts/siliconflow.py:60` and 11 warnings; this was not relabelled as a clean whole-repository result.
- One independent read-only reviewer approved source coverage, punctuation and boundary safety after reproducing and rejecting the intermediate `Dr.` regression. The same reviewer counts once. Real speech and decoded tempo were outside that review.

Test evidence is in `D:/99_Temp/vc-natural-boundaries-20261207/` and the committed snapshot at `D:/99_Temp/vc-v13-coordination-20261207/committed-natural-final/`.

## Actual run and measurement scope

New output directory: `work-dir/e2e-F3lL98Pj90o-natural-final-20261207/`.

The input is the same existing word ASR SRT and a bit-identical AV1 video stream from the archived V1.3 rawmux. Its existing Chinese audio is discarded. The original shared English source MP4 was previously removed. **This run does not execute fresh ASR and does not measure the ASR-included 18-minute SLA.**

Settings match the archived V1.3.1 configuration: Yunxi native `+0%`, subtitle threads 3, batch size 20, TTS workers 6, optimize enabled, natural split 26 CJK/20 English, sentence-first disabled, tempo fit, padding 80ms, `max_speed=2.0`, text rewrite disabled and audio replace. Configuration and inputs are hashed. No dependency or environment installation occurred.

There were two task attempts, both retained:

1. The first attempt at `cbaec6c` started 17:19:38 and was stopped at 17:23:28 when quote-adjacent whitespace false rejection was observed. It retained 42 completed HTTP records, eight split validation failures and four exhausted split groups. No dubbing WAV or TTS stage was produced. Its directory is `work-dir/e2e-F3lL98Pj90o-natural-20261207/`.
2. One fresh empty-cache complete attempt at `c0f5b07` started 17:35:31 and finished approximately 17:42:02. No source edits occurred during execution. It used **44 HTTP requests, all 200**, comprising six splits, two context scans, one glossary reduce, 17 optimizations and 18 translations. The imported old report helper classifies the two new context-scan prompts as `other`; the retained system prompts establish their actual phase.

| Timed work | Seconds |
|---|---:|
| Subtitle split/context/optimize/translate | 203.590 |
| TTS, fit, assembly and first mux | 120.437 |
| Soft subtitle mux | 0.513 |
| Production stage sum | 324.540 |
| WAV decode | 0.149 |
| Full MP4 decode | 61.966 |
| Input preflight/hashes through validation, output hashes and primary report write | **390.886** |

The final clock includes input and output hashes, real requests and outputs, decode verification and primary report serialization. It excludes agent coding/review/preparation, the interrupted attempt, ASR and subsequent comparison-page generation. `clock.json` records its boundary. This is one completed observation, without repeated/interleaved runs or a performance profile. CPU load before launch was approximately 36% on 12 logical processors. The historical before/after numbers do not establish a stable speedup or an optimal configuration.

## Same-video results

| Metric | Archived V1.3.1 | This repair |
|---|---:|---:|
| Subtitle stage seconds | 310.27 | 203.59 |
| Split feedback validation failures | 11 | **0** |
| Exhausted split fallback | Previously observed in tail | **0** |
| Logical speech groups | 231 | 197 |
| Groups above 1.25× | 37 | 27 |
| Groups at least 1.40× | 23 | 18 |
| Groups reaching 2.0× | 1 | **2** |
| Speed P50 / P90 / P95 | 1.011 / 1.400 / 1.508 | 1.036 / 1.350 / 1.484 |
| Continuing-source, zero-source-gap file pauses at least 1s | 6 | **0** |
| All file pauses at least 800ms | 29 | 28 |
| Longest file pause | 2115ms | **2609ms** |
| Display cues shorter than 450ms | 5 | **0** |
| Display cue overlaps | 0 | 0 |

The six corrected continuing-source pauses include the 1.883s separation near 6:19 and the 1.154s separation near 13:38. This statistic concerns gaps between placed files, not pauses inside TTS or a listening-quality score. The longer full-sentence pauses remain. Fewer groups does not imply naturalness.

At 10:06, the previous `非常庞大的。` artificial ending is absent; the new phrase ends with a comma. The 13:00-to-end text no longer comes from an exhausted fixed-word fallback. It contains complete source sentences/clauses such as the course announcement and closing thanks. The close still reaches **2× at 15:05.96–15:06.68**; the question at **2:09.16–2:10.28** also reaches 2×. The tail peak therefore has not been solved by the split repair alone.

Four nominal-window warnings remain, with maximum end overflow **1218ms**. Group onset drift ranges from **−180 to +376ms**. Estimated internal subtitle-segment drift ranges from **−2000 to +1221ms** and must not be confused with group onset drift or verified spoken alignment. The 350ms ordinary/700ms pressure product constraints are not established by this run.

The submitted TTS text retains normalized translated words and digits, with complete ordered segment IDs. This establishes text binding, not pronunciation or independent recognition of generated speech. Display timing provenance is 273 `word_boundary` and 90 `group_exact`; these labels do not prove human-verified word alignment.

Full WAV/MP4 decode passed. All-pairs placed audio-file intervals have zero overlaps. WAV duration is 908614ms, last threshold-detected active audio is 907900ms, and measured tail overflow is zero. Both compressed video bytes and the complete video packet timestamp/duration/size sequence match the input. Final AAC is approximately 163.4kbps with the existing 192k encoder target. Historical input/media hashes are unchanged.

## Remaining language and listening limits

The actual text still has language weaknesses. Near 6:12, `save them as, a big old chunk of work` became `并另存为，这可是一大堆工作`, which changes the relation between the clauses. Near 4:41, the source has the unfinished ellipsis `there are...`, while the translation ends `里面有。`. The punctuation-only diagnostic treats ASCII ellipsis as terminal punctuation, so its zero new synthetic-terminal count cannot establish that all semantic endings are appropriate. These require language/source-punctuation review; no video-specific patch or extra prompt loop was added to conceal them.

The SDD line still reads `这不就是 SDD 吗。` while source ASR is declarative `This is SDD.`. The current code does not invent question tone or missing closing quotation scope. Real original-audio listening would be required to resolve the source ambiguity.

Yunxi naturalness, mixed-language pronunciation, weak tails and picture/action alignment remain listening checks. This report does not claim the sample sounds better solely from the metrics. The 1.25× hard target remains red.

## Local delivery and reproducibility

- `work-dir/e2e-F3lL98Pj90o-natural-final-20261207/dubbed_wayfinder_preview.mp4`
- `work-dir/e2e-F3lL98Pj90o-natural-final-20261207/compare.html`: four-version progress-preserving player, six listening jumps and source/Chinese text comparison.
- `report.json`, `clock.json`, `comparison-audit.json`, `text-binding-audit.json`, immutable stage logs and input/output hashes in the same directory.
- Live script retained as `run_live.py`; comparison generator and invariant probes retained in the task directory. The live script intentionally refuses an existing output directory and fixed-revision mismatch. Reproduction requires a new isolated directory and explicit pinned revision, never deleting an earlier run.

The browser check loaded the entire 908.614s media without a decoder error, verified the tail jump and preserved current time when switching between V1.3.1 and the new sample. It did not constitute a human listening review.
