# Joint publishing validation — 2026-12-08

Status: passed for this iteration's offline publishing contracts and local CLI
integration. Live Bilibili submission and later post-upload operations are not
covered by this acceptance.

## Scope and ownership

The user requested joint debugging with the existing Claude session
`e501d096-1338-41a0-89ae-d0d6ad52f35b`. The current feature is
`feature/bilibili-publish-cli`, based on `f394161f73ceeb13818cdfb84ef8d22afda4f990`.

Claude owns the publishing implementation, CLI wiring, core/CLI tests, skill
documentation and CI. Codex owns `tests/test_publish/test_review_contracts.py`
and this report. File ownership was confirmed through Orca mail.

This iteration implements `publish init`, `validate`, `upload`, `reconcile`,
and offline `status`. It does not yet implement `pending`, `followup --once`,
post-upload chapters, richer editorial context, or cover design. Those remain
later stages of the agent-first publishing design.

## Independent baseline

The original three publishing modules were reviewed from a stable snapshot.
The same defects were subsequently reproduced against the live workflow with
synthetic subprocess responses and temporary local assets.

| Contract | Initial result |
| --- | --- |
| Reject `voucher` and `v_voucher` in extension fields | 2 failures |
| Preserve success when ordinary metadata mentions captcha/challenge/risk control | 4 failures |
| Reject malformed BVIDs rather than announce upload success | 4 failures |
| Detect exact and whitespace-normalized duplicate tags | 2 failures |
| Prevent extension fields overriding validated release/media fields | 6 failures |
| Persist write-ahead intent, fence restart after timeout and metadata edits | Passed |
| Reconcile original attempt metadata after the editable plan changes | Passed |
| Keep upload fenced when a remote listing finds nothing | Passed |
| Exclude another OS process while a workspace lock is held; release afterward | Passed |

Initial independent suite: **18 failed, 4 passed**, 22 cases total.
These failures are the regression baseline for the fixes; they are not an
accepted result. Ruff passed for the independent test file.

The tests block socket connections and use synthetic account files and fake
transport responses. The restart test explicitly denies opening the account
file. No real Bilibili upload, cookie-content read, LLM call or TTS call occurs.

```powershell
$env:PYTHONPATH = $PWD.Path
.venv\Scripts\python.exe -B -X utf8 -m pytest tests/test_publish/test_review_contracts.py --confcutdir=tests/test_publish -o addopts= -q --tb=line
.venv\Scripts\ruff.exe check tests/test_publish/test_review_contracts.py
```

## Fixes and independent final verification

All five original defects were corrected in the production implementation:
credential rules are shared and recursive, upload response metadata is excluded
from diagnostic challenge matching, malformed BVIDs are rejected, extension
fields use an explicit allowlist, and tags are checked for normalized duplicates.
The original 22 cases now pass.

Joint integration found and corrected two additional issues:

- CLI parser construction imported dubbing presets through an eager package
  export, loading the dubbing pipeline and ASR backends even for `publish`.
  `DubbingPipeline` now uses a lazy package export while retaining its public
  import interface and type-checking support.
- `config show` displayed embedded proxy username/password values. Configuration
  display now redacts authenticated URL userinfo without modifying the actual
  configured proxy.

The independent test file now contains **25 passing cases**, including the
original regressions, proxy credential display, an abrupt `os._exit` subprocess
test, and guarded CLI subprocess checks. The abrupt-exit test confirms that the
write-ahead uncertain receipt survives, the OS lock releases, and a fresh
workflow invocation remains fenced.

The guarded CLI test executes nine scenarios in fresh Python processes with an
isolated user profile and configuration. Imports of Qt, GUI code, ModelScope,
and ASR code raise immediately; transport/subprocess invocation and opening the
synthetic account reference also raise. Successful and error results parse as
single JSON objects. The test covers exit codes 0, 2, 3 and 4; upload-fence exit
code 5 is additionally exercised in the real-media smoke below.

Independent final commands and results:

| Check | Result |
| --- | --- |
| `pytest tests/test_publish/test_review_contracts.py --confcutdir=tests/test_publish -o addopts= -q --tb=line` | 25 passed |
| `ruff check videocaptioner/ tests/test_publish/ tests/test_cli/test_publish_cli.py` | Passed |
| `pyright videocaptioner/cli/ videocaptioner/core/publish/ videocaptioner/core/dubbing/__init__.py` | 0 errors, 0 warnings |
| `git diff --check` | Passed |

The final independent JUnit evidence is stored locally at
`D:/99_Temp/vc-publish-review-e501-1xej5n2i/joint-fixed.xml`.

## Actual local-media CLI smoke

Codex generated a one-second MP4 with FFmpeg in a new temporary directory,
confirmed full decoding with `ffmpeg -xerror`, and invoked actual CLI child
processes with the same import, credential-read and transport guards. The
video was 11,939 bytes; its filename and publishing directory contain Chinese
characters.

| Scenario | Exit | Observed status |
| --- | --- | --- |
| Initialize from local MP4 and synthetic source metadata | 0 | `initialized` |
| Initialize again without force | 0 | `preserved` |
| Validate the editable plan | 0 | `valid` |
| Default private upload preview | 0 | `dry_run`, `is_only_self=1` |
| Explicit public upload preview | 0 | `dry_run`, `is_only_self=0` |
| Inspect an untouched workspace | 0 | `none` |
| Reconcile preview without a receipt | 3 | `no_receipt` |
| Execute with a deliberately nonexistent uploader binary | 4 | `missing_binary` |
| Upload with a synthetic uncertain receipt | 5 | `fenced` |
| Reconcile preview using the persisted original attempt | 0 | `dry_run` |
| Inspect the uncertain workspace | 0 | `uncertain` |

All eleven scenarios emitted a single JSON object and had empty stderr.
Metadata initialization removed the synthetic tracking parameter, retained the
source URL and reprint declaration, and preserved existing editorial content
on repeated initialization. No actual uploader subprocess or network request
ran, and the synthetic account file remained unread.

Local evidence:
`D:/99_Temp/vc-publish-joint-smoke-h9u6yi1o/smoke-result.json`.

## Collaborating implementation lane evidence

Claude reported the following checks after the production fixes. These are
collaborator results, distinct from the independent checks above:

- Publishing, CLI and dubbing regression suite: **232 passed**.
- Skill tests: **30 passed**.
- Wheel build succeeded; the wheel contains the publishing CLI and all five
  publishing package modules.
- A preview using the existing accepted full-length dubbed video succeeded
  with private/public dry-run and offline status.

## Acceptance limits

- No real Bilibili submission or live remote reconciliation was executed.
  Transport outcomes, uncertainty, identity parsing and recovery were tested
  through synthetic responses. This does not establish current account login,
  upload-route availability, risk-control behavior, or platform acceptance.
- `pending`, bounded `followup --once`, chapters, collections and pinned
  comments remain unimplemented. No resident scheduler was introduced.
- Initialization scaffolds editable metadata; it does not prove editorial
  fidelity, copyright decisions, or title/cover quality. Richer context packs,
  media-review binding and cover design remain later work.
- Existing package dependencies still include GUI/model dependencies; avoiding
  runtime imports is verified, but this iteration does not claim a minimal
  independent headless installation.
- At final validation, changes are uncommitted on
  `feature/bilibili-publish-cli`. This acceptance did not merge or push them.
