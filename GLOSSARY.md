# VideoCaptioner-Publisher

A video localization tool that turns source speech into translated subtitles and dubbed video.

## Language

**Video Context**:
The topic, referents, explanations, and relationships needed to understand speech within one source video.
_Avoid_: Video summary, term list

**Video Glossary**:
The terminology choices for names and concepts within one source video, with distinct meanings allowed to have distinct choices.
_Avoid_: Universal glossary, global dictionary

**Term Decision**:
A choice to retain or translate a source expression in a particular meaning, together with the source evidence supporting that choice.
_Avoid_: Word replacement, guessed translation

**Unresolved Term**:
A source expression whose meaning or preferred rendering remains uncertain after the available evidence has been considered.
_Avoid_: Confirmed term, accepted translation

**Single-Pass Translation**:
A translation mode whose initial response directly supplies target text without separately emitting an initial translation, a long critique, and a rewritten translation.
_Avoid_: Unreviewed translation, single HTTP attempt

**Localized Script**:
The chosen target-language wording shared by a video's dubbing and subtitle content.
_Avoid_: TTS rewrite, display-only translation
