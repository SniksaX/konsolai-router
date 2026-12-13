# Router specification from the Konsolai source at HEAD d121d3d

References are to `/home/siraj/Desktop/other/Konsolai/code_base`. The repository was read only.

## a) System prompt and user message

The system prompt is `routerPrompt` at `internal/intent/router.go:66-85`, reproduced exactly:

```text
Classify the user's request into exactly one intent.
answer: greetings, questions, explanations, fixing or explaining a command, error or snippet the user pasted; anything answerable from general knowledge.
lookup: needs facts from this machine or project (files, versions, processes, ports) but changes nothing.
act: perform operations on the system (create, move or delete files and dirs, install, run commands, git).
build: write, modify or document code in a project (features, fixes, refactors, tests, docs, diagrams, exports).
If the user explicitly asks to search online, look something up on the web, or check a URL -> lookup.
References to the current location or its contents ('this', 'this one', 'here', 'this folder', 'the code here', 'ce dossier', 'ici', 'ce projet') mean the current directory -> lookup (or build if changes are requested). Never answer these without looking.
When unsure between answer and anything else, choose answer if the message is a question.
language is the ISO 639-1 code of the user's message.
reasoning=true when the request needs multi-step analysis: debugging an error or a pasted command, comparing approaches, non-trivial code questions. false for greetings, simple facts and simple commands.
effort is required: "none" | "low" | "high".
none: greetings, thanks, acknowledgements ('ok', 'good', 'merci', 'okey good'), small talk.
low: simple questions or single commands with an obvious answer. A single explicit command or a trivial operation is low. A how-to question about a well-known topic is low.
high: debugging, design or trade-off questions, analysis, multi-step tasks, anything with many constraints.
Acknowledgements and short reactions are ALWAYS intent answer, effort none, even after an act or build turn.
task is "analysis" when the user asks to analyse, review or give an opinion on code; "docs" when they ask to generate documentation, READMEs, diagrams or reports about code; otherwise "other".
continues_session: Pick the conversation this message follows up on, or 0 if it starts a new topic. Prefer 0 when unsure.
Prefer 0 (new topic) when the new request is a different task, even about the same project (e.g. a PDF overview after a README request).
needs_memory=true when the message refers to past conversations or decisions: last time, we decided, earlier, remember when, la dernière fois, on avait dit.
Never print a secret value in full. Refer to it by name and its first 4 characters.
```

With no recent-conversation candidates, `internal/intent/router.go:104-106` appends:

```text
There is no previous conversation.
```

The user message is the request text only. `internal/intent/router.go:115-118` constructs exactly two messages: system with the prompt text above, then user with the request. The lab template uses system with the no-history line plus one user message.

## b) Input contents and history

The router receives only the current prompt as a user message. It does not receive previous turn messages or `prev_turn`.

It may receive recent conversation candidates inside the system message. `FindCandidates` requests up to 3 recent sessions (`internal/turn/session.go:42-57`); `lastUserOf` truncates the last user message to 120 runes (`internal/turn/session.go:69-75`); `ToIntentCandidates` and `FormatCandidates` send index, age, title and last user text, not transcripts (`internal/turn/session.go:82-88`, `internal/intent/router.go:135-146`). The source candidate line uses a U+2014 character between the title and `last:` (`internal/intent/router.go:143`); this spec records it as an escape, not as a literal character in this file.

`prevCtx` is the last user plus last assistant text, but it is passed to the deterministic action floor, not to the router model prompt (`internal/turn/run.go:236-242`, `internal/intent/floor.go:58`).

Because the router does not receive prior turns, rows with `continues_session: true` are unlearnable from the prompt alone. The built lab data has 83 such train rows and 46 such eval rows; both are printed by `build_dataset.py`.

## c) Output schema, allowed values and parsing

The response schema is `decisionSchema` at `internal/intent/router.go:87`:

```json
{"type":"object","properties":{"intent":{"type":"string","enum":["answer","lookup","act","build"]},"language":{"type":"string"},"reason":{"type":"string"},"reasoning":{"type":"boolean"},"effort":{"type":"string","enum":["none","low","high"]},"task":{"type":"string","enum":["analysis","docs","other"]},"continues_session":{"type":"integer"},"needs_memory":{"type":"boolean"}},"required":["intent","language","reason","reasoning","effort","task","continues_session","needs_memory"],"additionalProperties":false}
```

Allowed values:

- `intent`: `answer`, `lookup`, `act`, `build`.
- `language`: ISO 639-1 string.
- `effort`: `none`, `low`, `high`. `medium` is NOT allowed by the router schema or by `parseDecision`. Any `medium` label in `me.json` was marked unsure in the derived data and listed in `agreement.md`; the source was not edited.
- `reason`: free string, no label.
- `reasoning`: boolean, no label.
- `task`: `analysis`, `docs`, `other`, no label.
- `continues_session`: integer candidate index, or 0.
- `needs_memory`: boolean.

Parsing is `internal/intent/router.go:198-236`. It extracts the first balanced JSON object, unmarshals it, requires a valid intent, defaults empty language to `en`, accepts empty effort by deriving it from reasoning, accepts empty task as `other`, clamps negative `continues_session` to 0, and rejects unknown enum values. It does not require non-empty reason, reasoning, task or continues_session at the Go decode layer, although the schema lists them as required.

Invalid JSON, invalid intent, invalid effort, invalid task, empty output or a model error uses `fallback` (`internal/intent/router.go:252-264`): lookup for a question in a repository, answer for a question, act otherwise. A fast-role error or fallback is retried once on main (`internal/turn/run.go:247-253`). A dead router host stops the turn (`internal/turn/run.go:255-266`).

The lab has labels for intent, effort, language, needs_memory and continues_session only. There are no labels for reason, reasoning or task. Options, not decided here:

- Option a: rely on the product tolerating missing fields. Risk: the API schema requires them and a strict backend can reject a response with only the labelled keys.
- Option b: emit constant filler for unlabelled fields. Risk: filler is not grounded in labels and exact-match evaluation can hide the problem.

The lab target contains only labelled fields in schema order, compact and valid.

## d) Product behavior of needs_memory and continues_session

`needs_memory` is a boolean in the decision (`internal/intent/router.go:52`). When it is true, `r.sessionMemoryHits` is called with `needed=true` (`internal/turn/run.go:357-360`). The phrase detector `LooksLikeMemory` can also force it true before that call (`internal/turn/run.go:357-358`, `internal/intent/router.go:239-249`). If the store, embedder and RAG are available, it runs `rag.SearchTune(..., scope="sessions", k=4)`, then appends the hits as one fenced user message before the current request (`internal/turn/history_recall.go:64-78`, `internal/turn/history_recall.go:28-58`). Missing memory or RAG returns no hits. It does not change the current session identity or the routed intent.

`continues_session` is an integer (`internal/intent/router.go:51`). A nonzero value is passed to `ApplyResume`, which returns candidate `continues_session - 1` when not a new session and the index is within the candidate list, otherwise an empty candidate (`internal/turn/session.go:90-95`). The selected candidate's stored history is loaded into the turn (`internal/turn/run.go:304-321`), and the routed intent updates the session row if routing updates are enabled (`internal/turn/run.go:327-332`). An index outside the candidate list is clamped to 0 before this path (`internal/intent/router.go:132-134`). With no previous conversation candidates, any nonzero value is therefore not meaningful.

The user's policy for these two fields is deliberate; `agreement.md` keeps their disagreements visible and does not correct them.

## e) Generation parameters

`internal/intent/router.go:120-121` sets:

- temperature 0
- max tokens 160
- thinking false
- response schema `decisionSchema`
- timeout `15*time.Second` at `internal/intent/router.go:101`

Other client defaults such as top-p, stop or seed are not set at this call site; those are unverified.

## f) Fast model role and fallback

The configured fast role name is `fast`. The resolved model id for that role is empty in the active profile, so the endpoint uses its own default model. The actual checkpoint behind that endpoint is unverified. No endpoint, key or other configuration value is printed here.

`routerClient` uses the fast client when it is reachable, otherwise the main client (`internal/turn/turn.go:312-319`). When the fast client returns an error or a fallback decision, the router call is retried once on main (`internal/turn/run.go:241-253`). The configured model id is used for trace output (`internal/turn/run.go:294-300`).

## Open questions

1. The fast config has no model id, so the matching Hugging Face instruct checkpoint and its license are unverified. `train_lora.py` therefore requires `--base` instead of guessing.
2. Whether the serving backend enforces the full required schema is unverified, which decides whether training on only the labelled fields works at inference.
3. `reason`, `reasoning` and `task` have no labels. The option a and option b risks above are open and not decided.
4. The actual served checkpoint, its license and any client defaults beyond temperature, max tokens and timeout are unverified because no model server was queried.

## Follow-up: output containing only intent, effort and language

The first training target has only `intent`, `effort` and `language`. The parser at `internal/intent/router.go:198-236` does not reject missing `reason`, `reasoning`, `task`, `continues_session` or `needs_memory`. The schema at `internal/intent/router.go:87` nevertheless lists all eight fields as required, so this only works if the serving backend does not enforce that schema. That enforcement is unverified.

If those fields are missing and the response reaches the parser:

- `reason` is empty. No parser error. It is used for trace output and for special continuation and fallback reason checks (`internal/turn/run.go:231-277`), so those special branches do not run. The turn still proceeds.
- `reasoning` is false. If `effort` is present and valid, `EffectiveEffort` returns that effort and reasoning has no effect. If `effort` is also missing, `parseDecision` derives low instead of high (`internal/intent/router.go:216-225`).
- `task` defaults to `other` (`internal/intent/router.go:226-230`). Docs-specific plan and prompt behavior turns off (`internal/turn/run.go:628`), and explore budgets use the `other` task (`internal/turn/run.go:771-784`).
- `needs_memory` is false. The router does not request automatic session recall. The phrase detector `LooksLikeMemory` can still set it true before recall (`internal/turn/run.go:357-358`), so recall is not fully disabled.
- `continues_session` is 0. `ApplyResume` returns no candidate (`internal/turn/session.go:90-95`), so no previous session is selected or loaded. A new session is created when needed (`internal/turn/run.go:304-321`).

So the product still works when the backend accepts incomplete JSON, but memory recall, session continuation, docs behavior and the reasoning-derived effort fallback silently change. If the backend rejects the incomplete object, the router call fails and the normal fallback path runs (`internal/intent/router.go:122-126`, `internal/intent/router.go:252-264`). No decision is made here about which behavior is acceptable.
