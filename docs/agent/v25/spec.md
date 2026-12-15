# v25 spec — `generate --draft N` and `serve --draft N`: how many of the drafter's guesses the card checks in a round (0 to 7, no flag = 7 as today)
- type: feature (a choice for speed). Built after v10 to v24 close, on the code they end with: read `src/answer.rs`, `src/bin/generate.rs`, `src/bin/serve.rs` and the DFlash tests of `src/gpu/model.rs` fresh (at plan time 1,305, 98, 859 lines; the library held 194 tests at v24's close; a reviewer was still checking the last fix of v10 to v24). `nsys`, `ncu` and anything on CUPTI are never run (three blue screens)
- request: "How about to make it added flag to config it too? Because some mtp if generate too much it will go very bad". Answer 1 (the user's own): `generate` and `serve` both take the flag. Asked which ideas to add: "Just config", none picked. Every default below is the planner's, taken for the user (not their word)
## Behavior
- B1 flag: `command_of(words)` — when the first word is exactly `--draft`, the second word is N and the words after it are the rest; N is a whole number from 0 to 7 (`MOST_DRAFTS` = `ROUND_WIDTH` − 1, the most one block of 8 columns can give); with no `--draft` first, N is 7 and the rest is every word. A second word that is missing, not a whole number or above 7 is `--draft must be a whole number from 0 to 7, got "<second word>"` (`""` when missing). `["--draft","3","what","is"]` → 3 and `["what","is"]`; `["hi","--draft","3"]` → 7 and all three words; `["--draft","8","hi"]` → the reason with `"8"`
- B2 generate: `generate [--draft N] <prompt>`. A bad flag prints B1's reason, a blank rest prints `usage: generate [--draft N] <prompt>`, each on stderr with exit 1, before the tokenizer is read and the model opens. Otherwise the engine is `GpuEngine::with_drafts(&model, N)`; stdout, the `reading the question` and `answer token` lines are as today, and `drafts: <accepted> of <drafted> accepted` counts only the guesses checked (`0 of 0` at N = 0)
- B3 serve: `serve [--draft N]`. `drafts_to_check(words)` is 7 for no word, N for `--draft N`, B1's reason for a bad N and `usage: serve [--draft N]` for any other word (`hello`, `--draft 3 hello`, `--draft=3`; `serve` ignores every word today); each prints on stderr and exits 1 before the port is bound. Each request runs `GpuEngine::with_drafts(model, N)`; routes, `max_tokens` and the log lines are as today
- B4 engine: `GpuEngine::new(model)` is `with_drafts(model, MOST_DRAFTS)`. `draft_width()` is 0 when `drafts` is 0, else the model's (DFlash 7, MTP 1, no drafter 0). `draft(id)` gives the model's guesses cut to the first `drafts`: DFlash still guesses 7 and still runs its 8-column block, the card checks 1 + N columns (2 to 8, widths the model already tests); MTP guesses 1, so every N from 1 gives 1
- B5 answer: `drafted += drafts.len()` (was `width`). The room test stays `fed + 1 + draft_width() > 2,048` → feed one token: a block needs 8 slots at any N
- B6 same text, the cost is time: the check gives the bits of feeding one token at a time at every width and keep (tests `a_check_gives_the_scores_of_feeding_one_by_one`, `a_check_then_keep_gives_the_bits_of_feeding_the_kept_tokens`), so every N gives today's text. N = 0 is not a model opened with no drafter: every round still fills the drafter's caches (`run_dflash_fill`) and the MTP layer still runs; only the guess and the check go
## Design
- optimizing for: the user's choice of N with the fewest parts (one flag, one engine field). Not optimizing for: the drafter's own time (N < 7 does not shorten the 8-column block), choosing N by itself, N for each request, a file or environment setting. Settings: none (a start-time argument; `MOST_DRAFTS` is a constant). Walls of `tiger-security`: none new (a start-time argument the user types on this PC, checked once at the edge in `command_of`; not a request field; `serve`'s own walls are v7's). Audit trail and log lines: none new
- `src/answer.rs`: `pub const MOST_DRAFTS: usize`; `pub struct CommandLine<'a> { pub drafts: usize, pub words: &'a [String] }`; `pub fn command_of(words: &[String]) -> Result<CommandLine<'_>, String>` with a private `fn drafts_of(text: &str) -> Result<usize, String>`; `GpuEngine` gets `drafts: usize` and `pub fn with_drafts(model: &'a GpuModel, drafts: usize) -> GpuEngine<'a>`; `draft_width`, `draft` and `answer` as B4 and B5. `trait Engine` gets no method, so `profile`, `record_expert_use`, `check_model` and the test fake `Replies` stay as they are
- `src/bin/generate.rs`: `usage()` becomes `fn stop(message: &str) -> !` (stderr, exit 1); `main` calls `command_of(&words)` then `prompt_of(line.words)`; `fn answer_on_gpu(full: &Tokenizer, ids: &[u32], drafts: usize, started: Instant)`. `src/bin/serve.rs`: `const USAGE: &str = "usage: serve [--draft N]"`, `fn drafts_to_check(words: &[String]) -> Result<usize, String>`, `main` reads the words before it binds, `fn answer_job(full: &Tokenizer, model: &GpuModel, drafts: usize, job: &Job) -> Option<Answer>`. `src/gpu/model.rs`: a test only
- tests, 4 new: `answer::tests::the_draft_flag_is_the_first_two_words_and_its_number_is_checked` (the rows of tasks.md); `answer::tests::a_check_counts_only_the_guesses_it_holds` (a fake of width 7 handing on 3 guesses: `check [a, b, c, d]`, `keep 2`, drafted 3, accepted 1); `gpu::model::tests::an_engine_hands_on_no_more_guesses_than_its_limit` (tiny DFlash model: limits 7, 3 and 1 give 7, 3 and 1 guesses, equal to the first ones of `draft_block` on a state fed the same 5 tokens, width 7; limit 0 gives width 0; `new` gives 7; tiny MTP model: limit 5 gives width 1 and 1 guess); `serve::tests::serve_takes_the_draft_flag_and_no_other_word` (5 rows). No unit test runs `generate`'s `main`: A1's `refuse` step and A3 are its proof
## Cases
```
which programs take the flag? ..... generate and serve ...................................... [user]
first word of the words?
├─ not --draft ......................... N = 7, every word is the rest ....................... [code]
└─ --draft, N = the second word
   ├─ missing, "", not whole, below 0 .. reason, exit 1, nothing opened ...................... [default]
   ├─ above 7 .......................... reason, exit 1, nothing opened ...................... [default]
   ├─ 0 ................................ no guess, no check, one token a round ............... [default]
   └─ 1 to 7
      ├─ DFlash folder there ........... guesses 7, checks the first N: 1 + N columns ........ [default]
      └─ no DFlash folder (MTP) ........ guesses 1, checks it: every N gives 1 ............... [default]
generate: what follows the flag?
├─ words .............................. the question ........................................ [code]
├─ nothing, or only blanks ............ usage line, exit 1 .................................. [code]
└─ --draft again, or any later word ... part of the question, as today ...................... [code]
serve: what follows the flag, or comes with no flag?
├─ nothing ............................ N as given, or 7 .................................... [code]
└─ any other word ..................... usage line, exit 1, the port not bound .............. [default]
an answer round, x chosen, not a stop id, max_tokens not reached?
├─ N = 0 .............................. feed x, one token a round ........................... [default]
├─ fed + 1 + draft_width() > 2,048 .... feed x: a block needs 8 slots, judged by 7, not N ... [code]
└─ room ............................... draft, check x and the guesses, keep the leading matches [code]
```
## Acceptance
- A1 — given any words, when `generate` or `serve` reads them, then `--draft N` first sets N, a bad N (and for `serve` any other word) stops with exit 1 and the reason or usage before the model opens or the port is bound, and a later `--draft` stays in the question
  - verify: the tests of the flag and of serve `ok` (T1); `bash docs/agent/v25/draft-check.sh refuse` → `refuse ok` (a python server holds port 8000, so a `serve` that bound first would exit 101)
- A2 — given an engine with limit N, when `answer` runs, then the card gets at most N guesses, none at 0, MTP gives 1 for every N from 1, and `drafted` counts only those
  - verify: `a_check_counts_only_the_guesses_it_holds` and `an_engine_hands_on_no_more_guesses_than_its_limit` `ok` (T1)
- A3 — given the real model and the count question, when `generate --draft 7`, `3` and `0` run, then each answer equals v16's text (`/home/user/v16-count-before.txt`), `drafts:` is a positive multiple of N for 7 and 3 and `0 of 0` for 0
  - verify: `draft-check.sh generate 7`, `3`, `0` → each `generate --draft <N> ok: …`
- A4 — given the real model, when `serve --draft 3` runs, then the France question gives `Paris`, the count question gives v16's text and port 8000 is free after the stop; given no flag, `speed-check.sh` still ends `speed ok`
  - verify: `draft-check.sh serve` → `serve --draft 3 ok`; `bash scripts/speed-check.sh && cmp /home/user/v16-count-before.txt /home/user/speed2.out` → `speed ok`, `cmp` silent
- A5 — given everything built, then fmt, clippy, every test and the architecture check pass
  - verify: `draft-check.sh tests` → `tests ok: <n> test binaries, 0 failed`; the architecture check of `architecture.md` → `ARCH_OK`
## Out of scope
- ideas offered and not picked: a table of `--draft` 0, 1, 3, 5, 7 on a prose question (ms a token and % accepted); N that adjusts itself from the last rounds (v18 left it out too); a `draft` field in each `serve` request; a speed line at the end of `generate`; the accepted count in `serve`'s `done` log line. Also left out: opening the model with no drafter at N = 0 (it would save the per-round fill), `-d`, `--help`, `--draft=3`, N from an environment variable or a file, `check_model`, `profile`, `record_expert_use`, `speed-check.sh` and every speed change
## Decisions
- the limit lives in the engine, not in `answer`'s inputs: `answer` already takes 5 (the v7 finding), and a trait method would touch `profile` and the fake; `draft_width()` keeps meaning the block's width, which the room test needs
- one home for the flag's rule, `command_of`, which both programs call; what each does with the rest stays in it (`prompt_of`, `drafts_to_check`). N above 7 is refused, not cut: 7 is all one block gives
- `serve` refusing other words is the planner's default, not the user's: a typo such as `--drafts 3` would start a server at 7 without a word
## Carried to the close (not for this version)
- memory: a decision note from answer 1 (source `user, v25 question 1`: both programs take `--draft N`, 0 to 7, no flag 7); a trap: `--draft 0` still runs the per-round fill, it is not a model with no drafter. Living docs: `behavior/serving.md` (B1 to B5, the `generate` and `serve` lines), `tree.md` and `docs/human/tree.md` (the `generate` and `serve` mains, the answer round), `architecture.md` (the run lines of `generate` and `serve`, test counts), the "today" lines of `docs/human/README.md`
