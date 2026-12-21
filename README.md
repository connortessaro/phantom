# PHANTOM

PHANTOM picks **Standard** or **Frontier** for the next step of a coding task.
It reads the agent’s tool history and makes the decision locally, without a model call.
The [PHANTOM CLI](https://github.com/connortessaro/phantom-cli) uses the hosted
version of this router. You can run the algorithm here without an API key.

## Watch a model switch

Run `pnpm build` with Node.js 24 on macOS or Linux, then `pnpm demo`.
Press Enter after each step. This [synthetic build](examples/routing.mjs) runs
locally and makes no provider calls.

| What happened | Next tier | Why |
| --- | --- | --- |
| You ask the agent to fix CI | Standard | No tool history yet |
| The build runs out of memory | Frontier | Critical error |
| The agent reads the Makefile | Frontier | First of two extra requests |
| The agent lowers the number of parallel jobs | Frontier | Last extra request |
| The build succeeds | Standard | A recent edit and a clean build |

Try `pnpm demo strict` to see how a longer hold changes the result.
To route your own requests, [set up the CLI](https://phantom.codes/start).

## How the score works

[The tool history parser](src/tool_signals.rs) tracks errors and classifies recent tool calls.
[Scoring](src/scoring.rs) combines four signals into a signed score.

```text
activity = spinning + exploring
clean    = 1.2 if production > 0 and severity == 0, otherwise 0
score    = tanh(0.5 × (severity / 0.7 + activity − 1.5 × production − clean))
```

- **Severity** measures how badly recent tool calls failed.
- **Production** is the fraction of recent writes, edits, reads and plans that
  were writes or edits. With no such calls, the fraction is zero.
- **Spinning** and **exploring** both start at zero. At a depth of eight turns
  or more, if the agent made no recent writes or edits, one flag rises to one.
  A read or plan means exploring. Otherwise the agent is spinning.
  A turn is a run of messages from one side: the agent's, or the person's and
  the tools'. Chat and Responses give each parallel tool result its own
  message, and Anthropic packs them into one. Either way, the results make
  one turn.

A score above the threshold picks Frontier. A score below the negative
threshold picks Standard. Everything in between, including either boundary,
falls back to Standard.

For example, a severity of 0.7 with all other signals at zero gives
`tanh(0.5) ≈ 0.462`. Balanced picks Standard. Conservative and strict pick Frontier.

| [Preset](index.cjs) | Threshold | Extra requests on Frontier |
| --- | ---: | ---: |
| Balanced (default) | 0.5 | 2 |
| Conservative | 0.4 | 4 |
| Strict | 0.2 | 8 |

All presets count the kinds of the last three tool calls and check the last
three tool results for errors. A result with no text counts among the three
only if it failed. Outputs of the Responses built-in tools always count.
[The router](src/router.rs) checks for an active Frontier hold first.
Otherwise, a compaction summary, critical error or repeated failure selects
Frontier before scoring. Each new Frontier pick starts a hold for the
session. A held request uses one slot without restarting the hold.

## Try it

Run `pnpm build` with Node.js 24 on macOS or Linux. The build script installs
Rust 1.99 in your user cache if needed. Run this example from the repository root.

```sh
node <<'JS'
const { selectAuto, scoreAuto } = require('./index.cjs')
const messages = [
  { role: 'user', content: 'Fix the build' },
  { role: 'assistant', content: null, tool_calls: [
    { id: 'c1', type: 'function', function: { name: 'bash', arguments: '{"command":"make"}' } }
  ] },
  { role: 'tool', tool_call_id: 'c1', content: 'Traceback (most recent call last):\n  File x.py line 3\nError: command failed with exit code 1' }
]
async function compare() {
  console.log(await scoreAuto(messages))
  for (const preset of ['balanced', 'conservative', 'strict']) {
    const decision = await selectAuto(messages, 'openai_chat', undefined, preset)
    console.log(preset, decision.tier)
  }
}
compare()
JS
```

The [Node interface](index.d.ts) accepts OpenAI Chat Completions, OpenAI
Responses and Anthropic Messages. Pass a session ID to `selectAuto` to keep
the hold in memory, or use `selectAutoWithHold` to manage the count yourself.
An answer's `source` says why the router picked its tier and which fields
come with it.

Run `pnpm install` once. Then `pnpm typecheck` checks the TypeScript
declarations and the Rust workspace, and `pnpm test` tests the router and Node
bindings. For Rust alone, run `rustup toolchain install` once to
get the Rust that [rust-toolchain.toml](rust-toolchain.toml) names, then
`cargo test --locked -p phantom-router`.

## Attribution

PHANTOM adapts the stage router from [NVIDIA NeMo Switchyard](https://github.com/NVIDIA-NeMo/Switchyard/tree/c365efe832822541024704aadf6a0d5c81cc0528).
The code uses the [Apache 2.0 license](LICENSE). See [NOTICE](NOTICE) for attribution.

| Switchyard file (lines) | Kept here | What was kept |
| --- | --- | --- |
| `crates/libsy/src/algorithms/util/tool_signals.rs` (3,323) | `src/tool_signals.rs`, `src/tool_signals/` | The error table and its checks (`classify_text`, now `error_kinds_in` and `worst_severity`; `failure_fingerprint`; exit codes, compiler, runtime, patch and "not found" checks) in `failures.rs`, the tool-name lists and `code_mode_has_patch` in `call_kinds.rs`, the shell-command readers (`shell_segments`, `retrieval_command`, `git_is_retrieval` and the rest) in `shell_commands.rs`, and the extraction walk and `build_signal`, rewritten as `ToolSignals::from_conversation` and three named functions. Its unit tests that cover these, in `src/tool_signals/tests.rs` |
| `crates/libsy/src/algorithms/util/stage.rs` (1,571) | `src/scoring.rs`, `src/router.rs` | The constants, `dimensions_from_signal` (now `Signals::from_tool_signals`), `score_signal` (now `score_signals`), `override_reason`, `pick_tier`; and `StageClassifier`'s hold rules (`consume_hold`, `set_hold`, its `process` and `score`). Its scoring tests |
| `crates/libsy/src/algorithms/stage.rs` (978) | `src/router.rs` | `StageRouterConfig::new` defaults, the threshold check in `build_stage_route`, `FallOpen` |
| `crates/libsy/src/algorithms/fall_through.rs` (922) | `src/router.rs` | One state per session id and the one-hour expiry |
| `crates/switchyard-translation/src/codecs/openai_chat/buffered.rs` (1,332) | `src/decode/openai_chat.rs` | The request half of `decode_request`, `role_from_openai`, `decode_openai_content`, `decode_openai_tool_call`, `parse_arguments`, `prepend_openai_reasoning_blocks` |
| `crates/switchyard-translation/src/codecs/responses/buffered.rs` (2,162) | `src/decode/openai_responses.rs` | The request half of `decode_request`, `decode_responses_input` and its three placement helpers, `decode_responses_content`, `request_role_from_responses`, and the namespace part of `decode_responses_tools` |
| `crates/switchyard-translation/src/codecs/anthropic/buffered.rs` (1,356) | `src/decode/anthropic_messages.rs` | The request half of `decode_request`, `decode_anthropic_content`, `decode_anthropic_content_block`, `decode_tool_result_content` |
| `crates/switchyard-translation/src/util.rs` (574), `codecs/common.rs` (308), `error.rs`, `codex_namespaces.rs` (242) | `src/decode/` | `object`, `string_value`, `json_string`, `stable_id`, `desanitize_anthropic_tool_use_id`, `is_known_role_name`, `text_from_blocks`, `is_responses_native_input_item`, `qualified_tool_name`, `record_tool_namespace` |
| `crates/switchyard-translation/src/compaction.rs` (125) | `src/compaction.rs` | The `has_compaction` half of `normalize_compaction` |
| `crates/protocol/src/llm.rs` (876), `codex_namespaces.rs` (50), `metadata.rs` (699) | `src/conversation.rs`, `src/tool_signals/call_kinds.rs`, `src/router.rs` | The message types, cut to what the router reads; `split_qualified_name`; the session-id header rules |

Each copied file keeps NVIDIA's copyright line and says at its top what
Phantom changed.

### Compare project history offline

The experimental [historyShadow](history-shadow.mjs) function returns a suggestion for
comparison with a recorded choice. It never changes a routing session or calls a provider.
Use one project, model pair, harness version and verifier scope at a time. Count each
previous assignment once. Keep pending or interrupted work in the missing count.

Pass six integers in order. The WebAssembly export `history_shadow` reads the same JSON array.

| Field | Values |
| --- | --- |
| Version | 1 |
| Eligible tiers | 0, 1 or 2 after applying user choices and limits |
| Graded | Previous completed assignments with a verified pass or fail |
| Missing | Previous assignments without a conclusive outcome |
| Latest graded tier | 0 for none, 1 for Standard, 2 for Frontier |
| Latest grade | 0 for none, 1 for pass, 2 for fail |

For example, `[1, 2, 3, 0, 1, 2]` suggests Frontier after a failed Standard task.
With fewer than three grades, any missing outcomes or fewer than two eligible tiers,
the function returns a null tier. It also abstains on malformed input. Compare an
outcome with the suggested tier only when that tier actually did the work.

### Run the same router in WebAssembly

Install the pinned Rust toolchain and run these commands after the native build.

```sh
rustup target add wasm32-unknown-unknown
cargo build --locked --lib --release --target wasm32-unknown-unknown
node --test wasm.test.mjs
```

The [test](wasm.test.mjs) shows how to send a Chat Completions body to the module. Keep the UTF-8 input under 256 KiB. Pass each task's remaining hold into its next call. The module has no session cache or host imports.
