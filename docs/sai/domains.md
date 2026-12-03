# SAI domains

The envelope `payload` is validated against the payload schema of the message's `domain`
(default `generic`). Domains are listed in
[`schemas/sai/domains/index.json`](https://github.com/anandprivate06/proving-ground/blob/main/schemas/sai/domains/index.json).
A message may also set `payload_schema` to the schema's `$id`; it must match the registry and is
never fetched. Unknown domains fail Standard conformance.

Each registry entry has a `schema` file and `kind_requires`, the payload keys that must be present
for a given `kind`.

| Domain | Payload | Required keys by kind | Derived from |
|---|---|---|---|
| `generic` | any object | none | n/a |
| `gymnasium` | `observation`, `action` (number, array or object), `reward`, `terminated`, `truncated`, `info` | observation: `observation`; action: `action` | `gymnasium-policy` adapter |
| `tool-agent` | `tool`, `arguments` (object), `call_id`, `result`, `error`, `message` | tool_call: `tool`; tool_result: `result` | `llm-tool-agent` and `http-agent` adapters (`{tool, arguments}` or `{message}`) |

`call_id` pairs a `tool_call` with its `tool_result`; it is optional for Standard and required
for Full conformance (in any domain).

Installed plugin [domains](../domains.md) register additional payload schemas under the same rules.

Outline payload schemas for `finance`, `education`, `power` and `quantum` ship as plugin [domains](../domains.md) (not in the built-in registry); they are [VALIDATE] outlines.
