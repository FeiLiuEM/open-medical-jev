# jev-compatible `/v1/systemone` sidecar (BigRabbit / Qwen4)

A standalone sidecar service that lets an existing agent talk to
**BigRabbit** (Qwen4-35B-A3B, `http://127.0.0.1:1919`) *exactly* as it talks to
TypeSafe's Jev server. The agent sends Jev-format requests
(`POST /v1/systemone`, per `openapi.json` in this directory) and gets Jev-format
responses back. **The agent changes nothing but its base URL.**

Built on BigRabbit's `POST /v1/score` logprob-readout primitive
(ProjectDMX/BigRabbit PR #23). This sidecar is an application-layer
jev-compatible service; it never modifies or restarts BigRabbit.

The sidecar never loads the model and never modifies or restarts BigRabbit —
it is strictly read-only against BigRabbit's `POST /v1/score`.

## Run

```bash
cd <this dir>
python3 -m venv .venv          # once (fastapi + uvicorn)
.venv/bin/pip install fastapi uvicorn
./run_service.sh               # or:
# .venv/bin/uvicorn jev_api:app --host 0.0.0.0 --port 1921
```

- **Port: 1921** (BigRabbit stays on 1919). Override with any free port.
- Endpoints: `POST /v1/systemone`, `GET /v1/models`, `GET /health`.
- Auth: none (local sidecar); Jev's `Authorization: Bearer` header is ignored
  if sent.
- Point the agent at `http://<this-host>:1921` instead of `api.typesafe.ai`.

Environment variables:

| var | default | meaning |
|---|---|---|
| `JEV_QWEN4_GGUF` | **REQUIRED — no default** | path of the Qwen4 GGUF that BigRabbit serves; used to resolve token IDs at startup |
| `JEV_BIGRABBIT_URL` | `http://127.0.0.1:1919` | BigRabbit base URL |
| `JEV_BIGRABBIT_MODEL` | *(unset → BigRabbit default)* | model name sent to `/v1/score` |
| `JEV_MODEL_NAME` | `qwen4` | model name echoed in responses / `/v1/models` |
| `JEV_SCORE_TIMEOUT_S` | `600` | `/v1/score` HTTP timeout |

## Decision mechanism — single-reader logit readout

For every question the sidecar builds a deterministic prompt
(`State: … Question: … <candidates> … Answer …: ` + trailing space), sends it
to BigRabbit `POST /v1/score` (batched: all questions in one call), and reads
the model's **real next-token log-softmax at the last prompt position** for the
candidate tokens. Those log-probs are renormalized over the candidate set only.
No generation, no self-reported numbers.

- **choice** — options labeled `A) …`, `B) …`, …; score the bare (`A`) and
  space-prefixed (`ĠA`) letter tokens per option, combine with logsumexp,
  renormalize; `choice` = argmax label; `confidence` = top-1 probability.
- **score** — `Rate from 0 to N where: 0) … 1) …`; score the bare digit tokens
  `0..N`; `score` = Σ i·pᵢ (expected); `legend` = `{str(i): criteria[i]}`;
  `confidence` = top-1 probability.
- **noul** — `A) yes / B) no` letter readout (verified more reliable than
  yes/no word tokens on Qwen4); `noul` = P(A)/(P(A)+P(B)) ∈ [0,1].
- **box** — NOT supported (MVP): returns a 400 error explaining why.

Token IDs are resolved at startup by exact string match against the tokenizer
vocabulary embedded in the GGUF file BigRabbit serves (`gguf_vocab.py`), never
guessed.

## Calibration caveat (important)

Raw softmax over readout logits is **NOT calibrated** — LLMs tend to be
overconfident. Jev's probabilities are RLCD-calibrated; **ours are real but
uncalibrated**. Do not treat them as calibrated correctness probabilities.
Temperature scaling / ensembling are future upgrades, out of MVP scope.

`confidence` is a **heuristic**: the top-1 probability of the renormalized
distribution (same definition for choice and score). It is a sharpness
statistic, not a calibrated probability. (`NoulAnswer` has no confidence field
in the spec, so none is emitted.)

`usage.output_tokens` is always `0`: the sidecar performs no generation.
`usage.input_tokens` is the real prompt-token count BigRabbit reported.

## MVP limits

- Question types: **choice, score, noul** (text). **box is deferred** (needs
  vision + bbox mechanism) → 400 error.
- Choice cardinality **≤ 26** (letter labels A–Z). jev allows ≤ 255; > 26
  options → 400 error.
- `state`: string, or object/array stringified deterministically
  (`json.dumps(sort_keys=True)`). **Images/assets are out of scope** → 400.
- Score levels: 1–10 (spec `maxItems: 10`), digits `0..N`.
- Errors: schema violations → 422 `{"detail":[{loc,msg,type,…}]}` (spec's
  `HTTPValidationError`); application rejections → 400 `{"detail": "…"}`
  (spec's `HTTPBadRequestError`); BigRabbit unreachable → 502 (the spec
  defines no upstream-error shape; documented deviation).
- No auth, no rate limiting, one batched `/v1/score` call per request
  (questions are answered together, sequentially batched by BigRabbit).

## Verify

```bash
./run_service.sh &            # or uvicorn as above
python3 validate_format.py --base http://127.0.0.1:1921
```

`validate_format.py` validates responses against the OpenAPI schemas in
`openapi.json` (field names/types/required-ness, probability sums, ranges),
runs the spec's quickstart examples + sanity questions + determinism +
error-shape checks. Last full run: **28/28 passed**.

## Files

| file | role |
|---|---|
| `jev_api.py` | FastAPI app (wire format + validation + errors) |
| `readout.py` | decision engine (prompts, token map, BigRabbit client, renorm) |
| `gguf_vocab.py` | minimal GGUF metadata parser (tokenizer vocab extraction) |
| `validate_format.py` | spec-driven format/semantic validator + test battery |
| `openapi.json` | TypeSafe Jev spec — the source of truth |
| `bigrabbit_openapi.json` | BigRabbit's own API spec (reference) |

`qwen4_vocab.json` is **not shipped**: it is generated at runtime by
`gguf_vocab.py` from the GGUF named in `JEV_QWEN4_GGUF`, and is gitignored.

SOURCE note: `openapi.json` fetched from https://api.typesafe.ai/openapi.json
(TypeSafe's public Jev API spec), bundled solely for format validation.
