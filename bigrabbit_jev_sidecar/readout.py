"""Decision engine for the jev-compatible sidecar.

Core primitive (first principles, single-reader logit readout):
    (state + question + candidates) -> probability distribution over candidates,
computed from Qwen4's REAL next-token logits via BigRabbit's POST /v1/score,
which returns log-softmax at the LAST prompt position for the token IDs we name.

We never ask the model to "report" probabilities (LLM-self-reported numbers are
unreliable); we read the model's actual next-token distribution over the
readout tokens and renormalize it over the candidate set.

CALIBRATION CAVEAT (read this before trusting any number we emit):
    Raw softmax over readout logits is NOT calibrated. LLMs are known to be
    overconfident; Jev's probabilities are RLCD-calibrated, ours are
    "real but uncalibrated". We do NOT claim calibration. Temperature scaling
    / ensembling are future upgrades, out of MVP scope.

CONFIDENCE CAVEAT:
    Jev returns a calibrated confidence. We cannot replicate that. We emit ONE
    simple, documented, consistent heuristic: the top-1 probability of the
    renormalized candidate distribution (for choice and score questions).
    It is a sharpness statistic, not a calibrated correctness probability.
    (NoulAnswer has no confidence field in the spec, so none is emitted.)

TOKEN MAPPING (verified, not assumed):
    Token IDs are resolved at startup by exact string match against the
    tokenizer vocabulary embedded in the Qwen4 GGUF file BigRabbit serves
    (gguf_vocab.py parses it; cached in qwen4_vocab.json).

    Verified facts about Qwen4's tokenizer (GGUF, gpt2 BPE, pre=qwen4):
      - Spaces are represented as U+0120 (Ġ) inside token strings; there are
        NO tokens starting with a literal space byte.
      - Single letters exist in two forms: bare "A".."Z" (ids 32..57) and
        space-prefixed "ĠA".."ĠZ" (ids 357..1799, non-contiguous).
      - Single digits exist ONLY bare: "0".."9" = ids 15..24. There is NO
        space-prefixed digit token (" 0" would be the two tokens Ġ + 0).
      - Empirically (temperature-0 generation cross-checks against the same
        prompts): after "Answer with the option letter only:" the model emits
        a SPACE-PREFIXED letter (" B", not "B"); after "Answer with a single
        digit:" it emits " 0" (Ġ then digit); yes/no answers come as
        " Yes"/" yes" (space-prefixed, capitalized or not).

    Consequences for the readout design (all empirically verified):
      - Every readout prompt ends with a TRAILING SPACE, so the last-position
        distribution is the distribution of the answer token proper.
      - Choice: score BOTH the bare and the space-prefixed letter token for
        each option; per-option logprob = logsumexp(bare, spaced); renormalize
        across options. (The spaced form dominates empirically; combining is
        robust if a prompt makes the bare form win.)
      - Score: score BARE digit tokens 0..N at the last position of a
        trailing-space prompt (no spaced-digit tokens exist; with the trailing
        space, the bare digit IS the faithful next token).
      - Noul: LETTER readout "A) yes / B) no" scored like choice (bare+spaced
        letter logsumexp); noul = P(A)/(P(A)+P(B)). Verified against the
        word-token readout (yes/no/" yes"/" Yes"/...) on an 8-case probe
        battery: both classified 8/8, but the letter readout had far wider
        margins (every case >= 0.44 from 0.5 vs the word readout's worst
        0.08 — e.g. scam text asked "Is this about billing?" gave 0.42 with
        words vs 0.02 with letters). Letters won; word variants are noisy on
        excited/scam-style text.
"""
import json
import math
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BIGRABBIT_URL = os.environ.get("JEV_BIGRABBIT_URL", "http://127.0.0.1:1919")
BIGRABBIT_MODEL = os.environ.get("JEV_BIGRABBIT_MODEL") or None  # None = server default
SCORE_TIMEOUT_S = float(os.environ.get("JEV_SCORE_TIMEOUT_S", "600"))

GGUF_PATH = os.environ.get("JEV_QWEN4_GGUF")
if not GGUF_PATH:
    raise RuntimeError(
        "set JEV_QWEN4_GGUF to the path of the Qwen4 GGUF that BigRabbit serves"
    )
VOCAB_CACHE = os.path.join(HERE, "qwen4_vocab.json")

G = "\u0120"  # Ġ — how the GGUF vocab encodes a leading space


class ReadoutError(RuntimeError):
    """Upstream (BigRabbit) failure or token-map failure."""


# --------------------------------------------------------------------------
# Token map
# --------------------------------------------------------------------------

def load_vocab():
    """Tokenizer vocabulary (list of token strings) from the GGUF BigRabbit
    serves. Falls back to the cached JSON if the GGUF is unreadable."""
    try:
        import gguf_vocab
        want = {"tokenizer.ggml.tokens"}
        _, _, _, meta = gguf_vocab.parse_metadata(GGUF_PATH, want)
        tokens = meta["tokenizer.ggml.tokens"]
        with open(VOCAB_CACHE, "w") as f:
            json.dump(tokens, f)
        return tokens, "gguf"
    except Exception as e:  # pragma: no cover
        if os.path.exists(VOCAB_CACHE):
            with open(VOCAB_CACHE) as f:
                return json.load(f), f"cache ({e})"
        raise ReadoutError(f"cannot load Qwen4 tokenizer vocab: {e}")


def build_token_map(vocab):
    """Resolve readout token IDs by exact string match. Fail loudly if any
    expected token is missing — never guess an ID."""
    index = {}
    for i, t in enumerate(vocab):
        index.setdefault(t, i)  # first occurrence (vocab has no dupes here)

    def need(text):
        if text not in index:
            raise ReadoutError(f"token {text!r} missing from Qwen4 vocab")
        return index[text]

    tm = {
        "letters_bare": {L: need(L) for L in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
        "letters_spaced": {L: need(G + L) for L in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
        "digits": {str(d): need(str(d)) for d in range(10)},
    }
    return tm


# --------------------------------------------------------------------------
# Prompt building (deterministic; every prompt ends with a trailing space)
# --------------------------------------------------------------------------

def stringify_content(value):
    """state / instructions / criteria values may be string | object | array.
    Objects/arrays are stringified deterministically (sorted keys)."""
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def build_choice_prompt(state_str, instructions, criteria):
    """criteria: ordered dict {label: description|object|array|None}."""
    lines = [f"State: {state_str}", "", "Question: " + (instructions or "Select the best option.")]
    lines.append("")
    lines.append("Options:")
    for i, label in enumerate(criteria):
        letter = chr(ord("A") + i)
        desc = criteria[label]
        if desc is None:
            lines.append(f"{letter}) {label}")
        else:
            lines.append(f"{letter}) {label}: {stringify_content(desc)}")
    lines.append("")
    lines.append("Answer with the option letter only: ")  # trailing space!
    return "\n".join(lines)


def build_score_prompt(state_str, instructions, criteria):
    """criteria: ordered list of level descriptions (1..10 items)."""
    n = len(criteria)
    lines = [f"State: {state_str}", "", "Question: " + (instructions or "Rate the state above.")]
    lines.append("")
    if n == 1:
        lines.append(f"The only rating level is:\n0) {stringify_content(criteria[0])}")
    else:
        lines.append(f"Rate from 0 to {n - 1} where:")
        for i, desc in enumerate(criteria):
            lines.append(f"{i}) {stringify_content(desc)}")
    lines.append("")
    lines.append("Answer with a single digit: ")  # trailing space!
    return "\n".join(lines)


def build_noul_prompt(state_str, instructions, criteria):
    """criteria: optional {true: ..., false: ...} (values string|object|array|None).
    Uses the letter readout (A=yes, B=no) — verified more reliable than the
    yes/no word tokens on Qwen4 (see module docstring)."""
    yes_desc = no_desc = None
    if isinstance(criteria, dict):
        yes_desc, no_desc = criteria.get("true"), criteria.get("false")
    yes_line = "A) yes" + (f": {stringify_content(yes_desc)}" if yes_desc is not None else "")
    no_line = "B) no" + (f": {stringify_content(no_desc)}" if no_desc is not None else "")
    lines = [f"State: {state_str}", "",
             "Question: " + (instructions or "Evaluate the state above.")]
    lines += ["", yes_line, no_line, ""]
    lines.append("Answer with the option letter only: ")  # trailing space!
    return "\n".join(lines)


# --------------------------------------------------------------------------
# BigRabbit client
# --------------------------------------------------------------------------

def score_tokens(prompts, token_id_groups):
    """One batched POST /v1/score: for each prompt, log-softmax at the last
    position for the named token IDs. Returns (list of {token_id: logprob},
    input_tokens)."""
    payload = {"prompt": prompts, "token_ids": token_id_groups}
    if BIGRABBIT_MODEL:
        payload["model"] = BIGRABBIT_MODEL
    req = urllib.request.Request(
        BIGRABBIT_URL.rstrip("/") + "/v1/score",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=SCORE_TIMEOUT_S) as r:
            resp = json.load(r)
    except Exception as e:
        raise ReadoutError(f"BigRabbit /v1/score failed: {e}") from e
    results = resp.get("results")
    if not results or len(results) != len(prompts):
        raise ReadoutError(f"unexpected /v1/score response: {str(resp)[:300]}")
    by_index = {r["index"]: {lp["token_id"]: lp["logprob"] for lp in r["logprobs"]}
                for r in results}
    lps = [by_index[i] for i in range(len(prompts))]
    input_tokens = int(resp.get("usage", {}).get("prompt_tokens", 0))
    return lps, input_tokens


# --------------------------------------------------------------------------
# Distribution helpers
# --------------------------------------------------------------------------

def _logsumexp(values):
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def _softmax_from_logprobs(logprobs):
    """logprobs: dict candidate->logprob. Returns dict candidate->probability
    summing to 1 (renormalized over the candidate set ONLY — the rest of the
    vocabulary is intentionally discarded)."""
    m = max(logprobs.values())
    exps = {k: math.exp(v - m) for k, v in logprobs.items()}
    tot = sum(exps.values())
    return {k: e / tot for k, e in exps.items()}


def top1(probabilities):
    """Heuristic confidence: top-1 probability of the renormalized
    distribution. NOT calibrated (see module docstring)."""
    return max(probabilities.values())


# --------------------------------------------------------------------------
# Per-type answer computation
# --------------------------------------------------------------------------

def compute_answers(state, questions, tm, score_fn):
    """Compute all answers. score_fn(prompts, id_groups) -> (lps, input_tokens).
    Returns (answers_dict, input_tokens)."""
    state_str = stringify_content(state)
    prompts, id_groups, builders = [], [], []
    for qname, q in questions.items():
        qtype = q["type"]
        if qtype == "choice":
            criteria = q["criteria"]
            labels = list(criteria.keys())
            prompt = build_choice_prompt(state_str, q.get("instructions"), criteria)
            ids = []
            for i, label in enumerate(labels):
                L = chr(ord("A") + i)
                ids += [tm["letters_bare"][L], tm["letters_spaced"][L]]
            builders.append(("choice", qname, labels))
        elif qtype == "score":
            criteria = q["criteria"]
            prompt = build_score_prompt(state_str, q.get("instructions"), criteria)
            ids = [tm["digits"][str(i)] for i in range(len(criteria))]
            builders.append(("score", qname, list(range(len(criteria)))))
        elif qtype == "noul":
            prompt = build_noul_prompt(state_str, q.get("instructions"), q.get("criteria"))
            # letter readout: A=yes, B=no; bare + spaced variants of each
            ids = [tm["letters_bare"]["A"], tm["letters_spaced"]["A"],
                   tm["letters_bare"]["B"], tm["letters_spaced"]["B"]]
            builders.append(("noul", qname, None))
        else:
            raise ReadoutError(f"question {qname!r}: unsupported type {qtype!r}")
        prompts.append(prompt)
        id_groups.append(ids)

    lps_list, input_tokens = score_fn(prompts, id_groups)

    answers = {}
    for (qtype, qname, _), lps in zip(builders, lps_list):
        if qtype == "choice":
            criteria = questions[qname]["criteria"]
            labels = list(criteria.keys())
            # per-option logprob = logsumexp(bare, spaced) for that letter
            per_opt = {}
            for i, label in enumerate(labels):
                L = chr(ord("A") + i)
                vals = [lps[tm["letters_bare"][L]], lps[tm["letters_spaced"][L]]]
                per_opt[label] = _logsumexp(vals)
            probs = _softmax_from_logprobs(per_opt)
            best = max(labels, key=lambda l: probs[l])
            answers[qname] = {
                "type": "choice",
                "choice": best,
                "confidence": top1(probs),
                "probabilities": {l: probs[l] for l in labels},
            }
        elif qtype == "score":
            criteria = questions[qname]["criteria"]
            n = len(criteria)
            per_level = {i: lps[tm["digits"][str(i)]] for i in range(n)}
            probs = _softmax_from_logprobs(per_level)
            expected = sum(i * p for i, p in probs.items())
            answers[qname] = {
                "type": "score",
                "score": expected,
                "confidence": top1(probs),
                "legend": {str(i): criteria[i] for i in range(n)},
                "probabilities": {str(i): probs[i] for i in range(n)},
            }
        else:  # noul
            # P(yes) = exp(logsumexp over A variants); same for B=no.
            p_yes = math.exp(_logsumexp([lps[tm["letters_bare"]["A"]],
                                         lps[tm["letters_spaced"]["A"]]]))
            p_no = math.exp(_logsumexp([lps[tm["letters_bare"]["B"]],
                                        lps[tm["letters_spaced"]["B"]]]))
            noul = p_yes / (p_yes + p_no)
            answers[qname] = {"type": "noul", "noul": noul}
    return answers, input_tokens
