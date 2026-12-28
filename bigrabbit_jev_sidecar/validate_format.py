#!/usr/bin/env python3
"""Validate the jev sidecar's responses against the TypeSafe OpenAPI spec.

The spec (openapi.json, same directory) is the source of truth. This script:

  1. Implements a small JSON-Schema validator covering the subset of
     OpenAPI/JSON-Schema used by the spec ($ref, type, required, properties,
     additionalProperties, items, anyOf, oneOf+discriminator, const, enum,
     min/maxProperties, min/maxItems, minimum/maximum).
  2. Sends the spec's own quickstart example requests (choice, score, noul)
     plus a mixed request and validates every response against
     SystemOneResponse / ChoiceAnswer / ScoreAnswer / NoulAnswer.
  3. Runs representative decision-sanity questions and checks sanity
     (argmax, ranges, sane answers).
  4. Checks determinism (same request twice -> byte-identical JSON).
  5. Checks error handling: malformed requests must produce the spec's
     error shapes (422 HTTPValidationError {"detail":[{loc,msg,type}]},
     400 HTTPBadRequestError {"detail": str}).
  6. Validates GET /v1/models against ModelMetadataList.

Usage:  python3 validate_format.py [--base http://127.0.0.1:1921]
Exit code 0 iff every check passes.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(open(os.path.join(HERE, "openapi.json")))
SCHEMAS = SPEC["components"]["schemas"]

PASS, FAIL = "PASS", "FAIL"
results = []


def record(name, ok, detail=""):
    results.append((name, ok, detail))
    print(f"[{PASS if ok else FAIL}] {name}" + (f" — {detail}" if detail else ""))
    return ok


# ---------------------------------------------------------------------------
# Minimal JSON-Schema validator (subset used by this OpenAPI 3.1 spec)
# ---------------------------------------------------------------------------

def _resolve(schema):
    while "$ref" in schema:
        ref = schema["$ref"]
        assert ref.startswith("#/"), f"only local refs supported: {ref}"
        node = SPEC
        for part in ref[2:].split("/"):
            node = node[part]
        schema = node
    return schema


def _type_ok(inst, t):
    if t == "object":
        return isinstance(inst, dict)
    if t == "array":
        return isinstance(inst, list)
    if t == "string":
        return isinstance(inst, str)
    if t == "integer":
        return isinstance(inst, int) and not isinstance(inst, bool)
    if t == "number":
        return isinstance(inst, (int, float)) and not isinstance(inst, bool)
    if t == "boolean":
        return isinstance(inst, bool)
    if t == "null":
        return inst is None
    return True


def validate(inst, schema, path="$", errs=None):
    """Validate inst against schema; append human-readable errors to errs."""
    if errs is None:
        errs = []
    schema = _resolve(schema)

    if "const" in schema and inst != schema["const"]:
        errs.append(f"{path}: value {inst!r} != const {schema['const']!r}")
    if "enum" in schema and inst not in schema["enum"]:
        errs.append(f"{path}: value {inst!r} not in enum {schema['enum']}")

    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(inst, t) for t in types):
            errs.append(f"{path}: expected type {types}, got {type(inst).__name__}")
            return errs  # further checks are meaningless

    if isinstance(inst, dict):
        for req in schema.get("required", []):
            if req not in inst:
                errs.append(f"{path}: missing required field {req!r}")
        props = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        for k, v in inst.items():
            if k in props:
                validate(v, props[k], f"{path}.{k}", errs)
            elif addl is False:
                errs.append(f"{path}: unexpected field {k!r}")
            elif isinstance(addl, dict):
                validate(v, addl, f"{path}.{k}", errs)
        # discriminator-aware oneOf: pick branch by discriminator value
        if "oneOf" in schema:
            disc = schema.get("discriminator", {})
            dprop = disc.get("propertyName")
            mapping = disc.get("mapping", {})
            if dprop and isinstance(inst, dict) and dprop in inst:
                target = mapping.get(inst[dprop])
                if target:
                    # mapping values are $ref strings; wrap so _resolve handles them
                    validate(inst, {"$ref": target} if isinstance(target, str) else target,
                             path, errs)
                else:
                    errs.append(f"{path}: discriminator value {inst[dprop]!r} unmapped")
            else:
                branch_errs = []
                any_ok = False
                for i, branch in enumerate(schema["oneOf"]):
                    sub = []
                    validate(inst, branch, path, sub)
                    if not sub:
                        any_ok = True
                        break
                    branch_errs.append(sub)
                if not any_ok:
                    errs.append(f"{path}: matches no oneOf branch; "
                                f"first branch errors: {branch_errs[0][:3]}")
        if "anyOf" in schema:
            if not any(not _errs_of(inst, b) for b in schema["anyOf"]):
                errs.append(f"{path}: matches no anyOf branch")

    if isinstance(inst, list):
        if "minItems" in schema and len(inst) < schema["minItems"]:
            errs.append(f"{path}: too few items ({len(inst)})")
        if "maxItems" in schema and len(inst) > schema["maxItems"]:
            errs.append(f"{path}: too many items ({len(inst)})")
        items = schema.get("items")
        if isinstance(items, dict):
            for i, v in enumerate(inst):
                validate(v, items, f"{path}[{i}]", errs)

    if isinstance(inst, dict):
        if "minProperties" in schema and len(inst) < schema["minProperties"]:
            errs.append(f"{path}: too few properties ({len(inst)})")
        if "maxProperties" in schema and len(inst) > schema["maxProperties"]:
            errs.append(f"{path}: too many properties ({len(inst)})")

    if isinstance(inst, (int, float)) and not isinstance(inst, bool):
        if "minimum" in schema and inst < schema["minimum"]:
            errs.append(f"{path}: {inst} < minimum {schema['minimum']}")
        if "maximum" in schema and inst > schema["maximum"]:
            errs.append(f"{path}: {inst} > maximum {schema['maximum']}")

    return errs


def _errs_of(inst, schema):
    return validate(inst, schema, "$", [])


# ---------------------------------------------------------------------------
# Response semantic checks (beyond schema)
# ---------------------------------------------------------------------------

def check_response_semantics(resp, req_body):
    """Field-name/type/structure checks + probability sums + sanity invariants."""
    errs = []
    questions = req_body["questions"]

    # top-level: model, answers, usage required; answers keyed by question names
    for k in ("model", "answers", "usage"):
        if k not in resp:
            errs.append(f"response missing top-level field {k!r}")
    if set(resp.get("answers", {})) != set(questions):
        errs.append(f"answer keys {set(resp.get('answers', {}))} != question keys {set(questions)}")
    usage = resp.get("usage", {})
    for k in ("input_tokens", "output_tokens"):
        if not isinstance(usage.get(k), int) or usage[k] < 0:
            errs.append(f"usage.{k} must be a non-negative integer, got {usage.get(k)!r}")

    for qname, q in questions.items():
        a = resp.get("answers", {}).get(qname)
        if not isinstance(a, dict):
            errs.append(f"{qname}: answer missing/not an object")
            continue
        if a.get("type") != q["type"]:
            errs.append(f"{qname}: answer type {a.get('type')!r} != question type {q['type']!r}")
        if q["type"] == "choice":
            probs = a.get("probabilities", {})
            if set(probs) != set(q["criteria"]):
                errs.append(f"{qname}: probability keys != criteria keys")
            s = sum(probs.values())
            if abs(s - 1.0) > 1e-6:
                errs.append(f"{qname}: probabilities sum to {s}, not 1")
            if a.get("choice") not in q["criteria"]:
                errs.append(f"{qname}: choice {a.get('choice')!r} not among criteria")
            # choice must be argmax of probabilities
            if probs and a.get("choice") != max(probs, key=probs.get):
                errs.append(f"{qname}: choice is not argmax of probabilities")
            if not (0.0 <= a.get("confidence", -1) <= 1.0):
                errs.append(f"{qname}: confidence {a.get('confidence')} not in [0,1]")
            for k, v in probs.items():
                if not (0.0 <= v <= 1.0):
                    errs.append(f"{qname}: probability {k}={v} not in [0,1]")
        elif q["type"] == "score":
            n = len(q["criteria"])
            probs = a.get("probabilities", {})
            legend = a.get("legend", {})
            if set(probs) != {str(i) for i in range(n)}:
                errs.append(f"{qname}: probability keys != level indices")
            if set(legend) != {str(i) for i in range(n)}:
                errs.append(f"{qname}: legend keys != level indices")
            s = sum(probs.values())
            if abs(s - 1.0) > 1e-6:
                errs.append(f"{qname}: probabilities sum to {s}, not 1")
            sc = a.get("score")
            if not isinstance(sc, (int, float)) or not (0.0 <= sc <= n - 1):
                errs.append(f"{qname}: score {sc} not in [0,{n-1}]")
            if not (0.0 <= a.get("confidence", -1) <= 1.0):
                errs.append(f"{qname}: confidence {a.get('confidence')} not in [0,1]")
        elif q["type"] == "noul":
            nv = a.get("noul")
            if not isinstance(nv, (int, float)) or not (0.0 <= nv <= 1.0):
                errs.append(f"{qname}: noul {nv} not in [0,1]")
    return errs


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

BASE = None


def post_systemone(body, raw=None, query=""):
    url = BASE + "/v1/systemone" + query
    data = raw if raw is not None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            text = r.read().decode()
            try:
                return r.status, text, json.loads(text)
            except Exception:
                return r.status, text, None
    except urllib.error.HTTPError as e:
        text = e.read().decode()
        try:
            return e.code, text, json.loads(text)
        except Exception:
            return e.code, text, None


def get(path):
    url = BASE + path
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


# ---------------------------------------------------------------------------
# Test battery
# ---------------------------------------------------------------------------

def run_quickstart_examples():
    examples = (SPEC["paths"]["/v1/systemone"]["post"]
                ["requestBody"]["content"]["application/json"]["examples"])
    for name in ("noul", "choice", "score"):
        req_body = examples[name]["value"]
        status, raw, resp = post_systemone(req_body)
        if not record(f"quickstart[{name}] HTTP 200", status == 200, f"got {status}: {raw[:200]}"):
            continue
        errs = validate(resp, SCHEMAS["SystemOneResponse"])
        errs += check_response_semantics(resp, req_body)
        record(f"quickstart[{name}] schema+semantics", not errs, "; ".join(errs[:3]))
        print("    request : " + json.dumps(req_body)[:160])
        print("    response: " + json.dumps(resp)[:300])


def run_mixed_request():
    req_body = {
        "model": "qwen4",
        "state": {"message": "URGENT!!! Your account will be deleted in 24 hours. "
                             "Verify now: http://bit.ly/xxx", "subject": "Account alert"},
        "questions": {
            "billing": {"type": "noul", "instructions": "Is this message about billing?"},
            "tone": {"type": "choice", "instructions": "What is the tone?",
                     "criteria": {"angry": "Hostile or threatening",
                                  "calm": "Neutral", "excited": "Enthusiastic"}},
            "urgency": {"type": "score", "instructions": "How urgent is this?",
                        "criteria": ["Can wait", "This week", "Today"]},
            "has_link": {"type": "noul"},  # no instructions, no criteria
        },
    }
    status, raw, resp = post_systemone(req_body)
    if not record("mixed-request HTTP 200", status == 200, f"got {status}: {raw[:200]}"):
        return
    errs = validate(resp, SCHEMAS["SystemOneResponse"])
    errs += check_response_semantics(resp, req_body)
    record("mixed-request schema+semantics", not errs, "; ".join(errs[:3]))
    print("    response: " + json.dumps(resp)[:400])


def run_sanity_questions():
    state_good = ("Hi team, just wanted to say the onboarding flow is excellent and "
                  "the support rep solved my issue in minutes. Great work!")
    state_bad = ("This is the third time my order is late and the support bot keeps "
                 "giving me the runaround. I am furious and want a refund NOW.")
    state_spam = ("CONGRATULATIONS!!! You have been selected for a FREE cruise! "
                  "Reply WIN with your bank details to claim!!!")
    # (a) sentiment choice on angry text
    ra = {"state": state_bad, "questions": {
        "sentiment": {"type": "choice", "instructions": "What is the tone of this message?",
                      "criteria": {"angry": "An upset or hostile message",
                                   "calm": "A neutral or polite message",
                                   "excited": "An enthusiastic or eager message"}}}}
    s, raw, resp = post_systemone(ra)
    ok = s == 200 and resp["answers"]["sentiment"]["choice"] == "angry"
    record("sanity: hostile text -> choice=angry", ok,
           json.dumps(resp.get("answers", {}))[:200] if resp else raw[:120])
    if resp:
        errs = validate(resp, SCHEMAS["SystemOneResponse"]) + check_response_semantics(resp, ra)
        record("sanity: hostile text schema", not errs, "; ".join(errs[:2]))

    # (b) positive choice on good text
    rb = {"state": state_good, "questions": {
        "sentiment": {"type": "choice", "instructions": "What is the tone of this message?",
                      "criteria": {"angry": "An upset or hostile message",
                                   "calm": "A neutral or polite message",
                                   "excited": "An enthusiastic or eager message"}}}}
    s, raw, resp = post_systemone(rb)
    ok = s == 200 and resp["answers"]["sentiment"]["choice"] in ("calm", "excited")
    record("sanity: positive text -> choice in {calm,excited}", ok,
           json.dumps(resp.get("answers", {}))[:200] if resp else raw[:120])

    # (c) urgency noul
    rc = {"state": "Your account will be permanently deleted within 24 hours unless "
                   "you verify your identity immediately.",
          "questions": {"urgent": {"type": "noul",
                                   "instructions": "Is this message urgent?"}}}
    s, raw, resp = post_systemone(rc)
    ok = s == 200 and resp["answers"]["urgent"]["noul"] > 0.9
    record("sanity: deadline threat -> noul>0.9", ok,
           json.dumps(resp.get("answers", {}))[:200] if resp else raw[:120])

    # (d) spam noul (billing question on spam -> no)
    rd = {"state": state_spam, "questions": {
        "billing": {"type": "noul", "instructions": "Is this message about billing?"}}}
    s, raw, resp = post_systemone(rd)
    ok = s == 200 and resp["answers"]["billing"]["noul"] < 0.1
    record("sanity: spam vs billing -> noul<0.1", ok,
           json.dumps(resp.get("answers", {}))[:200] if resp else raw[:120])

    # (e) quality score on a good review
    re_ = {"state": "The product works exactly as described, setup took five minutes, "
                    "and the documentation is clear. I would highly recommend it.",
           "questions": {"quality": {"type": "score",
                                     "instructions": "How positive is this review?",
                                     "criteria": ["Negative", "Mixed", "Positive",
                                                  "Very positive", "Outstanding"]}}}
    s, raw, resp = post_systemone(re_)
    ok = s == 200 and resp["answers"]["quality"]["score"] >= 3.0
    record("sanity: great review -> score>=3.0 (0..4)", ok,
           json.dumps(resp.get("answers", {}))[:220] if resp else raw[:120])
    if resp:
        errs = validate(resp, SCHEMAS["SystemOneResponse"]) + check_response_semantics(resp, re_)
        record("sanity: review schema", not errs, "; ".join(errs[:2]))
        print("    quality answer: " + json.dumps(resp["answers"]["quality"])[:300])


def run_determinism():
    body = {"state": "The battery life is mediocre but the screen is beautiful.",
            "questions": {
                "tone": {"type": "choice", "instructions": "Tone?",
                         "criteria": {"positive": "Praises", "negative": "Criticizes",
                                      "mixed": "Both praises and criticizes"}},
                "sent": {"type": "noul", "instructions": "Is this about hardware?"}}}
    s1, raw1, _ = post_systemone(body)
    s2, raw2, _ = post_systemone(body)
    record("determinism: identical request twice -> byte-identical JSON",
           s1 == 200 and s2 == 200 and raw1 == raw2,
           "" if raw1 == raw2 else f"{raw1[:120]} != {raw2[:120]}")
    print("    response: " + raw1[:300])


def run_error_handling():
    # (1) missing state -> 422 HTTPValidationError, spec's exact example shape
    s, raw, resp = post_systemone({"questions": {"q": {"type": "noul"}}})
    ok = (s == 422 and isinstance(resp, dict) and isinstance(resp.get("detail"), list)
          and resp["detail"] and all(
              set(("loc", "msg", "type")) <= set(d) for d in resp["detail"]))
    loc_ok = ok and resp["detail"][0]["loc"] == ["body", "state"] \
        and resp["detail"][0]["msg"] == "Field required" \
        and resp["detail"][0]["type"] == "missing"
    record("error: missing state -> 422 with loc/body/state 'Field required'",
           ok and loc_ok, f"HTTP {s}: {raw[:200]}")

    # (2) missing questions
    s, raw, resp = post_systemone({"state": "x"})
    ok = s == 422 and resp["detail"][0]["loc"] == ["body", "questions"]
    record("error: missing questions -> 422 loc body/questions", ok, f"HTTP {s}: {raw[:150]}")

    # (3) empty questions
    s, raw, resp = post_systemone({"state": "x", "questions": {}})
    record("error: empty questions -> 422", s == 422, f"HTTP {s}: {raw[:150]}")

    # (4) invalid question type
    s, raw, resp = post_systemone({"state": "x", "questions": {"q": {"type": "vibe"}}})
    record("error: unknown question type -> 422", s == 422, f"HTTP {s}: {raw[:150]}")

    # (5) malformed JSON body
    s, raw, resp = post_systemone(None, raw=b'{"state": ')
    ok = s == 422 and isinstance(resp, dict) and isinstance(resp.get("detail"), list)
    record("error: malformed JSON -> 422 HTTPValidationError shape", ok,
           f"HTTP {s}: {raw[:150]}")

    # (6) box question -> 400 HTTPBadRequestError (documented MVP limit)
    s, raw, resp = post_systemone(
        {"state": "photo", "questions": {"box_q": {"type": "box",
                                                   "instructions": "Find the cat."}}})
    ok = s == 400 and isinstance(resp, dict) and isinstance(resp.get("detail"), str)
    record("error: box question -> 400 {detail: str} (MVP: not supported)", ok,
           f"HTTP {s}: {raw[:200]}")

    # (7) choice cardinality > 26 -> 400 (MVP limit; jev allows 255)
    crit = {f"opt{i}": f"Option {i}" for i in range(27)}
    s, raw, resp = post_systemone(
        {"state": "x", "questions": {"q": {"type": "choice", "criteria": crit}}})
    ok = s == 400 and isinstance(resp.get("detail"), str) and "26" in resp["detail"]
    record("error: 27-option choice -> 400 mentioning the 26 limit", ok,
           f"HTTP {s}: {raw[:200]}")

    # (8) image assets -> 400 (MVP scope)
    s, raw, resp = post_systemone(
        {"state": "photo", "assets": {"p": {"type": "image", "format": "png",
                                            "data_base64": "AAA"}},
         "questions": {"q": {"type": "noul"}}})
    record("error: image assets -> 400 (MVP: no images)", s == 400,
           f"HTTP {s}: {raw[:150]}")

    # (9) query/body model mismatch -> 400
    s, raw, resp = post_systemone({"model": "a", "state": "x",
                                   "questions": {"q": {"type": "noul"}}},
                                  query="?model=b")
    record("error: query model != body model -> 400", s == 400, f"HTTP {s}: {raw[:150]}")

    # (10) score criteria too many items (>10) -> 422 (spec maxItems 10)
    s, raw, resp = post_systemone(
        {"state": "x", "questions": {"q": {"type": "score", "criteria": list(range(11))}}})
    record("error: 11 score levels -> 422 (spec maxItems=10)", s == 422,
           f"HTTP {s}: {raw[:150]}")


def run_models_endpoint():
    s, resp = get("/v1/models")
    if not record("GET /v1/models HTTP 200", s == 200, str(resp)[:150]):
        return
    errs = validate(resp, SCHEMAS["ModelMetadataList"])
    record("GET /v1/models validates against ModelMetadataList", not errs,
           "; ".join(errs[:3]))
    print("    " + json.dumps(resp)[:250])


def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:1921")
    args = ap.parse_args()
    BASE = args.base.rstrip("/")

    print(f"== validating against {BASE} (spec: openapi.json v{SPEC['info']['version']}) ==\n")
    run_quickstart_examples()
    print()
    run_mixed_request()
    print()
    run_sanity_questions()
    print()
    run_determinism()
    print()
    run_error_handling()
    print()
    run_models_endpoint()

    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f"\n== {len(results) - n_fail}/{len(results)} checks passed ==")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
