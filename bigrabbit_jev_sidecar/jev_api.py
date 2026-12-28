"""jev-compatible sidecar service on top of BigRabbit (Qwen4).

An existing agent talks to this service EXACTLY as it talks to TypeSafe's Jev
server: same wire format for POST /v1/systemone (and GET /v1/models). The only
change on the agent side is the base URL.

Wire-format source of truth: openapi.json in this directory (TypeSafe OpenAPI
spec, v0.2.0). Field names / required-ness / error shapes below follow it:

  Request  SystemOneRequest   (state, questions required; model optional)
  Response SystemOneResponse  (model, answers, usage required)
  400      HTTPBadRequestError  {"detail": <string|object>}
  422      HTTPValidationError  {"detail": [{loc, msg, type, ...}]}

Decisions are computed by single-reader logit readout against BigRabbit's
POST /v1/score (see readout.py). The sidecar never loads the model and never
modifies/restarts BigRabbit — it is read-only against http://127.0.0.1:1919.

Run:
    .venv/bin/uvicorn jev_api:app --host 0.0.0.0 --port 1920
"""
import json
import os
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import readout
from readout import ReadoutError

app = FastAPI(title="jev-compatible sidecar (BigRabbit/Qwen4)", version="0.1.0")

MODEL_NAME = os.environ.get("JEV_MODEL_NAME", "qwen4")

# Token map is resolved once at startup from the GGUF BigRabbit serves.
TOKEN_MAP = readout.build_token_map(readout.load_vocab()[0])


def _err400(detail: str) -> JSONResponse:
    """HTTPBadRequestError per the spec: {"detail": <string>}."""
    return JSONResponse(status_code=400, content={"detail": detail})


def _err422(loc, msg: str, type_: str = "value_error", input_=None) -> JSONResponse:
    """HTTPValidationError per the spec: {"detail": [{loc, msg, type, ...}]}."""
    item = {"loc": ["body"] + list(loc), "msg": msg, "type": type_}
    if input_ is not None:
        item["input"] = input_
    return JSONResponse(status_code=422, content={"detail": [item]})


def _stringify_kind_ok(v) -> bool:
    return isinstance(v, (str, dict, list))


def _validate_request(body):
    """Hand-rolled validation mirroring the OpenAPI schemas.

    Returns (value, error_response). Schema violations -> 422 (spec's
    HTTPValidationError shape). Application-level MVP limits -> 400 (spec's
    HTTPBadRequestError shape).
    """
    if not isinstance(body, dict):
        return None, _err422([], "Input should be a valid object", "dict_type", body)

    # --- state: required; string | object | array -------------------------
    if "state" not in body:
        return None, _err422(["state"], "Field required", "missing")
    state = body["state"]
    if not _stringify_kind_ok(state):
        return None, _err422(["state"],
                             "Input should be a valid string, object, or array",
                             "string_type", state)

    # --- questions: required; object; minProperties 1 -----------------------
    if "questions" not in body:
        return None, _err422(["questions"], "Field required", "missing")
    questions = body["questions"]
    if not isinstance(questions, dict):
        return None, _err422(["questions"], "Input should be a valid object",
                             "dict_type", questions)
    if len(questions) < 1:
        return None, _err422(["questions"], "Too few properties", "too_few", questions)

    # --- model: optional string ---------------------------------------------
    model = body.get("model")
    if model is not None and not isinstance(model, str):
        return None, _err422(["model"], "Input should be a valid string",
                             "string_type", model)

    # --- assets: out of MVP scope (images need a vision model) --------------
    if "assets" in body and body["assets"] is not None:
        return None, _err400(
            "Image assets are out of scope for this MVP sidecar: it serves a "
            "text-only readout of BigRabbit's Qwen4 and does not process images.")

    for qname, q in questions.items():
        if not isinstance(qname, str) or not qname:
            return None, _err422(["questions"], "Question names must be non-empty strings",
                                 "string_type", qname)
        if not isinstance(q, dict):
            return None, _err422(["questions", qname], "Input should be a valid object",
                                 "dict_type", q)
        qtype = q.get("type")
        if qtype is None:
            return None, _err422(["questions", qname, "type"], "Field required", "missing")
        if qtype not in ("noul", "choice", "score", "box"):
            return None, _err422(["questions", qname, "type"],
                                 f"Input should be 'noul', 'choice', 'score' or 'box'",
                                 "literal_value", qtype)

        # instructions: optional; string | object | array | null
        instr = q.get("instructions")
        if instr is not None and not _stringify_kind_ok(instr):
            return None, _err422(["questions", qname, "instructions"],
                                 "Input should be a valid string, object, or array",
                                 "string_type", instr)

        if qtype == "box":
            # Deferred: box needs vision + a bbox readout mechanism.
            return None, _err400(
                f"Question {qname!r}: box questions are not supported by this "
                "sidecar (MVP). Box answering requires vision and a bbox "
                "mechanism that a text logit readout cannot provide. Use "
                "choice, score, or noul questions instead.")

        if qtype == "choice":
            crit = q.get("criteria")
            if crit is None:
                return None, _err422(["questions", qname, "criteria"],
                                     "Field required", "missing")
            if not isinstance(crit, dict):
                return None, _err422(["questions", qname, "criteria"],
                                     "Input should be a valid object", "dict_type", crit)
            if len(crit) < 1:
                return None, _err422(["questions", qname, "criteria"],
                                     "Too few properties", "too_few", crit)
            if len(crit) > 255:
                return None, _err422(["questions", qname, "criteria"],
                                     "Too many properties", "too_many", len(crit))
            for label, desc in crit.items():
                if desc is not None and not _stringify_kind_ok(desc):
                    return None, _err422(
                        ["questions", qname, "criteria", label],
                        "Input should be a valid string, object, or array",
                        "string_type", desc)
            if len(crit) > 26:
                # MVP limitation: letter labels A-Z. (jev allows <=255.)
                return None, _err400(
                    f"Question {qname!r}: choice cardinality {len(crit)} exceeds "
                    "the MVP limit of 26 options (letter labels A-Z). jev allows "
                    "up to 255; this sidecar does not yet label options beyond Z.")

        elif qtype == "score":
            crit = q.get("criteria")
            if crit is None:
                return None, _err422(["questions", qname, "criteria"],
                                     "Field required", "missing")
            if not isinstance(crit, list):
                return None, _err422(["questions", qname, "criteria"],
                                     "Input should be a valid array", "list_type", crit)
            if len(crit) < 1:
                return None, _err422(["questions", qname, "criteria"],
                                     "Too few items", "too_few", crit)
            if len(crit) > 10:
                return None, _err422(["questions", qname, "criteria"],
                                     "Too many items", "too_many", len(crit))
            for i, item in enumerate(crit):
                # score criteria items: string | object | array (null NOT allowed)
                if not _stringify_kind_ok(item):
                    return None, _err422(["questions", qname, "criteria", i],
                                         "Input should be a valid string, object, or array",
                                         "string_type", item)

        elif qtype == "noul":
            crit = q.get("criteria")
            if crit is not None:
                if not isinstance(crit, dict):
                    return None, _err422(["questions", qname, "criteria"],
                                         "Input should be a valid object or null",
                                         "dict_type", crit)
                for key in ("true", "false"):
                    v = crit.get(key)
                    if v is not None and not _stringify_kind_ok(v):
                        return None, _err422(
                            ["questions", qname, "criteria", key],
                            "Input should be a valid string, object, or array",
                            "string_type", v)

    value = {"state": state, "questions": questions, "model": model}
    return value, None


@app.post("/v1/systemone")
async def systemone(request: Request):
    # Optional query param `model`: if supplied in both query and body, the
    # values must match exactly (spec).
    query_model = request.query_params.get("model")

    try:
        body = await request.json()
    except Exception:
        return _err422([], "Invalid JSON body", "json_invalid")

    value, err = _validate_request(body)
    if err is not None:
        return err

    if query_model is not None and value["model"] is not None \
            and query_model != value["model"]:
        return _err400("Query parameter 'model' does not match the request body "
                       f"model ({query_model!r} != {value['model']!r}); values "
                       "supplied in both places must match exactly.")

    try:
        answers, input_tokens = readout.compute_answers(
            value["state"], value["questions"], TOKEN_MAP, readout.score_tokens)
    except ReadoutError as e:
        # The spec defines only 200/400/422 for this endpoint; an upstream
        # (BigRabbit) failure is neither. 502 with a string detail is the
        # honest mapping — documented deviation.
        return JSONResponse(status_code=502, content={"detail": str(e)})

    resp = {
        "model": value["model"] if value["model"] is not None else MODEL_NAME,
        "answers": answers,
        "usage": {
            # Real prompt tokens consumed from BigRabbit across all readouts.
            "input_tokens": input_tokens,
            # This sidecar performs NO generation (single-token logit readout
            # only), so zero output tokens are produced. Documented honestly
            # rather than inventing a number.
            "output_tokens": 0,
        },
    }
    return JSONResponse(status_code=200, content=resp)


@app.get("/v1/models")
async def models():
    """Compatibility endpoint (low priority per task). ModelMetadata requires
    name, description, release_date (YYYY-MM-DD). release_date is the mtime of
    the GGUF file BigRabbit serves — an honest proxy, documented in README."""
    release_date = "unknown"
    try:
        release_date = datetime.fromtimestamp(
            os.path.getmtime(readout.GGUF_PATH), tz=timezone.utc).strftime("%Y-%m-%d")
    except OSError:
        pass
    return JSONResponse(status_code=200, content={"models": [{
        "name": MODEL_NAME,
        "description": ("Qwen4-35B-A3B served by BigRabbit behind a jev-compatible "
                        "sidecar; answers via single-reader logit readout "
                        "(uncalibrated)."),
        "release_date": release_date,
    }]})


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_NAME, "bigrabbit": readout.BIGRABBIT_URL}
