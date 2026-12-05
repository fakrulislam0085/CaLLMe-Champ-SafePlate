r"""SafePlate - step 2: check the plate against the therapist's list before the meal.

A vision-language model only NAMES the foods and their texture:
  - Gemma 3 4B in Ollama (default on Ayse's laptop), or
  - qwen3-vl-4b-instruct in LM Studio (OpenAI-compatible API; graft from Arif's LabelGuard).
Plain code decides, using the therapist's list below. Same JSON contract, same rules, for both.
Qwen 2.5 3B (LM Studio) only turns the decision into a kind sentence.

Never crashes on a model problem (pattern from Arif's LabelGuard reader.py): server down, timeout,
broken / empty / cut-off JSON -> a "can't check this plate" result, never an exception and never a guess.

Settings (environment variables, all optional; the defaults work on any laptop with LM Studio on 1234):
  SAFEPLATE_VLM            auto | ollama | lmstudio   (auto: Ollama if it is running with the model, else LM Studio)
  SAFEPLATE_OLLAMA_URL     http://127.0.0.1:11434
  SAFEPLATE_OLLAMA_MODEL   gemma3:4b
  SAFEPLATE_LM_URL         http://127.0.0.1:1234/v1   (Ayse's laptop: http://127.0.0.1:1235/v1)
  SAFEPLATE_LM_VLM         qwen3-vl-4b-instruct       (vision model in LM Studio)
  SAFEPLATE_LLM            qwen2.5-3b-instruct        (sentence writer in LM Studio)
  SAFEPLATE_IMG_SIDE       896    (long side of the photo sent to the model, in px)
  SAFEPLATE_VLM_TIMEOUT    180    (seconds)
  SAFEPLATE_LLM_TIMEOUT    30     (seconds)
Always 127.0.0.1, never localhost: name lookup costs ~2 s on Windows.

Self-test of the rules and of every model failure, no server needed:
  python plate.py --selftest
Try on a photo:
  python plate.py path\to\plate.jpg
"""
import base64
import io
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request

OLLAMA_URL = os.environ.get("SAFEPLATE_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("SAFEPLATE_OLLAMA_MODEL", "gemma3:4b")
LM_URL = os.environ.get("SAFEPLATE_LM_URL", "http://127.0.0.1:1234/v1").rstrip("/")
LM_VLM = os.environ.get("SAFEPLATE_LM_VLM", "qwen3-vl-4b-instruct")
LLM = os.environ.get("SAFEPLATE_LLM", "qwen2.5-3b-instruct")
VLM_CHOICE = os.environ.get("SAFEPLATE_VLM", "auto").strip().lower()
IMG_SIDE = int(os.environ.get("SAFEPLATE_IMG_SIDE", "896"))
VLM_TIMEOUT = float(os.environ.get("SAFEPLATE_VLM_TIMEOUT", "180"))
LLM_TIMEOUT = float(os.environ.get("SAFEPLATE_LLM_TIMEOUT", "30"))

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # no system proxy for a local call

# --- the therapist's list (example for a "soft & bite-sized" diet; a real therapist edits this) ---
# keyword in the food name -> (why it is risky, what to have instead)
AVOID = {
    "nut": ("hard pieces, easy to choke on", "smooth nut butter"),
    "peanut": ("hard pieces, easy to choke on", "smooth peanut butter"),
    "almond": ("hard pieces, easy to choke on", "smooth almond butter"),
    "cracker": ("dry and crumbly", "soft bread without crust"),
    "crisp": ("dry and crunchy", "mashed potato"),
    "chip": ("dry and crunchy", "mashed potato"),
    "fries": ("dry and crunchy", "mashed potato"),
    "toast": ("dry and crunchy", "soft bread without crust"),
    "popcorn": ("dry pieces that scatter in the mouth", "a soft dessert"),
    "rice": ("loose grains are hard to control", "risotto or rice pudding"),
    "cereal": ("mixed solid and thin liquid", "porridge"),
    "carrot": ("hard when raw", "cooked soft carrot"),
    "celery": ("stringy", "cooked soft vegetables"),
    "steak": ("tough to chew", "minced meat in sauce"),
    "candy": ("hard, can block the airway", "a soft dessert"),
}
# Only these textures can ever give OK. Everything else (firm, liquid, unknown, missing, a word
# the model invented) gives "Ask first": thin liquids are a classic dysphagia risk.
SAFE_TEXTURES = {"soft"}
RISKY_TEXTURES = {"hard", "crunchy", "dry", "stringy"}
TEXTURES = ["soft", "firm", "hard", "crunchy", "dry", "stringy", "liquid"]

READ_PROMPT = (
    "List only the FOOD and DRINKS you can see on this plate or table, one entry per different food. "
    "Name what you actually see (e.g. \"penne pasta\", \"chicken pieces\"), do not guess the dish name. "
    "Ignore everything that is not eaten or drunk (paper, phones, cutlery, furniture). "
    'Answer only JSON: {"foods": [{"name": "...", "texture": "...", "pieces_in_thin_liquid": false, "sure": true}]}. '
    "texture: one of soft, firm, hard, crunchy, dry, stringy, liquid. A creamy sauce does not make food hard. "
    "pieces_in_thin_liquid: true only for solid pieces floating in a thin liquid, like cereal in milk "
    "or a soup with chunks. "
    "sure: false if you cannot clearly see what the food is or its texture. "
    "If there is no food, answer {\"foods\": []}."
)
_SCHEMA = {   # LM Studio: structured output, same contract as the Gemma prompt
    "type": "object",
    "properties": {"foods": {"type": "array", "items": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "texture": {"type": "string", "enum": TEXTURES},
                       "pieces_in_thin_liquid": {"type": "boolean"}, "sure": {"type": "boolean"}},
        "required": ["name", "texture", "pieces_in_thin_liquid", "sure"], "additionalProperties": False}}},
    "required": ["foods"], "additionalProperties": False,
}

CANT_CHECK = "Can't check this plate: retake the photo, or check the model is running."


class ModelProblem(Exception):
    """Anything wrong with the model's answer. Becomes a 'can't check' result, never a guess."""


def _post(url, body, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", "replace")
    try:
        return json.loads(raw)
    except ValueError:
        raise ModelProblem("the model server sent an answer that is not JSON")


def _describe(exc, url, timeout):
    if isinstance(exc, ModelProblem):
        return str(exc)
    if isinstance(exc, urllib.error.HTTPError):
        return f"the model server answered HTTP {exc.code}"
    if isinstance(exc, (socket.timeout, TimeoutError)) or "timed out" in str(exc):
        return f"the model did not answer within {timeout:.0f} s"
    if isinstance(exc, urllib.error.URLError):
        return f"cannot reach the model server at {url} ({exc.reason})"
    return f"{type(exc).__name__}: {exc}"


_backend_cache = {}


def pick_backend(choice=None):
    """ollama / lmstudio. auto = Ollama if it is reachable and has the model, else LM Studio."""
    choice = (choice or VLM_CHOICE).lower()
    if choice in ("ollama", "lmstudio"):
        return choice
    if "auto" not in _backend_cache:
        try:
            tags = _post_get(OLLAMA_URL + "/api/tags", 2)
            names = [m.get("name", "") for m in tags.get("models", [])]
            ok = any(n == OLLAMA_MODEL or n.startswith(OLLAMA_MODEL + ":") for n in names)
        except Exception:
            ok = False
        _backend_cache["auto"] = "ollama" if ok else "lmstudio"
    return _backend_cache["auto"]


def _post_get(url, timeout):
    with _OPENER.open(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def encode_image(img, max_side):
    """Path, PIL image or numpy array -> (base64 JPEG, (w, h)), long side <= max_side, never upscaled."""
    from PIL import Image, ImageOps   # only here, so the rule self-test needs nothing
    im = img if isinstance(img, Image.Image) else (
        Image.open(img) if isinstance(img, (str, os.PathLike)) else Image.fromarray(img))
    try:
        im = ImageOps.exif_transpose(im)   # phone photos: respect rotation
    except Exception:
        pass
    im = im.convert("RGB")
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii"), im.size


_last_ollama = {}


def _ask_ollama(b64, timeout):
    r = _post(OLLAMA_URL + "/api/chat", {
        "model": OLLAMA_MODEL, "stream": False, "format": "json", "options": {"temperature": 0},
        "keep_alive": os.environ.get("SAFEPLATE_OLLAMA_KEEP_ALIVE", "30m"),   # stay warm between plates
        "messages": [{"role": "user", "content": READ_PROMPT, "images": [b64]}]}, timeout)
    content = ((r.get("message") or {}).get("content")) or ""
    cut = r.get("done_reason") == "length"
    _last_ollama["load_seconds"] = round((r.get("load_duration") or 0) / 1e9, 2)   # model loading, inside the total
    return content, int(r.get("prompt_eval_count") or 0), int(r.get("eval_count") or 0), cut


def _ask_lmstudio(b64, timeout):
    r = _post(LM_URL + "/chat/completions", {
        "model": LM_VLM, "temperature": 0, "max_tokens": 600, "stream": False,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": READ_PROMPT},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}]}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "plate", "strict": True, "schema": _SCHEMA}}}, timeout)
    choice = (r.get("choices") or [{}])[0]
    content = ((choice.get("message") or {}).get("content")) or ""
    u = r.get("usage") or {}
    return (content, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0),
            choice.get("finish_reason") == "length")


def parse_foods(content, cut=False):
    """The model's text -> list of foods. Raises ModelProblem on anything broken: never guess."""
    if cut:
        raise ModelProblem("the model's answer was cut off (a food could be missing)")
    if not content or not content.strip():
        raise ModelProblem("the model gave an empty answer")
    try:
        data = json.loads(content)
    except ValueError:
        raise ModelProblem("the model's answer is not valid JSON")
    if not isinstance(data, dict) or not isinstance(data.get("foods"), list):
        raise ModelProblem("the model's answer has no food list")
    if len(content) > 6000 or len(data["foods"]) > 12:
        raise ModelProblem("the model's answer is unexpectedly long")
    foods = []
    for x in data["foods"]:
        if not isinstance(x, dict):
            raise ModelProblem("the model's food list is malformed")
        if not str(x.get("name") or "").strip():
            continue
        foods.append({"name": re.sub(r"[\x00-\x1f\x7f]+", " ", str(x["name"])).lower().strip()[:60],
                      "texture": str(x.get("texture") or "").lower().strip(),
                      "mixed": x.get("pieces_in_thin_liquid") is True,
                      "sure": x.get("sure") is not False})
    return foods


def read_plate(img, backend=None, max_side=None, timeout=None):
    """The VLM names the foods. Never raises. Returns a dict:
    foods, error (None or text), seconds, prompt_tokens, completion_tokens, model, backend, max_side."""
    backend = pick_backend(backend)
    max_side = int(max_side or IMG_SIDE)
    timeout = float(timeout or VLM_TIMEOUT)
    url = OLLAMA_URL if backend == "ollama" else LM_URL
    out = {"foods": [], "error": None, "seconds": 0.0, "prompt_tokens": 0, "completion_tokens": 0,
           "backend": backend, "model": OLLAMA_MODEL if backend == "ollama" else LM_VLM,
           "max_side": max_side, "image_size": None}
    t = time.perf_counter()
    try:
        b64, size = encode_image(img, max_side)
        out["image_size"] = list(size)
    except Exception as e:
        out["error"] = f"cannot open the photo ({type(e).__name__})"
        return out
    try:
        ask = _ask_ollama if backend == "ollama" else _ask_lmstudio
        content, out["prompt_tokens"], out["completion_tokens"], cut = ask(b64, timeout)
        if backend == "ollama" and "load_seconds" in _last_ollama:
            out["load_seconds"] = _last_ollama.pop("load_seconds")
        out["foods"] = parse_foods(content, cut)
    except Exception as e:   # server down, timeout, HTTP error, broken JSON: say so, never guess
        out["error"] = _describe(e, url, timeout)
    out["seconds"] = round(time.perf_counter() - t, 2)
    return out


def decide(foods):
    """The rules. Returns rows (food, verdict, reason, instead). verdict: AVOID / CHECK / OK.
    OK only for a known soft texture the model was sure about; anything else is at least CHECK."""
    rows = []
    for f in foods:
        name, texture = f["name"], (f.get("texture") or "").strip().lower()
        # match at the start of a word: "nuts" and "peanut" yes, "donut" no
        hit = next((k for k in AVOID if re.search(rf"\b{k}", name)), None)
        if hit:
            why, instead = AVOID[hit]
            rows.append((name, "AVOID", why, instead))
        elif f.get("mixed"):   # thin liquid + solid pieces: a known swallowing risk
            rows.append((name, "AVOID", "solid pieces in thin liquid", "a smooth soup or thickened liquid"))
        elif texture in RISKY_TEXTURES:
            rows.append((name, "CHECK", f"looks {texture}, not on the therapist's list", "ask your therapist"))
        elif texture == "liquid":
            rows.append((name, "CHECK", "a drink or thin liquid: check how thick your therapist allows",
                         "ask your therapist"))
        elif texture == "firm":
            rows.append((name, "CHECK", "looks firm, may need chewing", "ask your therapist"))
        elif texture not in SAFE_TEXTURES:
            rows.append((name, "CHECK", f"texture not recognised ({texture or 'none given'})", "ask your therapist"))
        elif not f.get("sure", True):
            rows.append((name, "CHECK", "the model was not sure what this is", "ask your therapist"))
        else:
            rows.append((name, "OK", f"looks {texture}", ""))
    return rows


LLM_SENTENCE = os.environ.get("SAFEPLATE_LLM_SENTENCE", "0") == "1"   # off: the sentence is built by code, no model call


def plain_text(rows):
    """Deterministic sentence built only from the decision rows and the care-plan list."""
    parts = []
    for n, v, why, alt in rows:
        if v == "AVOID":
            parts.append(f"{n}: matches a care-plan flag ({why})" + (f"; the plan lists instead: {alt}" if alt else ""))
        elif v == "CHECK":
            parts.append(f"{n}: please check it against your care plan ({why})")
    return "Careful: " + "; ".join(parts)


def explain(rows):
    """Text for the user. Built by code from the validated rows. A language model rewrites it only if
    SAFEPLATE_LLM_SENTENCE=1 (off by default: one model call less, and no model-written advice)."""
    if not rows:
        return "No food found. This does not mean the plate is empty. Take the photo again, closer to the plate.", 0.0
    risky = [r for r in rows if r[1] != "OK"]
    if not risky:   # nothing flagged
        return ("No item matches the care-plan avoid list. This is only what the model saw in a photo: "
                "please still check each item yourself."), 0.0
    plain = plain_text(risky)
    if not LLM_SENTENCE:
        return plain, 0.0
    facts = "; ".join(f"{n}: AVOID, {why}, instead: {alt}" if v == "AVOID" else
                      f"{n}: ASK FIRST, {why}" for n, v, why, alt in risky)
    t = time.perf_counter()
    try:
        r = _post(LM_URL + "/chat/completions", {"model": LLM, "temperature": 0.3, "max_tokens": 80, "messages": [
            {"role": "system", "content": "You talk to a person with swallowing difficulties before a meal. "
             "Rewrite the facts as 1-2 short, kind sentences. Say ONLY what is in the facts: "
             "which food to leave and what to have instead. For ASK FIRST, say to ask the therapist before eating it; "
             "do not say to avoid it. Never add tips, foods, numbers or advice of your own."},
            {"role": "user", "content": "crackers: AVOID, dry and crumbly, instead: soft bread without crust"},
            {"role": "assistant", "content": "Please leave the crackers today, they are dry and crumbly. "
             "Soft bread without crust is a safer choice."},
            {"role": "user", "content": facts}]}, LLM_TIMEOUT)
        text = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        return (text.strip() or plain), time.perf_counter() - t
    except Exception:   # LM Studio off or broken: the decision is still shown by code
        return plain, time.perf_counter() - t


def check(img, backend=None, max_side=None):
    """Whole plate check, never raises: read -> decide -> explain. Returns a dict for the UI."""
    res = read_plate(img, backend, max_side)
    if res["error"]:
        res.update(rows=[], text=CANT_CHECK, llm_seconds=0.0)
        return res
    res["rows"] = decide(res["foods"])
    res["text"], res["llm_seconds"] = explain(res["rows"])
    return res


def stats_line(res):
    """'X s · N tokens in / M out · model · on this laptop'"""
    return (f"{res['seconds']:.1f} s · {res['prompt_tokens']} tokens in / {res['completion_tokens']} out · "
            f"{res['model']} ({res['backend']}, {res['max_side']} px) · on this laptop")


def selftest():
    n = 0
    def ok(cond, msg=""):
        nonlocal n
        assert cond, msg
        n += 1
    rows = decide([{"name": "crackers", "texture": "dry"}, {"name": "tomato soup", "texture": "liquid"},
                   {"name": "apple", "texture": "hard"}, {"name": "mashed potato", "texture": "soft"}])
    ok([r[1] for r in rows] == ["AVOID", "CHECK", "CHECK", "OK"], rows)   # liquid is never OK
    ok(rows[0][3] == "soft bread without crust")
    ok(decide([]) == [])
    ok(decide([{"name": "donut", "texture": "soft"}])[0][1] == "OK")       # "nut" inside a word: no match
    ok(decide([{"name": "mixed nuts", "texture": "hard"}])[0][1] == "AVOID")
    ok(decide([{"name": "penne pasta", "texture": "soft"}])[0][1] == "OK")
    ok(decide([{"name": "vegetable soup", "texture": "liquid", "mixed": True}])[0][1] == "AVOID")
    # safety fix: liquid, firm, unknown, missing, invented or unsure -> never OK, always Ask first
    for tex in ["liquid", "firm", "", "unknown", "chewy", "Liquid ", None]:
        ok(decide([{"name": "glass of water", "texture": tex}])[0][1] == "CHECK", tex)
    ok(decide([{"name": "pasta", "texture": "soft", "sure": False}])[0][1] == "CHECK")
    ok(decide([{"name": "pasta"}])[0][1] == "CHECK")                       # no texture key at all
    for tex in SAFE_TEXTURES:
        ok(decide([{"name": "yoghurt", "texture": tex}])[0][1] == "OK", tex)
    ok(all(r[1] != "OK" for r in decide([{"name": "x", "texture": t} for t in TEXTURES if t != "soft"])))

    # parse: the model's answer is checked, never guessed
    ok(parse_foods('{"foods": [{"name": "Rice", "texture": "soft", "pieces_in_thin_liquid": false, "sure": true}]}')
       == [{"name": "rice", "texture": "soft", "mixed": False, "sure": True}])
    ok(parse_foods('{"foods": []}') == [])
    for bad, cut in [("", False), ("   ", False), ('{"foods": [{"name": "ri', False), ("[1, 2]", False),
                     ('{"food": []}', False), ('{"foods": "rice"}', False), ('{"foods": ["rice"]}', False),
                     ('{"foods": []}', True)]:
        try:
            parse_foods(bad, cut)
            ok(False, f"should fail: {bad!r} cut={cut}")
        except ModelProblem:
            ok(True)

    # every model failure -> a 'can't check' result, no exception, no server needed
    from PIL import Image
    img = Image.new("RGB", (1600, 1200), (200, 180, 150))
    global _post
    real_post = _post
    def fake(result):
        def f(url, body, timeout):
            if isinstance(result, Exception):
                raise result
            return result
        return f
    good_lm = {"choices": [{"message": {"content": '{"foods": [{"name": "mashed potato", "texture": "soft", '
                                                   '"pieces_in_thin_liquid": false, "sure": true}]}'},
                            "finish_reason": "stop"}], "usage": {"prompt_tokens": 300, "completion_tokens": 40}}
    cases = [
        ("server down", urllib.error.URLError(ConnectionRefusedError(10061, "refused")), "cannot reach"),
        ("timeout", socket.timeout("timed out"), "did not answer"),
        ("timeout2", urllib.error.URLError(socket.timeout("timed out")), "did not answer"),
        ("http 500", urllib.error.HTTPError("u", 500, "err", {}, None), "HTTP 500"),
        ("not json body", ModelProblem("the model server sent an answer that is not JSON"), "not JSON"),
        ("broken json", {"choices": [{"message": {"content": '{"foods": [{"na'}, "finish_reason": "stop"}]}, "not valid"),
        ("empty", {"choices": [{"message": {"content": ""}}]}, "empty"),
        ("no choices", {}, "empty"),
        ("truncated", {"choices": [{"message": {"content": '{"foods": []}'}, "finish_reason": "length"}]}, "cut off"),
    ]
    try:
        for name, result, words in cases:
            _post = fake(result)
            for backend in ("lmstudio", "ollama"):
                if backend == "ollama" and isinstance(result, dict):
                    # same failure in Ollama's answer shape
                    c = (result.get("choices") or [{}])[0]
                    result_o = {"message": c.get("message") or {},
                                "done_reason": "length" if c.get("finish_reason") == "length" else "stop"}
                    _post = fake(result_o)
                res = check(img, backend=backend)
                ok(res["error"] and words in res["error"], (name, backend, res["error"]))
                ok(res["text"] == CANT_CHECK and res["rows"] == [], (name, backend))
                _post = fake(result)
        _post = fake(good_lm)
        res = read_plate(img, backend="lmstudio", max_side=448)
        ok(res["error"] is None and res["foods"][0]["name"] == "mashed potato", res)
        ok((res["prompt_tokens"], res["completion_tokens"]) == (300, 40))
        ok(res["image_size"] == [448, 336], res["image_size"])          # downscaled, aspect kept
        _post = fake({"message": {"content": '{"foods": [{"name": "tea", "texture": "liquid"}]}'},
                      "done_reason": "stop", "prompt_eval_count": 280, "eval_count": 25})
        res = check(img, backend="ollama")
        ok(res["rows"][0][1] == "CHECK" and res["prompt_tokens"] == 280, res)
        ok("tokens in" in stats_line(res))
        res = read_plate(os.path.join(os.path.dirname(__file__) or ".", "no_such_photo.jpg"), backend="lmstudio")
        ok(res["error"] and "cannot open" in res["error"])
        _post = fake(urllib.error.URLError("refused"))                     # LLM down: plain text, no crash
        text, _ = explain([("tea", "CHECK", "a drink", "ask your therapist")])
        ok(text.startswith("Careful:"))
    finally:
        _post = real_post
    print(f"plate selftest OK ({n} checks)")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        res = check(sys.argv[1])
        print(res["error"] or res["foods"])
        for row in res["rows"]:
            print(row)
        print(res["text"])
        print(stats_line(res))
