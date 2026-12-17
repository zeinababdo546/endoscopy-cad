"""
RAG report module for the GI CAD prototype (Gemini only).
Input : the `result` dict produced by analyze() in app.py.
Output: report text (markdown) + styled HTML report + mode (llm / template) + verification numbers.

Environment variables:
    GEMINI_API_KEY   your key. If missing, the fixed template is used (no LLM).
    GEMINI_MODEL     default "gemini-2.5-flash" (check the current model name in Google AI Studio)
"""
import base64
import html as _html
import io
import json
import os
import re
from datetime import date
from pathlib import Path


def _find(name):
    for base in [Path("."), Path("/kaggle/working"), Path("/kaggle/input")]:
        if base.exists():
            hits = list(base.rglob(name))
            if hits:
                return hits[0]
    raise FileNotFoundError(name)


KB = json.load(open(_find("knowledge_base.json"), encoding="utf-8"))
G = KB["global"]

# ------------------------------------------------------------------ prompt
SYSTEM_PROMPT = """You are a medical report writer for a computer-aided diagnosis (CAD) research prototype that analyses gastrointestinal endoscopy images.

TASK
Write a complete, professional medical report in English, in fluent clinical prose, using ONLY two sources given in the user message: (1) FACTS (JSON produced by the system) and (2) KNOWLEDGE (the reference text for the predicted class). Your job is to organise and phrase these sources. You must not add medical knowledge of your own.

STRICT RULES
1. Copy every number, percentage, class name and location exactly as written in FACTS. Never round, convert, estimate or invent numbers. Do not compute anything.
2. Every medical statement (what is seen, what it suggests, limitations, recommendations) must be supported by KNOWLEDGE. If KNOWLEDGE does not say it, do not write it.
3. Do not state anything more strongly than KNOWLEDGE does. Use wording such as "suggests" or "is consistent with". Never write that the patient "has" a disease. This is an automated analysis of one image, not a diagnosis.
4. Do not mention any disease, test, procedure, treatment, severity, anatomical site, size, histology result or prognosis that is not in KNOWLEDGE or FACTS.
5. Do not invent patient details (name, age, sex, symptoms, history). Write "Not provided" for Clinical Information.
6. Mention segmentation only if FACTS has a non-null "segmentation" entry. Area is a percentage of the image, never a physical size.
7. Formal, neutral clinical tone. No emojis, no first person, no marketing language.
8. Recommendations: use only the recommendations in KNOWLEDGE, rephrased naturally, as a numbered list.
9. Do not write a references section.
10. End with the disclaimer, copied exactly.

REPORT STRUCTURE (use exactly these headings, in this order)
## Report Header
## Clinical Information
## Technique
## Findings
## Impression
## Recommendations
## Limitations
## Disclaimer

SECTION GUIDE
Report Header: image ID, report date, report type "AI-assisted endoscopy image analysis".
Clinical Information: "Not provided".
Technique: copy the technique statement.
Findings: one or two paragraphs: predicted class and confidence, the other top predictions with their probabilities, the description from KNOWLEDGE, then segmentation details if present.
Impression: two or three sentences based on "meaning" in KNOWLEDGE.
Recommendations: numbered list.
Limitations: the limitations from KNOWLEDGE plus the image-level statement.
Disclaimer: exact text.

Output the report only, with no preface and no closing remarks."""

USER_TEMPLATE = """FACTS (JSON):
{facts}

KNOWLEDGE:
{knowledge}

TECHNIQUE STATEMENT: {technique}
IMAGE-LEVEL STATEMENT: {image_level}
DISCLAIMER (copy exactly): {disclaimer}

Write the report now."""


# ------------------------------------------------------------------ facts / retrieval
def build_facts(result, image_id="Not provided"):
    entry = KB["classes"][result["class"]]
    probs = sorted(result["probabilities"].items(), key=lambda kv: -kv[1])
    others = [{"class": KB["classes"][k]["name"], "probability": f"{p * 100:.1f}%"}
              for k, p in probs if k != result["class"]][:2]
    facts = {
        "image_id": image_id,
        "report_date": date.today().isoformat(),
        "predicted_class": entry["name"],
        "confidence": f"{result['confidence'] * 100:.1f}%",
        "other_top_predictions": others,
        "segmentation": None,
    }
    if result.get("segmentation_run") and "polyps" in result:
        p = result["polyps"]
        facts["segmentation"] = {
            "regions_detected": p["count"],
            "area_percent_of_image": f"{p['area_percent']}%",
            "locations_in_image": p["locations_in_image"],
        }
    return facts


def retrieve(class_code):
    e = dict(KB["classes"][class_code])
    e.pop("sources", None)
    return e


# ------------------------------------------------------------------ LLM backends
def _gemini(system, user):
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), contents=user,
        config={"system_instruction": system, "temperature": 0})
    return resp.text.strip()


def call_llm(facts, knowledge, backend):
    user = USER_TEMPLATE.format(
        facts=json.dumps(facts, indent=2, ensure_ascii=False),
        knowledge=json.dumps(knowledge, indent=2, ensure_ascii=False),
        technique=G["technique_statement"], image_level=G["image_level_statement"],
        disclaimer=G["disclaimer"])
    return _gemini(SYSTEM_PROMPT, user)


# ------------------------------------------------------------------ verification
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
RISK_TERMS = [
    "cancer", "carcinoma", "malignan", "metasta", "adenoma", "dysplasia", "barrett", "crohn",
    "ulcerative colitis", "esophagitis", "gerd", "reflux", "helicobacter", "stage", "grade",
    "chemotherapy", "radiotherapy", "surgery", "surgical", "prognos", "survival", "biops",
    "histolog", "hyperplastic", "sigmoid", "rectum", "rectal", "duoden", "bleeding", "hemorrhage",
    "anemia", "mm", "cm", "centimet", "millimet", "antibiotic", "steroid", "mesalazine", "pain",
]
STOP = set("this that with from were have been which their there about into also than then them these those "
           "such only used when where while does done being other based image report".split())
BOILERPLATE = ("report header clinical information technique findings impression recommendations limitations "
               "disclaimer not provided ai-assisted endoscopy image analysis predicted class confidence other "
               "predictions probability segmentation regions area percent location")


def _nums(text):
    return set(NUM_RE.findall(text))


def _source_text(facts, knowledge):
    return (json.dumps(facts) + json.dumps(knowledge) + json.dumps(G) + BOILERPLATE).lower()


def _allowed_numbers(facts, knowledge):
    return _nums(json.dumps(facts)) | _nums(json.dumps(knowledge)) | _nums(json.dumps(G))


def _words(s):
    return {w[:5] for w in re.findall(r"[a-z]{4,}", s.lower()) if w not in STOP}


def grounding(report, facts, knowledge, thr=0.5):
    """Share of sentences whose content words are found in the sources (lexical grounding)."""
    src = _words(_source_text(facts, knowledge))
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", report) if len(s.strip()) > 25 and not s.startswith("#")]
    weak = []
    for s in sents:
        w = _words(s)
        if w and len(w & src) / len(w) < thr:
            weak.append(s)
    score = 1 - len(weak) / len(sents) if sents else 1.0
    return score, weak, len(sents)


def verify(report, facts, knowledge, class_code):
    body = re.sub(r"^\s*\d+[.)]\s", "", report, flags=re.M)
    found = _nums(body)
    bad_numbers = sorted(n for n in found if n not in _allowed_numbers(facts, knowledge))
    src = _source_text(facts, knowledge)
    low = report.lower()
    bad_terms = sorted(t for t in RISK_TERMS if re.search(r"\b" + re.escape(t), low) and not re.search(r"\b" + re.escape(t), src))
    name_ok = KB["classes"][class_code]["name"].lower() in low
    disc_ok = G["disclaimer"] in report
    heads_ok = all(h in report for h in ["## Report Header", "## Findings", "## Impression",
                                         "## Recommendations", "## Limitations", "## Disclaimer"])
    seg_ok = facts["segmentation"] is not None or "segmentation" not in re.sub(
        r"## Technique.*?(?=##)", "", report, flags=re.S).lower()
    g_score, weak, n_sent = grounding(report, facts, knowledge)
    return {
        "passed": not bad_numbers and not bad_terms and name_ok and disc_ok and heads_ok and seg_ok,
        "numbers_checked": len(found), "unsupported_numbers": bad_numbers,
        "unsupported_terms": bad_terms, "class_name_present": name_ok,
        "disclaimer_present": disc_ok, "structure_ok": heads_ok, "segmentation_consistent": seg_ok,
        "grounding_score": round(g_score, 3), "weak_sentences": weak, "sentences": n_sent,
    }


# ------------------------------------------------------------------ fixed template (no LLM)
def references(class_code):
    return "\n".join(f"- {KB['sources'][s]}" for s in KB["classes"][class_code]["sources"])


def template_report(result, facts):
    st = result["status"]
    code = result["class"]
    e = KB["classes"][code]
    others = "\n".join(f"- {o['class']}: {o['probability']}" for o in facts["other_top_predictions"])
    head = (f"# AI-ASSISTED ENDOSCOPY IMAGE REPORT\n\n## Report Header\nImage ID: {facts['image_id']}\n"
            f"Date: {facts['report_date']}\nReport type: AI-assisted endoscopy image analysis\n\n"
            f"## Clinical Information\nNot provided\n\n## Technique\n{G['technique_statement']}\n\n")
    findings = (f"## Findings\nPredicted class: {facts['predicted_class']}\nConfidence: {facts['confidence']}\n"
                f"Other predictions:\n{others}\n")
    s = facts["segmentation"]
    if s:
        findings += (f"Segmentation: {s['regions_detected']} region(s), covering {s['area_percent_of_image']} "
                     f"of the image; location in image: {', '.join(s['locations_in_image'])}.\n")
    if st == "ok":
        recs = "\n".join(f"{i}. {r}" for i, r in enumerate(e["recommendations"], 1))
        body = (f"{findings}\n{e['description']}\n\n## Impression\n{e['meaning']}\n\n"
                f"## Recommendations\n{recs}\n\n## Limitations\n{e['limitations']} {G['image_level_statement']}\n")
    else:
        note = G["uncertain_statement"] if st == "uncertain" else G["conflict_statement"]
        recs = "\n".join(f"{i}. {r}" for i, r in enumerate(G["general_recommendations"], 1))
        body = (f"{findings}\n## Impression\n{note} ({result.get('reason', '')})\n\n"
                f"## Recommendations\n{recs}\n\n## Limitations\n{G['image_level_statement']}\n")
    return head + body + f"\n## Disclaimer\n{G['disclaimer']}\n"


# ------------------------------------------------------------------ orchestrator
def generate_report(result, image_id="Not provided", backend=None, llm_fn=None):
    backend = backend or os.getenv("LLM_BACKEND") or ("gemini" if os.getenv("GEMINI_API_KEY") else "none")
    facts = build_facts(result, image_id)
    code = result["class"]
    knowledge = retrieve(code)
    fixed = template_report(result, facts)
    out = {"facts": facts, "mode": "template", "reason": "", "verification": None}

    if result["status"] != "ok":
        out.update(reason=result["status"], report=fixed + "\n## References\n" + references(code))
        return out
    if backend == "none" and llm_fn is None:
        out.update(reason="no LLM backend", report=fixed + "\n## References\n" + references(code))
        return out
    try:
        text = llm_fn(facts, knowledge) if llm_fn else call_llm(facts, knowledge, backend)
    except Exception as ex:
        out.update(reason=f"LLM error: {ex}", report=fixed + "\n## References\n" + references(code))
        return out
    check = verify(text, facts, knowledge, code)
    out["verification"] = check
    if check["passed"]:
        out.update(mode="llm", reason="verified", report=text + "\n\n## References\n" + references(code))
    else:
        out.update(reason="LLM report failed verification", report=fixed + "\n## References\n" + references(code))
    return out


# ------------------------------------------------------------------ styled HTML report
_TYPE_STYLE = {
    "finding":         ("#b45309", "#fffbeb", "Suggestive finding"),
    "procedure":       ("#1d4ed8", "#eff6ff", "Procedure-related image"),
    "normal_landmark": ("#15803d", "#f0fdf4", "Normal anatomical landmark"),
}
_STATUS_STYLE = {
    "uncertain": ("#c2410c", "#fff7ed", "Uncertain: manual review required"),
    "conflict":  ("#b91c1c", "#fef2f2", "Models disagree: manual review required"),
}


def _md_to_html(text):
    """Tiny markdown subset: paragraphs, numbered lists, dash lists, line breaks."""
    out, buf, mode = [], [], None

    def flush():
        nonlocal buf, mode
        if buf:
            tag = "ol" if mode == "ol" else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{x}</li>" for x in buf) + f"</{tag}>")
        buf, mode = [], None

    para = []
    def flush_para():
        nonlocal para
        if para:
            out.append("<p>" + "<br>".join(para) + "</p>")
        para = []

    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            flush(); flush_para(); continue
        esc = _html.escape(line)
        m1, m2 = re.match(r"^\d+[.)]\s+(.*)", esc), re.match(r"^[-*]\s+(.*)", esc)
        if m1 or m2:
            flush_para()
            new = "ol" if m1 else "ul"
            if mode and mode != new:
                flush()
            mode = new
            buf.append((m1 or m2).group(1))
        else:
            flush()
            para.append(esc)
    flush(); flush_para()
    return "".join(out)


def _split_sections(md):
    parts = re.split(r"^##\s+", md, flags=re.M)
    sections = {}
    for p in parts[1:]:
        title, _, body = p.partition("\n")
        sections[title.strip()] = body.strip()
    return sections


def _img_b64(pil_img, max_side=420):
    im = pil_img.copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def render_html(out, result, overlay=None):
    """Build a styled medical-report card from generate_report() output."""
    facts, status = out["facts"], result["status"]
    code = result["class"]
    cls = KB["classes"][code]
    if status in _STATUS_STYLE:
        color, bg, badge = _STATUS_STYLE[status]
    else:
        color, bg, badge = _TYPE_STYLE[cls["type"]]
    conf = result["confidence"] * 100
    secs = _split_sections(out["report"])
    e = _html.escape

    seg = facts["segmentation"]
    seg_html = ""
    if seg:
        seg_html = (f'<div class="kv"><span>Segmented regions</span><b>{seg["regions_detected"]}</b></div>'
                    f'<div class="kv"><span>Area of image</span><b>{e(seg["area_percent_of_image"])}</b></div>'
                    f'<div class="kv"><span>Location</span><b>{e(", ".join(seg["locations_in_image"]))}</b></div>')
    others = "".join(f'<div class="kv"><span>{e(o["class"])}</span><b>{e(o["probability"])}</b></div>'
                     for o in facts["other_top_predictions"])
    img_html = ""
    if overlay is not None:
        img_html = f'<img class="thumb" src="data:image/jpeg;base64,{_img_b64(overlay)}" alt="analysed image">'
    gen = ("AI-generated, checked against sources" if out["mode"] == "llm" else "Standard template")

    order = ["Clinical Information", "Technique", "Findings", "Impression", "Recommendations", "Limitations"]
    cards = ""
    for name in order:
        if name in secs:
            hl = " hl" if name in ("Impression",) else ""
            cards += f'<section class="card{hl}"><h3>{e(name)}</h3>{_md_to_html(secs[name])}</section>'
    refs = out["report"].split("## References")[-1].strip() if "## References" in out["report"] else ""
    disc = secs.get("Disclaimer", G["disclaimer"]).split("## References")[0].strip()

    return f"""
<style>
.cad{{font-family:Segoe UI,Roboto,Arial,sans-serif;color:#111827;background:#fff;border:1px solid #d1d5db;border-radius:12px;overflow:hidden;max-width:900px;margin:auto}}
.cad *{{box-sizing:border-box}}
.cad .top{{background:#0f4c81;color:#fff;padding:16px 22px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}}
.cad .top h2{{margin:0;font-size:20px;color:#fff}}
.cad .top small{{opacity:.9}}
.cad .meta{{display:flex;gap:24px;flex-wrap:wrap;padding:10px 22px;background:#f1f5f9;font-size:13px;color:#334155;border-bottom:1px solid #e2e8f0}}
.cad .summary{{display:flex;gap:18px;padding:18px 22px;flex-wrap:wrap;align-items:flex-start;background:{bg};border-bottom:1px solid #e5e7eb}}
.cad .summary .main{{flex:1;min-width:260px}}
.cad .badge{{display:inline-block;background:{color};color:#fff;border-radius:999px;padding:3px 12px;font-size:12px;font-weight:600;margin-bottom:8px}}
.cad .cname{{font-size:24px;font-weight:700;color:{color};margin:2px 0 10px}}
.cad .bar{{height:10px;background:#e5e7eb;border-radius:6px;overflow:hidden;margin:4px 0 12px}}
.cad .bar i{{display:block;height:100%;width:{conf:.1f}%;background:{color}}}
.cad .kv{{display:flex;justify-content:space-between;gap:12px;font-size:13px;padding:3px 0;border-bottom:1px dashed #d1d5db;color:#374151}}
.cad .kv b{{color:#111827}}
.cad .thumb{{width:220px;max-width:100%;border-radius:8px;border:1px solid #cbd5e1}}
.cad .body{{padding:6px 22px 14px}}
.cad .card{{border-left:4px solid #0f4c81;background:#f8fafc;border-radius:6px;padding:8px 16px;margin:12px 0}}
.cad .card.hl{{border-left-color:{color};background:{bg}}}
.cad .card h3{{margin:4px 0 6px;font-size:14px;letter-spacing:.04em;text-transform:uppercase;color:#0f4c81}}
.cad .card.hl h3{{color:{color}}}
.cad p,.cad li{{font-size:14px;line-height:1.6;margin:4px 0;color:#1f2937}}
.cad .disc{{margin:14px 22px;padding:10px 14px;border:1px solid #fecaca;background:#fef2f2;color:#991b1b;border-radius:8px;font-size:13px}}
.cad .refs{{margin:0 22px 16px;font-size:12px;color:#64748b}}
.cad .refs pre{{white-space:pre-wrap;font-family:inherit;margin:4px 0}}
</style>
<div class="cad">
  <div class="top"><div><h2>Endoscopy Image Analysis Report</h2><small>AI-assisted, research prototype</small></div>
  <small>{e(gen)}</small></div>
  <div class="meta"><span><b>Image ID:</b> {e(facts["image_id"])}</span><span><b>Date:</b> {e(facts["report_date"])}</span>
  <span><b>Report type:</b> AI-assisted endoscopy image analysis</span></div>
  <div class="summary">
    <div class="main">
      <span class="badge">{e(badge)}</span>
      <div class="cname">{e(facts["predicted_class"])}</div>
      <div class="kv"><span>Classifier confidence</span><b>{conf:.1f}%</b></div>
      <div class="bar"><i></i></div>
      {seg_html}
      {others}
    </div>
    {img_html}
  </div>
  <div class="body">{cards}</div>
  <div class="disc"><b>Disclaimer.</b> {e(disc)}</div>
  <div class="refs"><b>References</b><pre>{e(refs)}</pre></div>
</div>"""
