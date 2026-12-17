"""GI CAD prototype (Streamlit): classify -> (polyp) segment -> RAG report with Gemini -> styled medical report.
Research prototype, not a medical device."""
import os
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms as T

# Gemini key from Streamlit secrets (set in the app's Settings > Secrets)
try:
    for k in ("GEMINI_API_KEY", "GEMINI_MODEL"):
        if k in st.secrets:
            os.environ[k] = str(st.secrets[k])
except Exception:
    pass

from report_rag import generate_report, render_html  # noqa: E402

st.set_page_config(page_title="GI CAD prototype", layout="wide")
DEVICE = "cpu"
MIN_AREA = 0.01   # ignore regions smaller than 1% of the image (reduces false specks)
torch.set_num_threads(2)


# Model files can live in a GitHub Release instead of the repo. Fill in your links (right-click the file
# on the Release page > Copy link address). If the files are already in models/, these are ignored.
MODEL_URLS = {
    "cls_model.pt": "https://github.com/zeinababdo546/endoscopy-cad/releases/download/models/cls_model.pt",
    "seg_model.pt": "https://github.com/zeinababdo546/endoscopy-cad/releases/download/models/seg_model.pt",
}


def find(name):
    for p in [Path("models") / name, Path(name)]:
        if p.exists():
            return p
    url = MODEL_URLS.get(name, "")
    if url and "USER/REPO" not in url:
        import urllib.request
        dest = Path("models") / name
        dest.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(url, dest)   # follows GitHub's redirect
        return dest
    raise FileNotFoundError(f"{name} not found: put it in models/ or set its Release link in MODEL_URLS.")


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    C = torch.load(find("cls_model.pt"), map_location=DEVICE, weights_only=False)
    S = torch.load(find("seg_model.pt"), map_location=DEVICE, weights_only=False)
    clf = models.efficientnet_b0()
    clf.classifier[1] = nn.Linear(clf.classifier[1].in_features, len(C["classes"]))
    clf.load_state_dict(C["state"]); clf.to(DEVICE).eval()
    seg = smp.Unet("resnet34", encoder_weights=None, classes=1)
    seg.load_state_dict(S["state"]); seg.to(DEVICE).eval()
    return C, S, clf, seg


def prep(img, ck):
    tf = T.Compose([T.Resize((ck["size"], ck["size"])), T.ToTensor(), T.Normalize(ck["mean"], ck["std"])])
    return tf(img)[None].to(DEVICE)


def locate(x, y):
    v = ["upper", "middle", "lower"][min(int(y * 3), 2)]
    h = ["left", "center", "right"][min(int(x * 3), 2)]
    return "center" if (v, h) == ("middle", "center") else f"{v} {h}"


@torch.no_grad()
def analyze(img):
    C, S, clf, seg = load_models()
    img = img.convert("RGB")
    probs = clf(prep(img, C)).softmax(1)[0].cpu().numpy()
    k = int(probs.argmax()); label, conf = C["classes"][k], float(probs[k])
    result = {"class": label, "confidence": round(conf, 3), "segmentation_run": False, "status": "ok",
              "probabilities": {c: round(float(p), 3) for c, p in zip(C["classes"], probs)}}
    overlay = np.array(img)
    if conf < C["threshold"]:
        result.update(status="uncertain", reason="low confidence")
    elif label != "polyps":
        result["reason"] = "segmentation runs on polyps only"
    else:
        result["segmentation_run"] = True
        m = torch.sigmoid(seg(prep(img, S)))[0, 0].cpu().numpy()
        m = (cv2.resize(m, img.size) > 0.5).astype(np.uint8)
        n, comp, stats, cents = cv2.connectedComponentsWithStats(m)
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA * m.size]
        clean = np.isin(comp, keep)
        if not keep:
            result.update(status="conflict", reason="classified as polyp but no region found")
        else:
            result["polyps"] = {"count": len(keep), "area_percent": round(100 * float(clean.mean()), 2),
                                "locations_in_image": [locate(cents[i][0] / img.width, cents[i][1] / img.height) for i in keep]}
            overlay[clean] = (0.6 * overlay[clean] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
    return result, Image.fromarray(overlay)


# ------------------------------------------------------------------ UI
st.title("GI CAD prototype")
st.caption("Upload an endoscopy image and press Analyze. Research prototype, not a medical device.")

has_key = bool(os.getenv("GEMINI_API_KEY"))
with st.sidebar:
    st.header("Report settings")
    use_llm = st.checkbox("Write the report text with Gemini", value=has_key, disabled=not has_key)
    if not has_key:
        st.info("No GEMINI_API_KEY found, using the standard template.")
    st.caption("Every Gemini report is checked against the data and knowledge file. "
               "If the check fails, the standard template is used.")

file = st.file_uploader("Endoscopy image", type=["png", "jpg", "jpeg"])
if file is not None and st.button("Analyze", type="primary"):
    img = Image.open(file)
    with st.spinner("Analyzing image..."):
        result, overlay = analyze(img)
    with st.spinner("Writing report..."):
        out = generate_report(result, image_id=file.name, backend=None if use_llm else "none")
    st.session_state["last"] = (img.convert("RGB"), overlay, result, out)

if "last" in st.session_state:
    img, overlay, result, out = st.session_state["last"]
    left, right = st.columns([1, 2])
    with left:
        st.image(img, caption="Input image", use_container_width=True)
        if result["segmentation_run"] and "polyps" in result:
            st.image(overlay, caption="Segmentation overlay", use_container_width=True)
    with right:
        report_html = render_html(out, result, overlay)
        components.html(report_html, height=1500, scrolling=True)
        st.caption(f"Report mode: {out['mode']} ({out['reason']})")
        full_html = ("<!doctype html><html><head><meta charset='utf-8'><title>Endoscopy Image Analysis Report</title>"
                     "<style>body{background:#fff;padding:20px}@media print{body{padding:0}}</style></head><body>"
                     + report_html + "</body></html>")
        base = Path(out["facts"]["image_id"]).stem or "report"
        d1, d2 = st.columns(2)
        d1.download_button("Download report (HTML)", full_html, file_name=f"{base}.html", mime="text/html")
        d2.download_button("Download report (Markdown)", out["report"], file_name=f"{base}.md", mime="text/markdown")
        st.caption("To get a PDF: open the downloaded HTML file, press Ctrl+P, and choose Save as PDF.")
    with st.expander("Technical details (JSON + verification)"):
        st.json({"result": result, "report_mode": out["mode"], "reason": out["reason"],
                 "verification": out["verification"]})
