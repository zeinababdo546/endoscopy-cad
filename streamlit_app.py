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

try:
    for k in ("GEMINI_API_KEY", "GEMINI_MODEL"):
        if k in st.secrets:
            os.environ[k] = str(st.secrets[k])
except Exception:
    pass

from report_rag import generate_report, render_html  # noqa: E402

st.set_page_config(page_title="Endoscopy Image Analysis", layout="wide")
DEVICE = "cpu"
MIN_AREA = 0.01
torch.set_num_threads(2)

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
        urllib.request.urlretrieve(url, dest)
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


def make_gradcam(clf, inp_tensor, class_idx, target_size):
    activations = []
    gradients = []
    target_layer = clf.features[-1]

    def fwd_hook(_, __, out):
        activations.append(out)

    def bwd_hook(_, __, grad_out):
        gradients.append(grad_out[0])

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    clf.zero_grad()
    with torch.enable_grad():
        logits = clf(inp_tensor)
        score = logits[0, class_idx]
        score.backward()

    h1.remove()
    h2.remove()

    if not activations or not gradients:
        return None

    act = activations[0][0].detach().cpu().numpy()
    grad = gradients[0][0].detach().cpu().numpy()
    weights = grad.mean(axis=(1, 2))
    cam = np.maximum(np.sum(weights[:, None, None] * act, axis=0), 0)
    if cam.max() > 0:
        cam = cam / cam.max()
    cam_resized = cv2.resize(cam.astype(np.float32), target_size)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return Image.fromarray(heatmap)


@torch.no_grad()
def analyze(img):
    C, S, clf, seg = load_models()
    img = img.convert("RGB")
    x = prep(img, C)
    probs = clf(x).softmax(1)[0].cpu().numpy()
    k = int(probs.argmax())
    label, conf = C["classes"][k], float(probs[k])
    heatmap = make_gradcam(clf, x, k, img.size)

    result = {
        "class": label,
        "confidence": round(conf, 3),
        "segmentation_run": False,
        "status": "ok",
        "probabilities": {c: round(float(p), 3) for c, p in zip(C["classes"], probs)},
    }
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
            result["polyps"] = {
                "count": len(keep),
                "area_percent": round(100 * float(clean.mean()), 2),
                "locations_in_image": [locate(cents[i][0] / img.width, cents[i][1] / img.height) for i in keep],
            }
            overlay[clean] = (0.6 * overlay[clean] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
    return result, Image.fromarray(overlay), heatmap


#  UI
st.title("Endoscopy Image Analysis")

has_key = bool(os.getenv("GEMINI_API_KEY"))
with st.sidebar:
    st.header("Report options")
    use_llm = st.checkbox("Use AI report generation", value=has_key, disabled=not has_key)
    st.caption("Falls back to the standard template if unavailable or unverified.")

file = st.file_uploader("Upload image", type=["png", "jpg", "jpeg"])

if file is not None and st.button("Analyze", type="primary"):
    img = Image.open(file)
    with st.spinner("Analyzing..."):
        result, overlay, heatmap = analyze(img)
    st.session_state["analysis"] = (img.convert("RGB"), overlay, heatmap, result, file.name)
    st.session_state.pop("report_out", None)

if "analysis" in st.session_state:
    img, overlay, heatmap, result, file_name = st.session_state["analysis"]

    c1, c2 = st.columns(2)
    c1.metric("Predicted class", result["class"])
    c2.metric("Confidence", f"{result['confidence'] * 100:.1f}%")

    img_col1, img_col2, img_col3 = st.columns(3)
    with img_col1:
        st.image(img, caption="Input image", use_container_width=True)
    with img_col2:
        st.image(overlay if result["segmentation_run"] else img, caption="Segmentation", use_container_width=True)
    with img_col3:
        st.image(heatmap if heatmap is not None else img, caption="Heatmap", use_container_width=True)

    st.divider()

    st.subheader("Medical Report")
    if st.button("Generate report", type="primary"):
        with st.spinner("Generating report..."):
            try:
                out = generate_report(result, image_id=file_name, backend=None if use_llm else "none")
            except Exception:
                out = generate_report(result, image_id=file_name, backend="none")
            st.session_state["report_out"] = out

    if "report_out" in st.session_state:
        out = st.session_state["report_out"]
        report_html = render_html(out, result, overlay)
        components.html(report_html, height=1200, scrolling=True)
        st.caption(f"Mode: {out['mode']} ({out['reason']})")

        full_html = (
            "<!doctype html><html><head><meta charset='utf-8'><title>Medical Report</title>"
            "<style>body{background:#fff;padding:20px}@media print{body{padding:0}}</style></head><body>"
            + report_html + "</body></html>"
        )
        base = Path(out["facts"]["image_id"]).stem or "report"
        d1, d2 = st.columns(2)
        d1.download_button("Download HTML", full_html, file_name=f"{base}.html", mime="text/html", use_container_width=True)
        d2.download_button("Download Markdown", out["report"], file_name=f"{base}.md", mime="text/markdown", use_container_width=True)

    st.divider()

    with st.expander("Technical details"):
        payload = {"result": result}
        if "report_out" in st.session_state:
            out = st.session_state["report_out"]
            payload.update({"mode": out["mode"], "reason": out["reason"], "verification": out["verification"]})
        st.json(payload)
