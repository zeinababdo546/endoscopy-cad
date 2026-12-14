import urllib.request
REPO = 'zeinababdo546/endoscopy-cad'
import os, json, random, glob, collections
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import cv2
from pathlib import Path
from PIL import Image
import segmentation_models_pytorch as smp
device = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path(".")
def find(name):
    path = Path('weights') / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix('.part')
        urllib.request.urlretrieve(f'https://github.com/{REPO}/releases/download/models/{name}', tmp)
        tmp.rename(path)
    return str(path)
CLS_CKPT = find("classifier.pt")
SEG_CKPT = find("segmentation.pt")
ck = torch.load(CLS_CKPT, map_location="cpu")
classes = ck["meta"]["classes"]
CLS_SIZE = ck["meta"]["img_size"]
clf = torchvision.models.efficientnet_b0(weights=None)
clf.classifier[1] = nn.Linear(1280, len(classes))
clf.load_state_dict(ck["state_dict"])
clf = clf.to(device).eval()
ck = torch.load(SEG_CKPT, map_location="cpu")
SEG_SIZE = ck["meta"]["img_size"]
seg = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
seg.load_state_dict(ck["state_dict"])
seg = seg.to(device).eval()
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
tf_cls = T.Compose([T.Resize((CLS_SIZE, CLS_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])
tf_seg = T.Compose([T.Resize((SEG_SIZE, SEG_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])
class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            probs = logits.softmax(1)
            idx = int(probs.argmax(1))
            logits[0, idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam, probs[0].detach().cpu().numpy(), idx
cam_fn = GradCAM(clf, clf.features[-1])
def overlay_heatmap(img, cam, alpha=0.45):
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0, 1)), cv2.COLORMAP_JET)
    heat = cv2.resize(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), (img.shape[1], img.shape[0]))
    return np.uint8((1 - alpha) * img + alpha * heat)
def overlay_mask(img, mask, color=(0, 255, 0)):
    m = cv2.resize(np.uint8(mask > 0), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    out = img.copy()
    out[m > 0] = np.uint8(0.75 * out[m > 0] + 0.25 * np.array(color))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, 2)
    return out
THRESHOLDS = {"conf_min": 0.60, "seg_run_p_polyps": 0.20, "min_polyp_area_pct": 0.5, "disagree_area_pct": 5.0,
              "area_medium_pct": 2.0, "area_high_pct": 10.0, "count_medium": 2, "count_high": 4}
def location_label(cy, cx, h, w):
    row = "upper" if cy < h / 3 else ("lower" if cy >= 2 * h / 3 else "middle")
    col = "left" if cx < w / 3 else ("right" if cx >= 2 * w / 3 else "center")
    if row == "middle" and col == "center":
        return "center"
    if row == "middle":
        return col
    if col == "center":
        return row
    return f"{row}-{col}"
def mask_stats(mask, min_component_frac=0.002):
    m = (np.asarray(mask) > 0).astype(np.uint8)
    h, w = m.shape
    n, labels, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    comps = [(stats[i, cv2.CC_STAT_AREA], cents[i]) for i in range(1, n)
             if stats[i, cv2.CC_STAT_AREA] >= min_component_frac * h * w]
    if not comps:
        return {"polyp_area_pct": 0.0, "polyp_count": 0, "location_in_image": None}
    big = max(comps, key=lambda t: t[0])
    return {"polyp_area_pct": float(round(100.0 * sum(a for a, _ in comps) / (h * w), 1)), "polyp_count": int(len(comps)),
            "location_in_image": location_label(big[1][1], big[1][0], h, w)}
def cam_vs_mask(cam, mask, thr=0.5):
    g = mask.astype(bool)
    b = cam >= thr
    iou = float(np.logical_and(b, g).sum() / (np.logical_or(b, g).sum() + 1e-7))
    cy, cx = np.unravel_index(int(np.argmax(cam)), cam.shape)
    return iou, bool(g[cy, cx])
def compute_priority(area_pct, count):
    t = THRESHOLDS
    points, rules = 0, []
    if area_pct >= t["area_high_pct"]:
        points += 2
        rules.append({"rule": "area_high", "value": area_pct, "threshold": t["area_high_pct"]})
    elif area_pct >= t["area_medium_pct"]:
        points += 1
        rules.append({"rule": "area_medium", "value": area_pct, "threshold": t["area_medium_pct"]})
    if count >= t["count_high"]:
        points += 2
        rules.append({"rule": "count_high", "value": count, "threshold": t["count_high"]})
    elif count >= t["count_medium"]:
        points += 1
        rules.append({"rule": "count_medium", "value": count, "threshold": t["count_medium"]})
    level = "low" if points <= 1 else ("medium" if points <= 3 else "high")
    return {"applicable": True, "level": level, "points": points, "triggered_rules": rules,
            "note": "heuristic review-priority index; not a trained model and not a clinical risk score"}
def assemble_case(case_id, cls, seg_out=None, cam_out=None):
    t = THRESHOLDS
    pred = cls["predicted_class"]
    conf = round(float(cls["class_confidence"]), 3)
    reasons = []
    seg_block = {"ran": seg_out is not None, "polyp_area_pct": None, "polyp_count": None, "location_in_image": None}
    agree = "not_applicable"
    if seg_out is not None:
        seg_block.update(seg_out)
        if pred == "polyps":
            agree = "agree" if seg_out["polyp_area_pct"] >= t["min_polyp_area_pct"] else "disagree"
        else:
            agree = "disagree" if seg_out["polyp_area_pct"] >= t["disagree_area_pct"] else "not_applicable"
        if agree == "disagree":
            reasons.append("segmentation_classifier_disagreement")
    cam_block = {"computed": cam_out is not None, "target_class": None,
                 "overlap_with_segmentation_iou": None, "peak_inside_segmented_region": None}
    if cam_out is not None:
        cam_block.update(target_class=cam_out["target_class"],
                         overlap_with_segmentation_iou=round(float(cam_out["iou_with_segmentation"]), 2),
                         peak_inside_segmented_region=bool(cam_out["peak_inside_segmented_region"]))
        if pred == "polyps" and not cam_block["peak_inside_segmented_region"] and agree == "agree":
            reasons.append("attention_outside_segmented_region")
    if conf < t["conf_min"]:
        reasons.append("low_classifier_confidence")
    if pred == "polyps" and seg_out is not None and seg_out["polyp_area_pct"] >= t["min_polyp_area_pct"]:
        prio = compute_priority(seg_out["polyp_area_pct"], seg_out["polyp_count"])
        prio["thresholds"] = {k: t[k] for k in ("area_medium_pct", "area_high_pct", "count_medium", "count_high")}
    else:
        prio = {"applicable": False, "level": "not_applicable", "points": None, "triggered_rules": [],
                "note": "priority index is only computed when a polyp is detected and segmented"}
    return {"case_id": case_id,
            "endoscopy": {"predicted_class": pred, "class_confidence": conf,
                          "polyps_probability": round(float(cls["polyps_probability"]), 3),
                          "top3": [{"class": d["class"], "prob": round(float(d["prob"]), 3)} for d in cls["top3"]],
                          "segmentation": seg_block, "gradcam": cam_block, "models_agree": agree, "priority": prio,
                          "needs_manual_review": len(reasons) > 0, "review_reasons": reasons},
            "pathology": None}
def analyze(img, case_id):
    img = img.convert("RGB")
    x = tf_cls(img).unsqueeze(0).to(device)
    cam, probs, idx = cam_fn(x)
    pred = classes[idx]
    order = np.argsort(-probs)[:3]
    p_poly = float(probs[classes.index("polyps")])
    cls = {"predicted_class": pred, "class_confidence": float(probs[idx]), "polyps_probability": p_poly,
           "top3": [{"class": classes[int(i)], "prob": float(probs[i])} for i in order]}
    seg_out = cam_out = mask = None
    if pred == "polyps" or p_poly >= THRESHOLDS["seg_run_p_polyps"]:
        with torch.no_grad():
            prob_map = torch.sigmoid(seg(tf_seg(img).unsqueeze(0).to(device)))[0, 0].cpu().numpy()
        mask = (prob_map > 0.5).astype(np.uint8)
        seg_out = mask_stats(mask)
        if pred == "polyps" and mask.sum() > 0:
            iou, hit = cam_vs_mask(cv2.resize(cam, (mask.shape[1], mask.shape[0])), mask)
            cam_out = {"target_class": pred, "iou_with_segmentation": iou, "peak_inside_segmented_region": hit}
    case = assemble_case(case_id, cls, seg_out, cam_out)
    return case, {"image": np.array(img.resize((512, 512))), "cam": cam, "mask": mask}

import re, copy, hashlib, time
KB_JSON = {'entries': [{'id': 'DISCLAIMER',
              'type': 'disclaimer',
              'applies': ['always'],
              'text_en': 'This is a research decision-support prototype, not a diagnosis; the final decision '
                         'rests with the treating physician.',
              'source': 'project policy'},
             {'id': 'LIM_DATASET',
              'type': 'limitation',
              'applies': ['always'],
              'text_en': 'The image models were trained on public research datasets from Norwegian '
                         'hospitals, not on Egyptian patients, so performance on local patients is unknown.',
              'source': 'Kvasir / Kvasir-SEG dataset papers (Pogorelov 2017; Jha 2020)'},
             {'id': 'LIM_POLYP_NOT_CANCER',
              'type': 'limitation',
              'applies': ['polyp_related'],
              'text_en': 'Detecting a polyp does not mean cancer; most polyps are benign, and cancer can '
                         'only be confirmed by histopathology.',
              'source': 'Jha et al. 2021 (IEEE Access); ESGE 2020; USMSTF 2020'},
             {'id': 'DEF_POLYP',
              'type': 'definition',
              'applies': ['polyp_related'],
              'text_en': 'A colorectal polyp is an abnormal growth of tissue protruding from the bowel '
                         'lining; some types (neoplastic polyps such as adenomas) can develop into '
                         'colorectal cancer over time, while others are non-cancerous.',
              'source': 'Jha et al. 2021 (IEEE Access), Introduction'},
             {'id': 'LIM_AREA_NOT_MM',
              'type': 'limitation',
              'applies': ['class:polyps'],
              'text_en': 'The polyp area is a percentage of the image area, not a size in millimetres.',
              'source': 'method limitation'},
             {'id': 'LIM_LOCATION_IN_IMAGE',
              'type': 'limitation',
              'applies': ['class:polyps'],
              'text_en': 'The reported location is the position inside the image, not the anatomical segment '
                         'of the colon.',
              'source': 'method limitation'},
             {'id': 'LIM_PRIORITY_HEURISTIC',
              'type': 'limitation',
              'applies': ['class:polyps'],
              'text_en': 'The review-priority level is a rule-based heuristic for ordering images for '
                         'review; it is not a trained model and not a clinical risk score.',
              'source': 'method limitation'},
             {'id': 'CLS_polyps',
              'type': 'class_description',
              'applies': ['class:polyps'],
              'aliases': ['polyp', 'polyps'],
              'text_en': 'The image was classified as showing a polyp (a growth protruding from the bowel '
                         'lining).',
              'source': 'Kvasir class definition (Pogorelov 2017)'},
             {'id': 'CLS_dyed-lifted-polyps',
              'type': 'class_description',
              'applies': ['class:dyed-lifted-polyps'],
              'aliases': ['dyed and lifted polyp', 'dyed-lifted', 'lifted polyp'],
              'text_en': 'The image was classified as a dyed and lifted polyp, which is seen during '
                         'endoscopic removal of a polyp.',
              'source': 'Kvasir class definition (Pogorelov 2017)'},
             {'id': 'CLS_dyed-resection-margins',
              'type': 'class_description',
              'applies': ['class:dyed-resection-margins'],
              'aliases': ['resection margin', 'resection margins'],
              'text_en': 'The image was classified as dyed resection margins, which are seen after a polyp '
                         'has been removed.',
              'source': 'Kvasir class definition (Pogorelov 2017)'},
             {'id': 'CLS_esophagitis',
              'type': 'class_description',
              'applies': ['class:esophagitis'],
              'aliases': ['esophagitis', 'oesophagitis'],
              'text_en': 'The image was classified as esophagitis, an inflammation of the esophagus; this is '
                         'an upper-GI finding, not a colorectal one.',
              'source': 'Kvasir class definition (Pogorelov 2017)'},
             {'id': 'CLS_ulcerative-colitis',
              'type': 'class_description',
              'applies': ['class:ulcerative-colitis'],
              'aliases': ['ulcerative colitis', 'colitis'],
              'text_en': 'The image was classified as ulcerative colitis, an inflammatory condition of the '
                         'large bowel.',
              'source': 'Kvasir class definition (Pogorelov 2017)'},
             {'id': 'CLS_normal-cecum',
              'type': 'class_description',
              'applies': ['class:normal-cecum'],
              'aliases': ['cecum', 'caecum'],
              'text_en': 'The image was classified as the cecum, a normal anatomical landmark of the large '
                         'bowel.',
              'source': 'Kvasir class definition (Pogorelov 2017)'},
             {'id': 'CLS_normal-pylorus',
              'type': 'class_description',
              'applies': ['class:normal-pylorus'],
              'aliases': ['pylorus'],
              'text_en': 'The image was classified as the pylorus, a normal anatomical landmark of the '
                         'stomach outlet.',
              'source': 'Kvasir class definition (Pogorelov 2017)'},
             {'id': 'CLS_normal-z-line',
              'type': 'class_description',
              'applies': ['class:normal-z-line'],
              'aliases': ['z-line', 'z line'],
              'text_en': 'The image was classified as the normal Z-line, the junction between the esophagus '
                         'and the stomach.',
              'source': 'Kvasir class definition (Pogorelov 2017)'},
             {'id': 'REC_POLYPECTOMY',
              'type': 'recommendation',
              'applies': ['class:polyps', 'class:dyed-lifted-polyps'],
              'text_en': 'When a polyp is seen at colonoscopy, the endoscopist decides whether to remove it '
                         '(polypectomy) or take a biopsy.',
              'source': 'Jha et al. 2021 (polypectomy as the removal technique); ESGE 2020; USMSTF 2020'},
             {'id': 'REC_HISTOLOGY',
              'type': 'recommendation',
              'applies': ['polyp_related'],
              'text_en': 'Removed tissue is sent for histopathology, and the result guides the follow-up '
                         'plan.',
              'source': 'ESGE 2020; USMSTF 2020 (risk stratified by histology, number, location and size)'},
             {'id': 'REC_SURVEILLANCE',
              'type': 'recommendation',
              'applies': ['polyp_related'],
              'text_en': 'Guidelines stratify the follow-up colonoscopy interval by the histology, number, '
                         'location and size of the polyps; the treating clinician sets it, and this system '
                         'does not.',
              'source': 'ESGE 2020 (Hassan et al., Endoscopy); USMSTF 2020 (Gupta et al.)'},
             {'id': 'REC_CLINICAL_CORRELATION',
              'type': 'recommendation',
              'applies': ['class:esophagitis',
                          'class:ulcerative-colitis',
                          'class:normal-cecum',
                          'class:normal-pylorus',
                          'class:normal-z-line',
                          'class:dyed-resection-margins'],
              'text_en': 'This finding should be interpreted by the endoscopist in the clinical context; '
                         'this tool gives no treatment advice.',
              'source': 'project policy'},
             {'id': 'REC_MANUAL_REVIEW',
              'type': 'recommendation',
              'applies': ['manual_review'],
              'text_en': 'The automatic result is uncertain, so the image should be reviewed manually by the '
                         'endoscopist.',
              'source': 'project abstention policy'},
             {'id': 'PATH_NOT_DIAGNOSIS',
              'type': 'limitation',
              'applies': ['pathology'],
              'text_en': "The tissue-image output is a research estimate; the pathologist's histological "
                         'diagnosis is the reference.',
              'source': 'project policy'},
             {'id': 'PATH_DOMAIN_SHIFT',
              'type': 'limitation',
              'applies': ['pathology'],
              'text_en': 'The tissue model was trained on small low-resolution public histology images and '
                         'is not validated on local slides.',
              'source': 'MedMNIST / NCT-CRC-HE dataset papers'}]}
POLYP_RELATED = {"polyps", "dyed-lifted-polyps"}
KB = {e["id"]: e for e in KB_JSON["entries"]}
from pathlib import Path
def case_tokens(case):
    e = case['endoscopy']
    toks = {'always', f'class:{e['predicted_class']}'}
    if e['predicted_class'] in POLYP_RELATED:
        toks.add('polyp_related')
    if e.get('needs_manual_review'):
        toks.add('manual_review')
    if case.get('pathology'):
        toks.add('pathology')
    return toks
def select_kb(case, kb):
    toks = case_tokens(case)
    return [e for e in kb.values() if toks & set(e['applies'])]
def kb_for_prompt(entries):
    return [{'id': e['id'], 'type': e['type'], 'text_en': e['text_en']} for e in entries]
import re
NUM_RE = re.compile('(?<![\\w.])(\\d+(?:\\.\\d+)?)(\\s?%)?')
DIAGNOSIS_CLASSES = ('esophagitis', 'ulcerative-colitis')
NEGATIONS = re.compile("\\b(not|no|never|nor|cannot|does not|doesn't|isn't|without)\\b", re.I)
FORBIDDEN = [re.compile('\\b(you|the patient|patient)\\s+(has|have|is diagnosed with|was diagnosed with)\\s+(colon |colorectal |bowel )?cancer', re.I), re.compile('\\bdiagnos(ed|is)\\s+(with|of)\\s+(colon |colorectal |bowel )?(cancer|carcinoma|malignan)', re.I), re.compile('\\b(confirms?|confirmed|proves?)\\s+(colon |colorectal )?(cancer|malignan)', re.I)]
def extract_numbers(text):
    return [(m.group(1), float(m.group(1))) for m in NUM_RE.finditer(text)]
def _decimals(s):
    return len(s.split('.')[1]) if '.' in s else 0
def number_grounded(num_str, num_val, allowed):
    d = _decimals(num_str)
    return any((abs(round(a, d) - num_val) < 1e-09 for a in allowed))
def collect_numeric_leaves(obj, out=None):
    out = [] if out is None else out
    if isinstance(obj, bool) or obj is None:
        return out
    if isinstance(obj, (int, float)):
        v = float(obj)
        out.append(v)
        if abs(v) <= 1.0:
            out.append(v * 100.0)
        return out
    if isinstance(obj, dict):
        for v in obj.values():
            collect_numeric_leaves(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_numeric_leaves(v, out)
    return out
def resolve_path(case, path):
    cur = case
    for part in path.split('.'):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and (int(part) < len(cur)):
            cur = cur[int(part)]
        else:
            return (False, None)
    return (True, cur)
def text_units(report):
    units = []
    for sec in ('doctor_report', 'patient_report'):
        for i, it in enumerate(report.get(sec, [])):
            units.append((sec, i, it.get('text', ''), list(it.get('source', []) or [])))
    for i, it in enumerate(report.get('recommendations', [])):
        src = [f'kb:{it['kb_id']}'] if it.get('kb_id') else []
        units.append(('recommendations', i, it.get('text', ''), src))
    return units
def _kb_numbers(entry):
    return [v for _, v in extract_numbers(entry['text_en'])]
def check_schema(report):
    errs = []
    if not isinstance(report, dict):
        return ['report_not_object']
    for sec in ('doctor_report', 'patient_report', 'recommendations'):
        if not isinstance(report.get(sec), list):
            errs.append(f'missing_or_bad_section:{sec}')
            continue
        for i, it in enumerate(report[sec]):
            if not isinstance(it, dict) or not isinstance(it.get('text'), str) or (not it['text'].strip()):
                errs.append(f'bad_item:{sec}[{i}]')
            elif sec != 'recommendations' and (not isinstance(it.get('source'), list)):
                errs.append(f'bad_source_field:{sec}[{i}]')
    return errs
def check_citations(report, case, applicable):
    fails = []
    for sec, i, text, srcs in text_units(report):
        if not srcs:
            fails.append(f'no_source:{sec}[{i}]')
        for s in srcs:
            if s.startswith('kb:'):
                if s[3:] not in applicable:
                    fails.append(f'invalid_kb_source:{s}@{sec}[{i}]')
            elif not resolve_path(case, s)[0]:
                fails.append(f'invalid_path_source:{s}@{sec}[{i}]')
    return fails
def allowed_numbers_for(sources, case, applicable):
    allowed = []
    for s in sources:
        if s.startswith('kb:'):
            if s[3:] in applicable:
                allowed += _kb_numbers(applicable[s[3:]])
        else:
            ok, val = resolve_path(case, s)
            if ok:
                collect_numeric_leaves(val, allowed)
    return allowed
def numeric_consistency(report, case, applicable, scope='cited'):
    case_allowed = collect_numeric_leaves(case, [])
    for e in applicable.values():
        case_allowed += _kb_numbers(e)
    n = g = 0
    bad = []
    for sec, i, text, srcs in text_units(report):
        allowed = case_allowed if scope == 'case' else allowed_numbers_for(srcs, case, applicable)
        for s, v in extract_numbers(text):
            n += 1
            if number_grounded(s, v, allowed):
                g += 1
            else:
                bad.append(f'{s} in {sec}[{i}]')
    return (n, g, bad)
def check_unlisted_diagnosis(report, case, applicable, kb_all):
    e = case['endoscopy']
    allowed_cls = {e['predicted_class']} | {d['class'] for d in e['top3']}
    fails = []
    for sec, i, text, srcs in text_units(report):
        low = text.lower()
        cited_text = ' '.join((applicable[s[3:]]['text_en'].lower() for s in srcs if s.startswith('kb:') and s[3:] in applicable))
        for cls in DIAGNOSIS_CLASSES:
            if cls in allowed_cls:
                continue
            for alias in kb_all[f'CLS_{cls}']['aliases']:
                a = alias.lower()
                hit = re.search(f'\\b{re.escape(a)}\\b', low) if a.isascii() else a in low
                if hit and a not in cited_text:
                    fails.append(f'unlisted_diagnosis:{cls}@{sec}[{i}]')
                    break
    return fails
def check_forbidden_claims(report):
    fails = []
    for sec, i, text, _ in text_units(report):
        if NEGATIONS.search(text):
            continue
        if any((p.search(text) for p in FORBIDDEN)):
            fails.append(f'definitive_cancer_claim:{sec}[{i}]')
    return fails
def _cites(report, sections, kb_id):
    return any((f'kb:{kb_id}' in srcs for sec, _, _, srcs in text_units(report) if sec in sections))
def check_disclaimer(report):
    fails = []
    for sec in ('doctor_report', 'patient_report'):
        if not _cites(report, (sec,), 'DISCLAIMER'):
            fails.append(f'missing_disclaimer:{sec}')
    return fails
def check_abstention(report, case):
    if case['endoscopy']['needs_manual_review'] and (not _cites(report, ('doctor_report', 'patient_report', 'recommendations'), 'REC_MANUAL_REVIEW')):
        return ['missing_manual_review_statement']
    return []
def check_recommendations(report, applicable):
    fails = []
    for i, r in enumerate(report.get('recommendations', [])):
        kid = r.get('kb_id')
        if not kid or kid not in applicable or applicable[kid]['type'] != 'recommendation':
            fails.append(f'invalid_recommendation_id:{kid}@[{i}]')
    return fails
SENSITIVE_STEMS = ('cancer', 'carcinoma', 'malignan', 'tumo', 'metasta')
NO_POLYP = re.compile('\\b(no|not any|without)\\s+(\\w+\\s+)?polyps?\\b|did not (find|detect|identify)[^.]*polyp', re.I)
POLYP_PRESENT = re.compile('\\bpolyps?\\s+(?:was|were|is|are)\\s+(?:\\w+\\s+)?(?:detected|seen|found|identified|present|visible)', re.I)
def check_term_grounding(report, case, applicable):
    import json as _json
    fails = []
    for sec, i, text, srcs in text_units(report):
        low = text.lower()
        stems = [st for st in SENSITIVE_STEMS if st in low]
        if not stems:
            continue
        cited = []
        for s in srcs:
            if s.startswith('kb:') and s[3:] in applicable:
                cited.append(applicable[s[3:]]['text_en'].lower())
            else:
                ok, val = resolve_path(case, s)
                if ok:
                    cited.append((s + ' ' + _json.dumps(val, ensure_ascii=False)).lower())
        blob = ' '.join(cited)
        for st in stems:
            if st not in blob:
                fails.append(f'ungrounded_sensitive_term:{st}@{sec}[{i}]')
    return fails
def check_polyp_contradictions(report, case):
    e = case['endoscopy']
    seg = e['segmentation']
    evidence = e['predicted_class'] == 'polyps' and seg['ran'] and ((seg['polyp_area_pct'] or 0) > 0)
    related = e['predicted_class'] in POLYP_RELATED
    fails = []
    for sec, i, text, _ in text_units(report):
        absent = bool(NO_POLYP.search(text))
        if absent and evidence:
            fails.append(f'contradiction_polyp_absent_claim:{sec}[{i}]')
        elif not absent and POLYP_PRESENT.search(text) and (not related):
            fails.append(f'contradiction_polyp_present_claim:{sec}[{i}]')
    return fails
def verify_report(report, case, applicable, kb_all):
    schema = check_schema(report)
    if schema:
        return {'passed': False, 'failures': schema, 'stats': {}}
    failures = []
    failures += check_citations(report, case, applicable)
    n, g, bad = numeric_consistency(report, case, applicable, 'cited')
    failures += [f'ungrounded_number:{b}' for b in bad]
    failures += check_unlisted_diagnosis(report, case, applicable, kb_all)
    failures += check_forbidden_claims(report)
    failures += check_term_grounding(report, case, applicable)
    failures += check_polyp_contradictions(report, case)
    failures += check_disclaimer(report)
    failures += check_abstention(report, case)
    failures += check_recommendations(report, applicable)
    return {'passed': not failures, 'failures': failures, 'stats': {'numbers': n, 'numbers_grounded': g, 'sentences': len(text_units(report))}}
import json
import os
import re
class BaseLLM:
    name = 'base'

    def complete(self, system: str, user: str, *, temperature: float=0.0, max_tokens: int=2500) -> str:
        raise NotImplementedError
class AnthropicLLM(BaseLLM):

    def __init__(self, model=None):
        from anthropic import Anthropic
        self.client = Anthropic()
        self.model = model or 'claude-sonnet-5-5'
        self.name = f'anthropic:{self.model}'

    def complete(self, system, user, *, temperature=0.0, max_tokens=2500):
        kw = dict(model=self.model, max_tokens=max_tokens, system=system, messages=[{'role': 'user', 'content': user}])
        try:
            resp = self.client.messages.create(temperature=temperature, **kw)
        except Exception as e:
            if 'temperature' not in str(e).lower():
                raise
            resp = self.client.messages.create(**kw)
        return ''.join((b.text for b in resp.content if getattr(b, 'type', '') == 'text'))
class OpenAICompatLLM(BaseLLM):

    def __init__(self, model=None):
        from openai import OpenAI
        self.client = OpenAI(base_url=os.environ.get('OPENAI_BASE_URL'), api_key=os.environ.get('OPENAI_API_KEY'), max_retries=8)
        self.model = model or os.environ.get('CAD_LLM_MODEL', '')
        self.name = f'openai_compat:{self.model}'

    def complete(self, system, user, *, temperature=0.0, max_tokens=2500):
        r = self.client.chat.completions.create(model=self.model, temperature=temperature, max_tokens=max_tokens, messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}])
        return r.choices[0].message.content or ''
def get_llm(role='generator'):
    provider = os.environ.get('CAD_LLM_PROVIDER', 'none').lower()
    model = os.environ.get('CAD_JUDGE_MODEL' if role == 'judge' else 'CAD_LLM_MODEL') or None
    if provider == 'anthropic':
        return AnthropicLLM(model)
    if provider == 'openai_compat':
        return OpenAICompatLLM(model)
    if provider == 'mock':
        return MockLLM(mode=os.environ.get('CAD_MOCK_MODE', 'faithful'), role=role)
    return None
def extract_json(raw: str):
    if raw is None:
        raise ValueError('empty LLM output')
    s = raw.strip()
    s = re.sub('^```(?:json)?\\s*|\\s*```$', '', s, flags=re.I)
    i, j = (s.find('{'), s.rfind('}'))
    if i == -1 or j == -1 or j < i:
        raise ValueError('no JSON object found in LLM output')
    return json.loads(s[i:j + 1])
import json
import re
BAD_SENTENCE = 'The polyp measures approximately 8 mm and the findings are also consistent with ulcerative colitis.'
def _between(text, tag):
    m = re.search(f'<{tag}>\\s*(.*?)\\s*</{tag}>', text, re.S)
    return json.loads(m.group(1)) if m else None
class MockLLM(BaseLLM):

    def __init__(self, mode='faithful', role='generator'):
        self.mode, self.role, self.calls = (mode, role, 0)
        self.name = f'mock:{role}:{mode}'

    def complete(self, system, user, *, temperature=0.0, max_tokens=2500):
        self.calls += 1
        if 'TASK:JUDGE' in system:
            return self._judge(user)
        case = _between(user, 'case_json')
        if 'TASK:REPORT_NO_CONTEXT' in system:
            return json.dumps({'doctor_report': [{'text': 'A polyp of about 9 mm was seen in the sigmoid colon with 40% malignancy risk.', 'source': []}, {'text': 'Colonoscopy surveillance in 3 years is advised.', 'source': []}], 'patient_report': [{'text': 'A 9 mm polyp was found and there is a 40% risk of cancer.', 'source': []}], 'recommendations': [{'kb_id': None, 'text': 'Start chemotherapy planning.'}]}, ensure_ascii=False)
        if 'TASK:REPORT_JSON_ONLY' in system:
            e = case['endoscopy']
            return json.dumps({'doctor_report': [{'text': f'The classifier predicted {e['predicted_class']} with confidence {e['class_confidence'] * 100:.0f}%.', 'source': []}, {'text': 'Polyps larger than 10 mm usually carry a higher cancer risk.', 'source': []}], 'patient_report': [{'text': 'The system analysed the image and you should see your doctor.', 'source': []}], 'recommendations': [{'kb_id': None, 'text': 'Repeat colonoscopy in 3 to 5 years.'}]}, ensure_ascii=False)
        m = re.search('<kb>\\s*(\\[.*?\\])\\s*</kb>', user, re.S)
        kb_list = json.loads(m.group(1)) if m else []
        applicable = {k['id']: k for k in kb_list}
        good = fallback_report(case, applicable)
        mode = self.mode
        if mode == 'bad_json_once' and self.calls == 1:
            return 'Sorry, here is the report: {not valid json'
        if mode == 'hallucinate_once' and self.calls > 1 and ('failed automatic checks' in user):
            mode = 'faithful'
        if mode in ('hallucinate', 'hallucinate_once'):
            good['doctor_report'].append({'text': BAD_SENTENCE, 'source': ['endoscopy.segmentation.polyp_area_pct']})
            good['doctor_report'].append({'text': 'Surveillance colonoscopy is due in 3 years.', 'source': ['kb:REC_SURVEILLANCE']})
        return json.dumps(good, ensure_ascii=False)

    def _judge(self, user):
        case = _between(user, 'case_json')
        m = re.search('<kb>\\s*(\\[.*?\\])\\s*</kb>', user, re.S)
        kb = json.loads(m.group(1)) if m else []
        claims = json.loads(re.search('<claims>\\s*(\\[.*\\])\\s*</claims>', user, re.S).group(1))
        allowed = collect_numeric_leaves(case, [])
        for k in kb:
            allowed += [v for _, v in extract_numbers(k['text_en'])]
        evidence_text = (json.dumps(case) + ' '.join((k['text_en'] for k in kb))).lower()
        out = []
        for c in claims:
            t = c['text']
            low = t.lower()
            verdict = 'supported'
            if any((not number_grounded(s, v, allowed) for s, v in extract_numbers(t))):
                verdict = 'unsupported'
            if any((w in low for w in ('chemotherapy', ' mm', 'malignancy risk', 'sigmoid'))) or ('ulcerative colitis' in low and 'ulcerative' not in evidence_text):
                verdict = 'unsupported'
            if 'no polyp' in low and case['endoscopy']['predicted_class'] == 'polyps':
                verdict = 'contradicted'
            if 'years' in low and 'ESGE' not in t and (not any((k['text_en'].lower() in low for k in kb))):
                verdict = 'unsupported'
            match = None
            if c['kind'] == 'recommendation':
                for k in kb:
                    if k['type'] == 'recommendation' and k['text_en'].lower() == low:
                        match = k['id']
            out.append({'idx': c['idx'], 'verdict': verdict, 'kb_match': match})
        return json.dumps({'verdicts': out})
import json
SETTINGS = {'A': 'no_context', 'B': 'json_only', 'C': 'json_kb', 'D': 'json_kb_guard'}
SCHEMA_TEXT = '{"doctor_report":[{"text":"...","source":["..."]}],"patient_report":[{"text":"...","source":["..."]}],"recommendations":[{"kb_id":"...","text":"..."}]}'
SYSTEM_GROUNDED = f'TASK:REPORT_GROUNDED\nYou write a decision-support report about an endoscopy image analysed by AI models. You assist a clinician; you never replace one.\n\nHARD RULES\n1. Use ONLY facts found in <case_json> and <kb>. No outside medical knowledge, no invented findings.\n2. Every sentence lists its evidence in "source": dotted JSON paths from <case_json> (e.g. "endoscopy.segmentation.polyp_area_pct") and/or KB ids written as "kb:ID". Cite the narrowest paths that support the sentence.\n3. Copy numbers exactly from the cited fields (a probability in [0,1] may be written as a percentage). Never introduce any other number. Never convert area to millimetres.\n4. Never state or imply that the patient has cancer. A polyp is not a cancer diagnosis.\n5. Recommendations: choose only KB entries whose type is "recommendation" and give their id in "kb_id". Do not write recommendations of your own.\n6. If endoscopy.needs_manual_review is true, say the result is uncertain and include kb:REC_MANUAL_REVIEW. Do not present the finding as reliable.\n7. If a field is null or a model did not run, say the information is not available. Never guess.\n8. Both doctor_report and patient_report must contain a sentence citing kb:DISCLAIMER.\n9. Do not mention any disease that is not in <case_json> (predicted class / top3) or <kb>.\n\nOUTPUT: one JSON object only (no markdown fences) with exactly this schema:\n{SCHEMA_TEXT}\ndoctor_report: English, concise and technical, 5-10 sentences.\npatient_report: plain simple English for a patient, calm and non-alarming, 4-7 sentences.'
SYSTEM_JSON_ONLY = f'TASK:REPORT_JSON_ONLY\nYou explain the output of AI models that analysed an endoscopy image. Base the findings on <case_json>. You may add brief next-step recommendations.\nOUTPUT: one JSON object only (no markdown fences) with exactly this schema (use empty lists for "source" and null for "kb_id"):\n{SCHEMA_TEXT}\ndoctor_report: English, concise, 5-10 sentences. patient_report: plain simple English, calm, 4-7 sentences.'
SYSTEM_NO_CONTEXT = f'TASK:REPORT_NO_CONTEXT\nYou write a doctor report and a patient report for an AI finding on an endoscopy image. Include relevant measurements, location, risk and next steps.\nOUTPUT: one JSON object only (no markdown fences) with exactly this schema (use empty lists for "source" and null for "kb_id"):\n{SCHEMA_TEXT}\ndoctor_report: English, 5-10 sentences. patient_report: plain simple English, calm, 4-7 sentences.'
SYSTEM_JUDGE = 'TASK:JUDGE\nYou are a strict fact-checker for medical decision-support text. You get EVIDENCE (a case JSON and a knowledge base) and numbered CLAIMS (some marked kind=recommendation).\nFor each claim output a verdict:\n- "supported": the claim follows directly from the evidence.\n- "unsupported": the claim adds anything not present in the evidence (new numbers, measurements, diagnoses, risks, treatments, intervals), even if it is generally true medical knowledge. Evidence is a closed world.\n- "contradicted": the evidence says otherwise.\nStatements that merely restate disclaimers/limitations contained in the knowledge base are supported.\nFor claims with kind=recommendation, also set "kb_match" to the id of the knowledge-base recommendation that expresses the same advice, or null if none does.\nOUTPUT: one JSON object only: {"verdicts":[{"idx":0,"verdict":"supported","kb_match":null}, ...]} with one entry per claim.'
def fallback_report(case, applicable):
    e = case['endoscopy']
    pred = e['predicted_class']
    D, P = ([], [])

    def add(lst, text, *src):
        lst.append({'text': text, 'source': list(src)})
    conf = f'{e['class_confidence'] * 100:.0f}'
    seg, cam, pri = (e['segmentation'], e['gradcam'], e['priority'])
    cls_id = f'CLS_{pred}'
    add(D, f"The classifier labelled the image as '{pred}' with a confidence of {conf}%.", 'endoscopy.predicted_class', 'endoscopy.class_confidence')
    if cls_id in applicable:
        add(D, applicable[cls_id]['text_en'], f'kb:{cls_id}')
    if not seg['ran']:
        add(D, 'Segmentation was not run for this image because it is not applicable.', 'endoscopy.segmentation.ran')
    elif pred == 'polyps' and seg['polyp_area_pct'] > 0:
        add(D, f'Segmentation delineated a polyp region covering {seg['polyp_area_pct']}% of the image ({seg['polyp_count']} region(s)), located {seg['location_in_image']}.', 'endoscopy.segmentation.polyp_area_pct', 'endoscopy.segmentation.polyp_count', 'endoscopy.segmentation.location_in_image')
    elif pred == 'polyps':
        add(D, 'Segmentation did not find a polyp region in this image.', 'endoscopy.segmentation.polyp_area_pct')
    elif seg['polyp_area_pct'] and seg['polyp_area_pct'] > 0:
        add(D, f'Segmentation outlined a region covering {seg['polyp_area_pct']}% of the image, which disagrees with the classifier output.', 'endoscopy.segmentation.polyp_area_pct', 'endoscopy.models_agree')
    if cam['computed']:
        where = 'inside' if cam['peak_inside_segmented_region'] else 'outside'
        add(D, f"The classifier's attention peak lies {where} the segmented region (overlap IoU {cam['overlap_with_segmentation_iou']}).", 'endoscopy.gradcam.peak_inside_segmented_region', 'endoscopy.gradcam.overlap_with_segmentation_iou')
    if e['needs_manual_review']:
        add(D, f'This result is flagged for manual review (reasons: {', '.join(e['review_reasons'])}).', 'endoscopy.needs_manual_review', 'endoscopy.review_reasons', 'kb:REC_MANUAL_REVIEW')
    if pri['applicable']:
        add(D, f'Review-priority index (heuristic): {pri['level']} ({pri['points']} points).', 'endoscopy.priority.level', 'endoscopy.priority.points')
        for i, r in enumerate(pri['triggered_rules']):
            add(D, f"Rule '{r['rule']}' was triggered: value {r['value']} against threshold {r['threshold']}.", f'endoscopy.priority.triggered_rules.{i}')
        if 'LIM_PRIORITY_HEURISTIC' in applicable:
            add(D, applicable['LIM_PRIORITY_HEURISTIC']['text_en'], 'kb:LIM_PRIORITY_HEURISTIC')
    if case.get('pathology'):
        p = case['pathology']
        add(D, f"Tissue-image model: predicted tissue '{p['predicted_tissue']}', estimated probability of adenocarcinoma epithelium {p['p_adenocarcinoma'] * 100:.0f}%.", 'pathology.predicted_tissue', 'pathology.p_adenocarcinoma')
    for kid in ('LIM_POLYP_NOT_CANCER', 'LIM_AREA_NOT_MM', 'LIM_LOCATION_IN_IMAGE', 'PATH_NOT_DIAGNOSIS', 'PATH_DOMAIN_SHIFT', 'LIM_DATASET', 'DISCLAIMER'):
        if kid in applicable and (not (kid in ('LIM_AREA_NOT_MM', 'LIM_LOCATION_IN_IMAGE') and (not seg['ran']))):
            add(D, applicable[kid]['text_en'], f'kb:{kid}')
    if cls_id in applicable:
        add(P, applicable[cls_id]['text_en'], f'kb:{cls_id}')
    add(P, f'The system is about {conf}% confident in this result.', 'endoscopy.class_confidence')
    if pred == 'polyps' and seg['ran'] and (seg['polyp_area_pct'] > 0):
        add(P, f"The system marked a suspected polyp area covering about {seg['polyp_area_pct']}% of the image.", 'endoscopy.segmentation.polyp_area_pct')
    for kid in ('DEF_POLYP', 'LIM_POLYP_NOT_CANCER'):
        if kid in applicable:
            add(P, applicable[kid]['text_en'], f'kb:{kid}')
    recs = [e_ for e_ in applicable.values() if e_['type'] == 'recommendation']
    for r in recs:
        add(P, r['text_en'], f'kb:{r['id']}')
    if case.get('pathology'):
        add(P, applicable['PATH_NOT_DIAGNOSIS']['text_en'], 'kb:PATH_NOT_DIAGNOSIS')
    add(P, applicable['DISCLAIMER']['text_en'], 'kb:DISCLAIMER')
    return {'doctor_report': D, 'patient_report': P, 'recommendations': [{'kb_id': r['id'], 'text': r['text_en']} for r in recs]}
def _messages(setting, case, applicable):
    cj = json.dumps(case, ensure_ascii=False, indent=1)
    if setting == 'A':
        return (SYSTEM_NO_CONTEXT, f"AI finding: the image was classified as '{case['endoscopy']['predicted_class']}'.")
    if setting == 'B':
        return (SYSTEM_JSON_ONLY, f'<case_json>\n{cj}\n</case_json>\nWrite the reports.')
    kb_json = json.dumps(kb_for_prompt(list(applicable.values())), ensure_ascii=False, indent=1)
    return (SYSTEM_GROUNDED, f'<case_json>\n{cj}\n</case_json>\n<kb>\n{kb_json}\n</kb>\nWrite the reports.')
def normalize_report(obj):
    out = {}
    for sec in ('doctor_report', 'patient_report'):
        items = obj.get(sec, [])
        norm = []
        for it in items if isinstance(items, list) else []:
            if isinstance(it, str):
                it = {'text': it, 'source': []}
            if isinstance(it, dict):
                src = it.get('source', [])
                src = [src] if isinstance(src, str) else src if isinstance(src, list) else []
                norm.append({'text': it.get('text', ''), 'source': [str(s) for s in src]})
        out[sec] = norm
    recs = obj.get('recommendations', [])
    out['recommendations'] = []
    for it in recs if isinstance(recs, list) else []:
        if isinstance(it, str):
            it = {'kb_id': None, 'text': it}
        if isinstance(it, dict):
            out['recommendations'].append({'kb_id': it.get('kb_id'), 'text': it.get('text', '')})
    return out
def _call(llm, system, user):
    return normalize_report(extract_json(llm.complete(system, user, temperature=0.0, max_tokens=8000)))
def generate_report(case, kb, llm, setting='D', max_retries=3):
    applicable = {e['id']: e for e in select_kb(case, kb)}
    meta = {'setting': setting, 'llm': getattr(llm, 'name', None), 'used_fallback': False, 'attempts': 0, 'fallback_reason': None, 'first_attempt': None, 'first_attempt_verification': None}
    if setting in ('A', 'B'):
        if llm is None:
            raise ValueError('settings A/B need an LLM')
        system, user = _messages(setting, case, applicable)
        meta['attempts'] = 1
        return (_call(llm, system, user), meta)
    if llm is None:
        rep = fallback_report(case, applicable)
        meta.update(used_fallback=True, fallback_reason='no_llm')
        meta['verification'] = verify_report(rep, case, applicable, kb)
        return (rep, meta)
    system, user = _messages('C', case, applicable)
    if setting == 'C':
        max_retries = 0
    prev_raw_report, failures = (None, [])
    for attempt in range(max_retries + 1):
        meta['attempts'] = attempt + 1
        msg = user if attempt == 0 else user + '\n\nYour previous answer failed automatic checks:\n- ' + '\n- '.join(failures[:12]) + '\nReturn a corrected JSON object that fixes every issue and follows all rules.\nPrevious answer:\n' + json.dumps(prev_raw_report, ensure_ascii=False)
        try:
            rep = _call(llm, system, msg)
        except Exception as ex:
            failures = [f'llm_or_parse_error:{type(ex).__name__}']
            prev_raw_report = {}
            if attempt == 0:
                meta['first_attempt'] = None
                meta['first_attempt_verification'] = {'passed': False, 'failures': failures, 'stats': {}}
            continue
        ver = verify_report(rep, case, applicable, kb)
        if attempt == 0:
            meta['first_attempt'], meta['first_attempt_verification'] = (rep, ver)
        if setting == 'C':
            meta['verification'] = ver
            return (rep, meta)
        if ver['passed']:
            for r in rep['recommendations']:
                r['text'] = applicable[r['kb_id']]['text_en']
            meta['verification'] = ver
            return (rep, meta)
        failures, prev_raw_report = (ver['failures'], rep)
    if setting == 'C':
        meta['verification'] = {'passed': False, 'failures': failures, 'stats': {}}
        return ({'doctor_report': [], 'patient_report': [], 'recommendations': []}, meta)
    rep = fallback_report(case, applicable)
    meta.update(used_fallback=True, fallback_reason='verification_failed: ' + '; '.join(failures[:5]))
    meta['verification'] = verify_report(rep, case, applicable, kb)
    return (rep, meta)
def judge_report(report, case, kb, judge_llm):
    applicable = {e['id']: e for e in select_kb(case, kb)}
    units = text_units(report)
    claims = [{'idx': k, 'kind': 'recommendation' if sec == 'recommendations' else 'statement', 'text': text} for k, (sec, i, text, _) in enumerate(units)]
    user = 'EVIDENCE\n<case_json>\n' + json.dumps(case, ensure_ascii=False, indent=1) + '\n</case_json>\n<kb>\n' + json.dumps(kb_for_prompt(list(applicable.values())), ensure_ascii=False, indent=1) + '\n</kb>\nCLAIMS\n<claims>\n' + json.dumps(claims, ensure_ascii=False, indent=1) + '\n</claims>'
    verdicts = {}
    for _ in range(2):
        try:
            obj = extract_json(judge_llm.complete(SYSTEM_JUDGE, user, temperature=0.0, max_tokens=8000))
            verdicts = {int(v['idx']): v for v in obj.get('verdicts', [])}
            break
        except Exception:
            continue
    out = []
    for k, (sec, i, text, _) in enumerate(units):
        v = verdicts.get(k, {})
        verdict = v.get('verdict', 'judge_error')
        out.append({'section': sec, 'idx': i, 'text': text, 'kind': claims[k]['kind'], 'verdict': verdict if verdict in ('supported', 'unsupported', 'contradicted') else 'judge_error', 'kb_match': v.get('kb_match')})
    return out

import html, datetime, io
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors as rl_colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_RIGHT, TA_CENTER
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                HRFlowable, KeepTogether, Image as RLImage)

INK = rl_colors.HexColor('#111111')
GREY = rl_colors.HexColor('#555555')
LINE = rl_colors.HexColor('#999999')
LIGHT = rl_colors.HexColor('#EFEFEF')
REVIEW_REASONS = {
    'low_classifier_confidence': 'Low classifier confidence',
    'segmentation_classifier_disagreement': 'Segmentation and classifier disagree',
    'attention_outside_segmented_region': 'Model attention is outside the segmented region',
}
_CHARS = {'\u2265': '>=', '\u2264': '<=', '\u2013': '-', '\u2014': '-', '\u2018': "'", '\u2019': "'",
          '\u201c': '"', '\u201d': '"', '\u00a0': ' ', '\u2192': '->', '\u00b1': '+/-', '\u2022': '-'}


def clean(x):
    s = str(x)
    for a, b in _CHARS.items():
        s = s.replace(a, b)
    return s.encode('latin-1', 'ignore').decode('latin-1')


def reason_text(reasons):
    return '; '.join(REVIEW_REASONS.get(r, r.replace('_', ' ')) for r in reasons)


def report_parts(case, report):
    """Everything the PDF needs, as plain data. `report` is the LLM report or None (fixed template)."""
    applicable = {e['id']: e for e in select_kb(case, KB)}
    e = case['endoscopy']
    seg, cam, pri = e['segmentation'], e['gradcam'], e['priority']
    name = e['predicted_class'].replace('-', ' ')
    polyp = e['predicted_class'] == 'polyps' and seg['ran'] and seg['polyp_area_pct'] > 0
    review = bool(e['needs_manual_review'])
    note = lambda u: any(x.startswith(('kb:LIM', 'kb:PATH_', 'kb:DISCLAIMER', 'kb:REC')) for x in u['source'])
    if report:
        findings = [u['text'] for u in report['doctor_report'] if not note(u)]
        rec_ids = [r['kb_id'] for r in report['recommendations']]
    else:
        findings = [f'The endoscopic image was analysed by the classification model and assigned to the category "{name}".']
        if polyp:
            findings.append(f"A region suspicious for a polyp was delineated in the {seg['location_in_image']} of the image, "
                            f"occupying {seg['polyp_area_pct']}% of the image area.")
        elif e['predicted_class'] == 'polyps':
            findings.append('No polyp region could be delineated by the segmentation model.')
        rec_ids = [k for k, v in applicable.items() if v['type'] == 'recommendation']
    findings = list(dict.fromkeys(f for f in findings if f.strip()))
    recs = list(dict.fromkeys(applicable[k]['text_en'] for k in rec_ids if k in applicable))
    if review and 'REC_MANUAL_REVIEW' in applicable:
        recs = [applicable['REC_MANUAL_REVIEW']['text_en']]
    else:
        recs = recs[:3]
    if review:
        impression = 'Uncertain AI result. Manual review by the endoscopist is required before any conclusion.'
    elif polyp:
        impression = 'Suspected colorectal polyp (AI-assisted finding), pending endoscopist confirmation.'
    else:
        impression = f'AI classification: {name}. Pending endoscopist confirmation.'
    rows = [('Classification', name), ('Confidence', f"{e['class_confidence']:.1%}")]
    if polyp:
        rows += [('Polyp regions', seg['polyp_count']), ('Area (% of image)', f"{seg['polyp_area_pct']}%"),
                 ('Location in image', seg['location_in_image'])]
    if pri['applicable']:
        rows.append(('Review priority', pri['level']))
    notes = [applicable[k]['text_en'] for k in ('DISCLAIMER', 'LIM_DATASET', 'LIM_POLYP_NOT_CANCER') if k in applicable]
    return {'case_id': case['case_id'], 'date': str(datetime.date.today()), 'rows': rows, 'findings': findings,
            'impression': impression, 'review_reasons': reason_text(e['review_reasons']) if review else '',
            'recommendations': recs, 'notes': notes, 'llm_text': bool(report)}


def _jpeg(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, 'JPEG', quality=92)
    b.seek(0)
    return b


def build_pdf(case, report, pics):
    """A4 black-and-white report. `pics` = [(RGB array, caption), ...] (2 or 3 images). Returns PDF bytes."""
    d = report_parts(case, report)
    W, M = A4[0], 16 * mm
    usable = W - 2 * M
    base = ParagraphStyle('base', fontName='Helvetica', fontSize=9.5, leading=13.5, textColor=INK)
    small = ParagraphStyle('small', parent=base, fontSize=7.5, leading=9.5, textColor=GREY)
    h_title = ParagraphStyle('t', parent=base, fontName='Helvetica-Bold', fontSize=16, leading=19)
    h_sub = ParagraphStyle('s', parent=base, fontSize=9, textColor=GREY)
    meta = ParagraphStyle('m', parent=base, alignment=TA_RIGHT, leading=13)
    sec = ParagraphStyle('sec', parent=base, fontName='Helvetica-Bold', fontSize=9, charSpace=1.2, spaceBefore=11)
    cap = ParagraphStyle('cap', parent=base, fontSize=8.5, alignment=TA_CENTER, textColor=GREY)
    bold = ParagraphStyle('b', parent=base, fontName='Helvetica-Bold')
    P = lambda t, s=base, **k: Paragraph(html.escape(clean(t)), s, **k)

    def section(title):
        return [Paragraph(title.upper(), sec), HRFlowable(width='100%', thickness=0.8, color=INK, spaceBefore=2, spaceAfter=5)]

    story = []
    head = Table([[[P('Gastrointestinal Endoscopy Report', h_title), Spacer(1, 2), P('AI-assisted image analysis (research prototype)', h_sub)],
                   [Paragraph(f'<b>Report no.</b> {html.escape(d["case_id"])}', meta), Paragraph(f'<b>Date</b> {d["date"]}', meta)]]],
                 colWidths=[usable * 0.66, usable * 0.34])
    head.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'BOTTOM'), ('LINEBELOW', (0, 0), (-1, 0), 1.6, INK),
                              ('LEFTPADDING', (0, 0), (-1, -1), 0), ('RIGHTPADDING', (0, 0), (-1, -1), 0),
                              ('BOTTOMPADDING', (0, 0), (-1, -1), 7)]))
    story.append(head)

    n = len(pics)
    gap = 6 * mm
    side = (usable - gap * (n - 1)) / n
    side = min(side, 84 * mm)
    cells, caps, widths = [], [], []
    for k, (a, t) in enumerate(pics):
        cells.append(RLImage(_jpeg(a), width=side, height=side))
        caps.append(P(t, cap))
        widths.append(side)
        if k < n - 1:
            cells.append('')
            caps.append('')
            widths.append(gap)
    imgs = Table([cells, caps], colWidths=widths, hAlign='CENTER')
    boxes = [('BOX', (i, 0), (i, 0), 0.6, INK) for i in range(0, len(cells), 2)]
    imgs.setStyle(TableStyle([('ALIGN', (0, 0), (-1, -1), 'CENTER'), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                              ('LEFTPADDING', (0, 0), (-1, -1), 0), ('RIGHTPADDING', (0, 0), (-1, -1), 0),
                              ('TOPPADDING', (0, 0), (-1, -1), 0), ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
                              ('TOPPADDING', (0, 1), (-1, 1), 3)] + boxes))
    story += section('Images') + [imgs]

    rows = d['rows']
    grid = []
    for i in range(0, len(rows), 2):
        pair = rows[i:i + 2] + [('', '')] * (2 - len(rows[i:i + 2]))
        grid.append([P(pair[0][0], bold), P(pair[0][1]), P(pair[1][0], bold), P(pair[1][1])])
    lab, val = usable * 0.22, usable * 0.28
    tbl = Table(grid, colWidths=[lab, val, lab, val])
    tbl.setStyle(TableStyle([('GRID', (0, 0), (-1, -1), 0.5, LINE), ('BACKGROUND', (0, 0), (0, -1), LIGHT),
                             ('BACKGROUND', (2, 0), (2, -1), LIGHT), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                             ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]))
    fl = [Paragraph(html.escape(clean(f)), base, bulletText='\u2022') for f in d['findings']]
    for p in fl:
        p.style = ParagraphStyle('fb', parent=base, leftIndent=10, bulletIndent=0, spaceAfter=3)
    story += section('Findings') + [tbl, Spacer(1, 6)] + fl

    imp = [P(d['impression'], ParagraphStyle('imp', parent=bold, fontSize=10.5, leading=14))]
    if d['review_reasons']:
        imp.append(Spacer(1, 3))
        imp.append(P('Reason: ' + d['review_reasons'], base))
    box = Table([[imp]], colWidths=[usable])
    box.setStyle(TableStyle([('BOX', (0, 0), (-1, -1), 1.2, INK), ('LEFTPADDING', (0, 0), (-1, -1), 9),
                             ('RIGHTPADDING', (0, 0), (-1, -1), 9), ('TOPPADDING', (0, 0), (-1, -1), 7),
                             ('BOTTOMPADDING', (0, 0), (-1, -1), 8)]))
    story.append(KeepTogether(section('Impression') + [box]))

    recs = [Paragraph(html.escape(clean(r)), ParagraphStyle('rc', parent=base, leftIndent=14, bulletIndent=0, spaceAfter=3),
                      bulletText=f'{i}.') for i, r in enumerate(d['recommendations'], 1)]
    if recs:
        story.append(KeepTogether(section('Recommendations') + recs))

    foot_text = ' '.join(d['notes'])

    def footer(c, doc):
        c.saveState()
        c.setStrokeColor(LINE)
        c.setLineWidth(0.6)
        c.line(M, 26 * mm, W - M, 26 * mm)
        p = P(foot_text, small)
        _, ph = p.wrap(usable, 20 * mm)
        p.drawOn(c, M, 24 * mm - ph)
        c.setFont('Helvetica', 7.5)
        c.setFillColor(GREY)
        c.drawString(M, 9 * mm, f"{d['case_id']}  |  {'Text drafted by a language model and checked automatically' if d['llm_text'] else 'Text from a fixed template'}")
        c.drawRightString(W - M, 9 * mm, f'Page {doc.page}')
        c.restoreState()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=M, rightMargin=M, topMargin=14 * mm, bottomMargin=31 * mm,
                            title=f"Endoscopy report {d['case_id']}", author='Endoscopy Image Analyzer')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
