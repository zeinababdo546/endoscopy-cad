# Endoscopy Image Analysis (GI CAD System)

An AI-assisted Computer-Aided Diagnosis (CAD) Dashboard for gastrointestinal endoscopy image analysis, combining multi-class classification, polyp segmentation, Grad-CAM visual explanations, and grounded medical report generation (`HTML` and `Markdown` export).

---

## Live Demo

* **Streamlit App:** [https://endoscopy-scanner.streamlit.app/](https://endoscopy-scanner.streamlit.app/)
  
1. **Image Upload & Inference (`streamlit_app.py`):**
   * Accepts endoscopic images (`.png`, `.jpg`, `.jpeg`).
   * Runs an **EfficientNet-B0** classifier (`cls_model.pt`) to predict the endoscopic class and confidence score, with validation-based confidence thresholding (`uncertain` when below threshold).
   * Generates a **Grad-CAM** heatmap over the classifier's target convolutional layer to highlight salient image regions.
   * Selectively runs a **U-Net (`ResNet-34`)** segmentation model (`seg_model.pt`) when the predicted class is `polyps` (and confidence meets the threshold), filtering connected components by minimum area (`MIN_AREA = 0.01`) and computing region count, image-area percentage, and grid location (`upper/middle/lower` + `left/center/right`).
     
2. **Grounded Medical Report Generation (`report_rag.py` + `knowledge_base.json`):**
   * Builds structured `FACTS` from model outputs and retrieves class reference entry from `knowledge_base.json`.
   * Uses Gemini (`GEMINI_API_KEY`, optional `GEMINI_MODEL`) when available, or falls back safely to a deterministic template report when offline, unconfigured, or when verification flags unsupported numbers, restricted terms, missing sections, or inconsistencies.
   * Renders a styled HTML report preview inside Streamlit and allows downloading `.html` and `.md` reports.


---

## Running Locally

```bash
git clone [https://github.com/zeinababdo546/endoscopy-cad.git](https://github.com/zeinababdo546/endoscopy-cad.git)
cd endoscopy-cad
pip install -r requirements.txt
streamlit run streamlit_app.py
