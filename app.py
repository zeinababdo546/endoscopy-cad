import datetime
import streamlit as st
from core import *

st.set_page_config(page_title='Endoscopy Image Analyzer', layout='wide')

FALLBACK_WHY = {'no_llm': 'No API key found in Streamlit Secrets (OPENAI_API_KEY).'}


@st.cache_resource
def get_llm():
    try:
        key = st.secrets['OPENAI_API_KEY']
    except Exception:
        return None
    try:
        model = st.secrets['GEMINI_MODEL']
    except Exception:
        model = 'gemini-4-hydrogen'
    from openai import OpenAI
    client = OpenAI(api_key=key, base_url='https://generativelanguage.googleapis.com/v1beta/openai/', max_retries=1, timeout=120)

    class Gemini:
        name = model

        def complete(self, system, user, temperature=0.0, max_tokens=8000):
            r = client.chat.completions.create(model=self.name, temperature=temperature, max_tokens=max_tokens,
                                               messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}])
            return r.choices[0].message.content

    return Gemini()


def preview(pdf_bytes):
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(pdf_bytes)
        return [pdf[i].render(scale=1.5).to_pil() for i in range(len(pdf))]
    except Exception:
        return []


def run(img):
    llm = get_llm()
    case, art = analyze(img, datetime.datetime.now().strftime('R%Y%m%d-%H%M%S'))
    rep, meta = generate_report(case, KB, llm, setting='D', max_retries=1)
    used = None if meta['used_fallback'] else rep
    pics = [(art['image'], 'Original'), (overlay_heatmap(art['image'], art['cam']), 'Grad-CAM')]
    if art['mask'] is not None and art['mask'].sum() > 0:
        pics.append((overlay_mask(art['image'], art['mask']), 'Segmentation'))
    e = case['endoscopy']
    seg = e['segmentation']
    values = [['Class', e['predicted_class']], ['Confidence', f"{e['class_confidence']:.1%}"]]
    if seg['polyp_count']:
        values += [['Polyp area %', seg['polyp_area_pct']], ['Polyp count', seg['polyp_count']], ['Location', seg['location_in_image']]]
    if e['priority']['applicable']:
        values.append(['Priority', e['priority']['level']])
    values.append(['Manual review', reason_text(e['review_reasons']) if e['needs_manual_review'] else 'Not required'])
    pdf = build_pdf(case, used, pics)
    why = None
    if meta['used_fallback']:
        r = meta['fallback_reason'] or ''
        why = FALLBACK_WHY.get(r, r)
    return case['case_id'], pics, [[k, str(v)] for k, v in values], pdf, why


st.title('Endoscopy Image Analyzer')
st.caption('Upload an endoscopy image to get an AI-assisted analysis and a downloadable report. Research prototype, not a diagnosis.')
upload = st.file_uploader('Endoscopy image', type=['jpg', 'jpeg', 'png'])
if upload and st.button('Analyze', type='primary'):
    with st.spinner('Analyzing...'):
        st.session_state['result'] = (upload.name, run(Image.open(upload).convert('RGB')))

if upload and st.session_state.get('result', ('',))[0] == upload.name:
    case_id, pics, values, pdf, why = st.session_state['result'][1]
    for col, (a, t) in zip(st.columns(3), pics):
        col.image(a, caption=t)
    st.table([{'Item': k, 'Value': v} for k, v in values])
    if why:
        st.warning('The report text came from a fixed template instead of the language model.')
        with st.expander('Why?'):
            st.code(why)
    st.download_button('Download report (PDF)', pdf, file_name=case_id + '.pdf', mime='application/pdf', type='primary')
    pages = preview(pdf)
    if pages:
        with st.expander('Report preview', expanded=True):
            for p in pages:
                st.image(p, use_container_width=True)
