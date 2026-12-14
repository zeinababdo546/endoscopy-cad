import base64, io, datetime
import streamlit as st
from core import *

st.set_page_config(page_title='Endoscopy CAD', layout='wide')

@st.cache_resource
def get_llm():
    try:
        key = st.secrets['OPENAI_API_KEY']
    except Exception:
        return None
    from openai import OpenAI
    client = OpenAI(
        api_key=key,
        base_url=st.secrets.get('OPENAI_BASE_URL', 'https://generativelanguage.googleapis.com/v1beta/openai/'),
        max_retries=1,
        timeout=60
    )
    model_name = st.secrets.get('CAD_LLM_MODEL', 'gemini-2.0-flash')

    class Gemini:
        name = model_name

        def complete(self, system, user, temperature=0.0, max_tokens=8000):
            r = client.chat.completions.create(
                model=self.name,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
            )
            return r.choices[0].message.content

    return Gemini()

def data_uri(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, 'JPEG')
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()

def run(img):
    llm = get_llm()
    case, art = analyze(img, datetime.datetime.now().strftime('R%Y%m%d-%H%M%S'))
    rep, meta = generate_report(case, KB, llm, setting='D', max_retries=1)
    used = None if meta['used_fallback'] else rep
    pics = [(art['image'], 'Original'), (overlay_heatmap(art['image'], art['cam']), 'Grad-CAM')]
    if art['mask'] is not None and art['mask'].sum() > 0:
        pics.append((overlay_mask(art['image'], art['mask']), 'Segmentation'))
    figs = ''.join(
        f'<figure style="margin:4px;display:inline-block;width:31%"><img src="{data_uri(a)}" style="width:100%"><figcaption>{t}</figcaption></figure>'
        for a, t in pics
    )
    page = STYLE + render(case, used).replace('<h2>Impression</h2>', '<h2>Images</h2>' + figs + '<h2>Impression</h2>', 1)
    e = case['endoscopy']
    seg = e['segmentation']
    report_source = f"Fixed template ({meta.get('fallback_reason')})" if used is None else llm.name
    values = [
        ['Class', e['predicted_class']],
        ['Confidence', f"{e['class_confidence']:.1%}"]
    ]
    values += [[f"Top: {d['class']}", f"{d['prob']:.1%}"] for d in e['top3']]
    values += [
        ['Polyp area %', str(seg['polyp_area_pct'])],
        ['Polyp count', str(seg['polyp_count'])],
        ['Location', str(seg['location_in_image'])],
        ['Grad-CAM IoU', str(e['gradcam']['overlap_with_segmentation_iou'])],
        ['Priority', e['priority']['level']],
        ['Manual review', ', '.join(e['review_reasons']) or 'No'],
        ['Report text', report_source]
    ]
    return case['case_id'], pics, values, page

st.title('Endoscopy CAD Demo')
st.caption('Research prototype, not a diagnosis.')
upload = st.file_uploader('Endoscopy image', type=['jpg', 'jpeg', 'png'])
if upload and st.button('Analyze', type='primary'):
    with st.spinner('Analyzing...'):
        st.session_state['result'] = (upload.name, run(Image.open(upload).convert('RGB')))

if upload and st.session_state.get('result', ('',))[0] == upload.name:
    case_id, pics, values, page = st.session_state['result'][1]
    for col, (a, t) in zip(st.columns(3), pics):
        col.image(a, caption=t)
    st.table([{'Item': k, 'Value': v} for k, v in values])
    st.download_button('Download report', page, file_name=case_id + '.html', mime='text/html')
    st.iframe(page, height=1100)
