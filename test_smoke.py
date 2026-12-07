"""Smoke test for Agri Doctor core pipeline."""
import sys, io, os
sys.path.insert(0, '.')
os.environ['LLM_PROVIDER'] = 'mock'

from config import get_config, reset_config_cache
reset_config_cache()
cfg = get_config()
assert cfg.is_mock_mode, "Expected mock mode"
print(f"[1] Config OK: provider={cfg.llm_provider}")

from PIL import Image
from utils.image_utils import validate_image, prepare_image

img = Image.new('RGB', (300, 300), color=(34, 139, 34))
buf = io.BytesIO()
img.save(buf, format='PNG')
img_bytes = buf.getvalue()

val = validate_image(img_bytes)
assert val.valid, f"Image should be valid: {val.error_message}"
print(f"[2] Image validation OK: {val.width}x{val.height} {val.format}")

encoded = prepare_image(img_bytes)
assert encoded.mime_type == "image/jpeg"
assert len(encoded.base64_string) > 0
print(f"[3] Image prepare OK: {len(encoded.base64_string)} b64 chars")

# Test invalid image
bad_val = validate_image(b'notanimage')
assert not bad_val.valid, "Bad bytes should be invalid"
print(f"[4] Invalid image rejected: {bad_val.error_message}")

# Test tiny image
tiny = Image.new('RGB', (50, 50))
tbuf = io.BytesIO()
tiny.save(tbuf, format='PNG')
small_val = validate_image(tbuf.getvalue())
assert not small_val.valid, "Tiny image should be rejected"
print(f"[5] Small image rejected: {small_val.error_message}")

from database.db_manager import DatabaseManager
from database.models import Session
db = DatabaseManager(':memory:')
sess = Session(llm_provider='mock', text_model='mock', vision_model='mock')
db.save_session(sess)
recent = db.get_recent_sessions()
assert len(recent) == 1
print(f"[6] DB OK: {len(recent)} session saved and retrieved")

from utils.llm_client import LLMClient, MockProvider
client = LLMClient(provider=MockProvider())
resp_text = client.generate_text('advisory prompt for farmer', system_prompt='system')
assert resp_text.is_mock
assert len(resp_text.text) > 0
print(f"[7] Mock text OK: {len(resp_text.text)} chars")

resp_vision = client.analyze_image(encoded.base64_string, 'image/jpeg', 'diagnose crop')
assert resp_vision.is_mock
assert 'disease_name' in resp_vision.text
print(f"[8] Mock vision OK: contains disease_name JSON field")

from agents.supervisor_agent import SupervisorAgent
sup = SupervisorAgent(llm_client=client, db_manager=db)
steps = []
def cb(step, total, msg):
    steps.append(f"{step}/{total}")

report = sup.run(
    image_bytes=img_bytes,
    image_mime='image/jpeg',
    image_hash='abc123',
    image_size_bytes=len(img_bytes),
    user_query='Please diagnose this crop',
    crop_type='Tomato',
    location='Nairobi, Kenya',
    progress_callback=cb
)

assert report.success, f"Pipeline should succeed: {report.error_message}"
assert report.diagnosis is not None
assert report.advisory is not None
assert report.research is not None
assert report.safety is not None
assert len(report.downloadable_text) > 500
assert report.evaluation_metadata.get('provider') == 'mock'

disease = report.diagnosis.get('disease_name', '')
assert 'Mock' in disease or 'Blight' in disease, f"Unexpected disease: {disease}"

advisory_actions = report.advisory.get('immediate_actions', [])
assert len(advisory_actions) > 0, "Advisory should have immediate actions"

research_type = report.research.get('pathogen_type', '')
assert research_type == 'fungal', f"Research pathogen_type={research_type}"

safety_approved = report.safety.get('safety_approved', False)
assert safety_approved, "Safety should approve mock output"

print(f"[9] Full pipeline OK: success={report.success}")
print(f"    disease={disease}")
print(f"    actions={len(advisory_actions)}")
print(f"    research_type={research_type}")
print(f"    safety_approved={safety_approved}")
print(f"    report_len={len(report.downloadable_text)} chars")
print(f"    eval_meta={report.evaluation_metadata}")

from ui.report_exporter import generate_txt_report, generate_filename
txt = generate_txt_report(report.downloadable_text)
fname = generate_filename(report.session_id)
assert len(txt) > 0
assert fname.endswith('.txt')
print(f"[10] Report export OK: {len(txt)} bytes, file={fname}")

# Check metrics were saved to DB
metrics = db.get_all_metrics()
assert len(metrics) > 0, "Metrics should be saved"
print(f"[11] Metrics saved: {len(metrics)} metric rows")

sessions = db.get_recent_sessions()
assert len(sessions) >= 1
print(f"[12] Sessions in DB: {len(sessions)}")

print()
print("=== ALL SMOKE TESTS PASSED ===")
