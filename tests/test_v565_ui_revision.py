"""Regresión de configuración visible frente a caché/servidor obsoleto."""
from fastapi.testclient import TestClient
import app


def test_portada_usa_build_js_y_no_cache():
    c=TestClient(app.app)
    page=c.get('/')
    assert page.status_code==200
    assert 'no-store' in page.headers['cache-control']
    assert f'/static/dashboard.js?build={app.UI_BUILD}' in page.text
    assert 'id="labUiRevision"' in page.text


def test_js_nuevo_siempre_incluye_timeframe_y_fracciones():
    c=TestClient(app.app)
    r=c.get('/static/dashboard.js?build='+app.UI_BUILD)
    assert r.status_code==200
    assert 'no-store' in r.headers['cache-control']
    for key in ('interval','lab_neural_fraction','lab_symbolic_fraction'):
        assert f"'{key}'" in r.text
    assert 'Temporalidad' in r.text


def test_servidor_expone_revision_igual_a_js():
    c=TestClient(app.app)
    info=c.get('/api/ui-version').json()
    assert info['ui_revision']=='1.0.0'
    assert info['build']==app.UI_BUILD
    assert info['installation_id']==app.INSTALL_ID
    assert info['required_laboratory_fields'][:3]==['interval','lab_neural_fraction','lab_symbolic_fraction']


def test_configuracion_api_incluye_controles_nuevos():
    c=TestClient(app.app)
    result=c.get('/api/laboratory/config')
    assert result.status_code==200
    cfg=result.json()
    assert cfg['interval'] in ('5m','15m','30m','1h','4h','8h','1d','1w')
    assert 0<=cfg['lab_neural_fraction']<=1
    assert 0<=cfg['lab_symbolic_fraction']<=1
