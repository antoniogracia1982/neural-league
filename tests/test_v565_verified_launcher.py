"""Verifica que el iniciador NUNCA abra el HTML de una versión anterior."""
from unittest.mock import MagicMock
import inicio_verificado as launcher


def test_servidor_antiguo_no_abre_navegador(monkeypatch):
    monkeypatch.setenv('BTC_PORT', '8501')
    monkeypatch.setattr(launcher, 'port_busy', lambda port: True)
    monkeypatch.setattr(launcher, 'current_server', lambda port: {'version':'5.6.3'})
    opened = []
    monkeypatch.setattr(launcher.webbrowser, 'open', opened.append)
    assert launcher.main() == 3
    assert opened == []


def test_servidor_instalacion_actual_abre_sin_duplicar(monkeypatch):
    monkeypatch.setenv('BTC_PORT', '8502')
    monkeypatch.setattr(launcher, 'port_busy', lambda port: True)
    monkeypatch.setattr(launcher, 'current_server', lambda port: {
        'ui_revision':launcher.REV,'installation_id':launcher.INSTALL_ID})
    opened = []
    monkeypatch.setattr(launcher.webbrowser, 'open', opened.append)
    assert launcher.main() == 0
    assert opened and opened[0].startswith('http://127.0.0.1:8502/')


def test_inicio_libre_solo_abre_despues_de_verificar_identidad(monkeypatch):
    monkeypatch.setenv('BTC_PORT', '8502')
    monkeypatch.setattr(launcher, 'port_busy', lambda port: False)
    replies = iter([None, {'ui_revision':launcher.REV,'installation_id':launcher.INSTALL_ID}])
    monkeypatch.setattr(launcher, 'current_server', lambda port: next(replies))
    monkeypatch.setattr(launcher.time, 'sleep', lambda value: None)
    proc = MagicMock()
    proc.poll.return_value = None
    proc.wait.return_value = 0
    popen = MagicMock(return_value=proc)
    monkeypatch.setattr(launcher.subprocess, 'Popen', popen)
    opened=[]
    monkeypatch.setattr(launcher.webbrowser, 'open', opened.append)
    assert launcher.main() == 0
    assert opened and ':8502/' in opened[0]
    assert popen.call_args.kwargs['env']['BTC_PORT'] == '8502'
