import httpx
import pytest

from scripts import run_remote


def test_env_is_server_only_literal_and_explicit_environment_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(run_remote.os, "environ", {
        name: value for name, value in run_remote.os.environ.items() if not name.startswith("VOICE_LAB_")})
    env = tmp_path / ".env"
    env.write_text('VOICE_LAB_REMOTE_URL=http://localhost:9000/v1\n'
                   'VOICE_LAB_REMOTE_API_KEY="test-${LITERAL}-value"\n'
                   'VOICE_LAB_REMOTE_REASONING=\n'
                   'VOICE_LAB_REMOTE_MODEL=from-file\n')
    monkeypatch.setenv("VOICE_LAB_REMOTE_MODEL", "explicit-model")
    settings = run_remote.load_settings(env)
    assert settings.model == "explicit-model"
    assert settings.api_key == "test-${LITERAL}-value"
    assert settings.reasoning_effort == ""
    assert settings.api_key not in repr(settings)


def test_model_list_uses_configured_api_and_does_not_echo_error_body(monkeypatch):
    from voice_lab.remote import RemoteSettings
    original = httpx.Client
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"data": [{"id": "model-a"}, {"id": "model-b"}]})

    monkeypatch.setattr(httpx, "Client", lambda **kw: original(**kw, transport=httpx.MockTransport(handle)))
    settings = RemoteSettings("http://localhost:9000/v1", api_key="test-only-secret")
    assert run_remote.list_models(settings) == ["model-a", "model-b"]
    assert str(requests[0].url) == "http://localhost:9000/v1/models"
    assert requests[0].headers["Authorization"] == "Bearer test-only-secret"
    monkeypatch.setattr(httpx, "Client", lambda **kw: original(**kw, transport=httpx.MockTransport(
        lambda req: httpx.Response(401, text="test-only-secret"))))
    with pytest.raises(RuntimeError, match="HTTP 401") as error:
        run_remote.list_models(settings)
    assert "test-only-secret" not in str(error.value)


def test_check_api_does_not_load_speech_models(monkeypatch, capsys):
    from voice_lab.remote import RemoteEngine, RemoteSettings
    monkeypatch.setattr(run_remote, "load_settings", lambda: RemoteSettings("http://localhost:9000/v1"))
    monkeypatch.setattr(RemoteEngine, "load", lambda _: pytest.fail("must not load speech"))
    monkeypatch.setattr(RemoteEngine, "check_api", lambda self: setattr(self, "remote_model", "test-model"))
    assert run_remote.main(["--check-api"]) == 0
    assert "test-model" in capsys.readouterr().out


def test_busy_port_is_reported_without_starting_or_stopping_server(monkeypatch, capsys):
    from voice_lab.remote import RemoteEngine, RemoteSettings
    monkeypatch.setattr(run_remote, "load_settings", lambda: RemoteSettings("http://localhost:9000/v1"))
    monkeypatch.setattr(RemoteEngine, "check_api", lambda _: None)
    with run_remote.socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        assert run_remote.main(["--port", str(port)]) == 1
        assert "занят" in capsys.readouterr().err
