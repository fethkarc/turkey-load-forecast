"""Geçici kesintide yeniden deneme (bkz. http.py). Ağa çıkmaz, beklemez."""
import pytest
import requests

from load_forecast import http
from load_forecast.epias import EpiasClient


class FakeResponse:
    def __init__(self, status, text="", headers=None):
        self.status_code, self.text, self.headers = status, text, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeSession:
    """Sırayla verilen yanıtları döndürür; hata nesnesiyse fırlatır."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def get(self, url, **kwargs):
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    post = get


@pytest.fixture
def waits(monkeypatch):
    recorded = []
    monkeypatch.setattr(http.time, "sleep", recorded.append)
    return recorded


def test_recovers_from_dropped_connection_and_server_error(waits):
    session = FakeSession(requests.ConnectionError(), requests.Timeout(), FakeResponse(503), FakeResponse(200))
    assert http.send(session, "get", "x").status_code == 200
    assert waits == [5, 10, 20]


def test_respects_retry_after(waits):
    http.send(FakeSession(FakeResponse(429, headers={"Retry-After": "7"}), FakeResponse(200)), "get", "x")
    assert waits == [7]


def test_gives_up_after_last_attempt(waits):
    session = FakeSession(*[requests.Timeout()] * 3)
    with pytest.raises(requests.Timeout):
        http.send(session, "get", "x", attempts=3)
    assert session.calls == 3


def test_login_retries_outage_but_not_wrong_password(waits):
    client = EpiasClient("u", "p", FakeSession(FakeResponse(502), FakeResponse(200, "bilet")))
    assert client._get_ticket() == "bilet"

    session = FakeSession(FakeResponse(401))
    with pytest.raises(RuntimeError):
        EpiasClient("u", "p", session)._get_ticket()
    assert session.calls == 1  # yanlış şifreyi tekrar tekrar denemek hesabı kilitleyebilir
