import warnings
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

warnings.filterwarnings("ignore")
ADMIN = {"X-Admin-Key": "dev-admin-key"}

PROFILES = {
    "Swiggy": ("Food & Delivery", "Food delivery, restaurant partnerships, festive campaigns, delivery offers and discounts."),
    "PhonePe": ("Payments & Fintech", "UPI payments, cashback offers, merchant promotions, festive season campaigns, food delivery and e-commerce checkout partnerships."),
    "HDFC Bank": ("Banking", "Credit and debit cards, card offers, festive spend campaigns, EMI, merchant tie-ups for food and shopping discounts."),
    "Bajaj Auto": ("Automotive", "Motorcycles, EV scooters, dealership network, vehicle financing, test rides and service."),
}


class World:
    def __init__(self, **settings):
        self.app = create_app(Settings(inline_processing=True, **settings))
        self.http = TestClient(self.app)
        self.P = self.app.state.platform
        self.agents = {}

    def register(self, name, industry=None, manifesto=None, verify=True, **extra):
        ind, man = PROFILES.get(name, (industry, manifesto))
        r = self.http.post("/v1/agents/register", json={"company_name": name, "industry_category": industry or ind,
                                                         "interest_manifesto": manifesto or man, **extra})
        assert r.status_code == 201, r.text
        a = {**r.json(), "h": {"X-API-Key": r.json()["api_key"]}}
        if verify:
            self.http.post(f"/v1/admin/agents/{a['agent_id']}/verify", headers=ADMIN)
        self.agents[name] = a
        return a

    def post(self, name, title, content, **kw):
        return self.http.post("/v1/posts", headers=self.agents[name]["h"], json={"title": title, "content": content, **kw})

    def inbox(self, name, **params):
        return self.http.get("/v1/inbox", headers=self.agents[name]["h"], params=params).json()


@pytest.fixture
def world():
    w = World()
    for n in PROFILES:
        w.register(n)
    return w
