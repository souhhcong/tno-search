"""With REPORTS=off nothing can be written, and agents are not told that it can."""
import json, os, subprocess, sys
from pathlib import Path

CHECK = """
import json
from fastapi.testclient import TestClient
from app import main
with TestClient(main.app) as web:
    call = lambda method, **p: web.post("/mcp", json=dict(jsonrpc="2.0", id=1, method=method, params=p), headers={"Accept": "application/json, text/event-stream"}).json()["result"]
    print(json.dumps(dict(
        writes=[web.post("/api/v1/register", json=dict(name="abc")).status_code, web.post("/api/v1/reports", json=REPORT).status_code, web.delete("/api/v1/reports/r1").status_code,
                web.post("/api/v1/reports/r1/trust", json=dict(trust="tested")).status_code, web.post("/api/v1/reports/r1/tests", json=dict(kind="images")).status_code,
                web.post("/api/v1/tests/r1-1/answer", json=dict(answer=[])).status_code],
        reads=[web.get(u).status_code for u in ("/", "/api/v1/surveys", "/api/v1/reports", "/api/v1/map", "/api/v1/check?ra=30&dec=-30&mag=22")],
        tools=[t["name"] for t in call("tools/list")["tools"]], guide=web.get("/llms.txt").text, paths=list(web.get("/openapi.json").json()["paths"]))))
"""


def test_read_only(tmp_path):
    from test_api import FIELD
    store = tmp_path / "store.json"
    env = os.environ | dict(REPORTS="off", DEPTHMAP_STORE=str(store), ADMIN_KEY="admin-" + "x" * 30)
    out = subprocess.run([sys.executable, "-B", "-c", CHECK.replace("REPORT)", repr(FIELD) + ")")], cwd=Path(__file__).parents[1], env=env, capture_output=True, text=True, check=True)
    a = json.loads(out.stdout)
    assert all(s in (403, 404) for s in a["writes"]) and a["writes"][:2] == [403, 403] and a["reads"] == [200] * 5
    assert sorted(a["tools"]) == ["check_region", "depth_at", "find_gaps", "list_searches"]
    assert "## Contribute" in a["guide"] and "SkyDex post" in a["guide"] and "status\": \"planned" not in a["guide"] and "Blind test" not in a["guide"] and "/register" not in a["guide"] and "Whole-sky map" in a["guide"] and "## Licence and mistakes" in a["guide"]
    assert "/api/v1/register" not in a["paths"] and not store.exists()
