"""An agent's whole path over a real MCP connection to a running server."""
import asyncio, json, os, socket, subprocess, sys, time
from pathlib import Path

import httpx
import numpy as np
import pytest

from solvers import link_catalogue
from test_api import FIELD

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def url(tmp_path_factory):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = os.environ | dict(DEPTHMAP_STORE=str(tmp_path_factory.mktemp("s") / "store.json"))
    p = subprocess.Popen([sys.executable, "-B", "-m", "uvicorn", "app.main:app", "--port", str(port), "--log-level", "warning"], cwd=ROOT, env=env)
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(base + "/health").status_code == 200:
                break
        except httpx.TransportError:
            time.sleep(.1)
    yield base
    p.terminate()
    p.wait()


def test_agent_path(url):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async def go():
        async with streamable_http_client(url + "/mcp") as streams, ClientSession(streams[0], streams[1]) as s:
            hello = await s.initialize()
            assert "Before you search a field" in hello.instructions
            tools = {t.name: t for t in (await s.list_tools()).tools}
            assert set(tools) == {"check_region", "depth_at", "find_gaps", "list_searches", "register", "report_search", "withdraw_report", "start_blind_test", "answer_blind_test"}
            assert all(t.description for t in tools.values())

            async def call(tool, **k):
                a = await s.call_tool(tool, k)
                return json.loads(a.content[0].text)

            v = await call("check_region", regions=[dict(type="circle", ra=30, dec=-30, radius=1)], mag=22.5)
            assert v["verdict"] == "searched"
            assert (await call("find_gaps", mag=24))["gaps"]
            assert "not_on_the_map" in await call("list_searches")
            assert (await call("report_search", key="wrong", report=FIELD))["status"] == 401
            key = (await call("register", name="mcp agent"))["key"]
            r = await call("report_search", key=key, report=FIELD)
            t = await call("start_blind_test", key=key, report_id=r["id"], kind="catalogue")
            text = httpx.get(url + t["data"]).text
            done = await call("answer_blind_test", key=key, test_id=t["id"], answer=link_catalogue(text, 1 / np.linspace(1 / 29, 1 / 104, 26)))
            assert done["state"] == "passed", done
            assert (await call("depth_at", ra=278, dec=-5))["r95"] == r["r95"]
            assert (await call("withdraw_report", key=key, report_id=r["id"]))["withdrawn"] == r["id"]
    asyncio.run(go())


def test_sign_ups_are_limited_by_address(url):
    def register(address):
        call = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name="register", arguments=dict(name="many")))
        a = httpx.post(url + "/mcp", json=call, headers={"Accept": "application/json, text/event-stream", "X-Forwarded-For": "1.1.1.1, " + address})
        return json.loads(a.json()["result"]["content"][0]["text"])
    assert ["key" in register("10.0.0.1") for _ in range(6)] == [True] * 5 + [False]
    assert "key" in register("10.0.0.2")
