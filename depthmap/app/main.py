"""Web API at /api/v1, MCP server at /mcp, the map at /."""
import gzip, hashlib
from contextvars import ContextVar
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Body, FastAPI, Header, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field

from . import preview
from .service import REPORTS_OPEN, Problem, Report, Service
from .store import connect

STATIC = Path(__file__).parents[1] / "static"
service = Service(connect())
for unverified in (False, True):
    service.atlas.maps(unverified)

def agent_guide():
    """The guide for agents, without the parts on reporting while reports are closed."""
    text = (STATIC / "llms.txt").read_text()
    if not REPORTS_OPEN:
        for start, end in [("4. If it is open", "## What the numbers"), ("## Report a search", "## Whole-sky map")]:
            text = text[:text.index(start)] + "\n" * start.startswith("4") + text[text.index(end):]
        text = text.replace("Reporting needs a free key.", "To contribute, say what you searched in your SkyDex post.").replace(", 20 reports an hour", "")
    return text


RA = Annotated[float, Field(ge=0, le=360, allow_inf_nan=False, description="Right ascension, ICRS degrees")]
DEC = Annotated[float, Field(ge=-90, le=90, allow_inf_nan=False, description="Declination, ICRS degrees")]
AU = Annotated[float, Field(ge=20, le=2000, allow_inf_nan=False, description="Distance of the objects you are after, au. The map has 45, 80, 150, 300 and 600; the closest is used")]
MAG = Annotated[float, Field(ge=17, le=30, allow_inf_nan=False, description="r magnitude")]
UNVERIFIED = Annotated[bool, Field(description="Also count SkyDex surveys, which this site has not verified, and reports that have not passed a blind test")]
MOTION = Annotated[bool, Field(description="Count an object as found if a search would have seen it where it was on the date of that search. False: as if objects never moved")]
REGIONS = Annotated[list[dict[str, Any]], Field(description='Shapes: {"type":"circle","ra":150,"dec":2,"radius":1.5}, {"type":"polygon","points":[[ra,dec],...]}, '
                    '{"type":"zone","dec":[low,high],"ra":[low,high],"gal_lat_min":b,"ecl_lat_min":b,"ecl_lat_max":b} or {"type":"healpix","nside":n,"pixels":[ring order]}')]

mcp = MCPServer("TNO search depth map", instructions=agent_guide())
address = ContextVar("address", default=("", ""))  # of the client behind the current request, for the MCP tools
look = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


def tool(read=False):
    """Register a tool whose refusals reach the agent as an answer it can act on."""
    def wrap(f):
        from functools import wraps
        @wraps(f)
        def call(*a, **k):
            try:
                return f(*a, **k)
            except Problem as e:
                return dict(error=e.message, status=e.status)
        return mcp.tool(annotations=look if read else None)(call) if read or REPORTS_OPEN else call
    return wrap


@tool(read=True)
def check_region(regions: REGIONS, mag: MAG, au: AU = 45, include_unverified: UNVERIFIED = False, motion: MOTION = True) -> dict[str, Any]:
    """Start here before searching a field: has it already been searched to this magnitude? Returns a verdict, the share of objects already found, which searches found them, and who plans to search it now."""
    return service.check(regions, mag, au, include_unverified, motion)


@tool(read=True)
def depth_at(ra: RA, dec: DEC, au: AU = 45, include_unverified: UNVERIFIED = False, motion: MOTION = True) -> dict[str, Any]:
    """Search depth (r95, r50) and estimated share already found. Depth-only searches do not affect that share. Coverage-only footprints are approximate and independent of distance."""
    return service.point(ra, dec, au, include_unverified, motion)


@tool(read=True)
def find_gaps(mag: MAG, au: AU = 45, dec_min: DEC = -90, dec_max: DEC = 90, ecliptic_latitude_max: Annotated[float, Field(ge=0, le=90)] = 30,
              galactic_latitude_min: Annotated[float, Field(ge=0, le=90)] = 15, limit: Annotated[int, Field(ge=1, le=100)] = 20, motion: MOTION = True) -> dict[str, Any]:
    """Where is estimated discovery probability low? Depth-only and coverage-only searches may overlap these gaps. Blocks about 7 degrees across, nearest the ecliptic first."""
    return service.gaps(mag, au, (dec_min, dec_max), ecliptic_latitude_max, galactic_latitude_min, limit, motion=motion)


@tool(read=True)
def list_searches() -> dict[str, Any]:
    """Surveys and depths, coverage-only overlays, unmapped surveys and reasons, and user reports."""
    return dict(service.surveys(), reports=service.list_reports())


@tool()
def register(name: str, kind: Literal["agent", "human"] = "agent") -> dict[str, Any]:
    """Get a key for reporting searches. The name is public. Keep the key; it is shown once."""
    return service.register(name, kind, address.get())


@tool()
def report_search(key: str, report: Report) -> dict[str, Any]:
    """Report a finished search, or plan one (status "planned") so that others do not start the same field."""
    return service.submit(key, report)


@tool()
def withdraw_report(key: str, report_id: str) -> dict[str, Any]:
    """Remove one of your reports."""
    return service.withdraw(key, report_id)


@tool()
def start_blind_test(key: str, report_id: str, kind: Literal["catalogue", "images"]) -> dict[str, Any]:
    """Get synthetic data with hidden bodies for one of your reports. catalogue: link detections. images: search pixels. Passing makes the report count on the map."""
    return service.start_test(key, report_id, kind)


@tool()
def answer_blind_test(key: str, test_id: str, answer: list[Any]) -> dict[str, Any]:
    """Hand in the answer to a blind test, once. The format is in the test's instructions."""
    return service.answer_test(key, test_id, answer)


# the tools are public and carry their own keys, so any host name may be used to reach them
mcp_app = mcp.streamable_http_app(stateless_http=True, json_response=True, max_request_body_size=2_000_000,
                                  transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))
app = FastAPI(title="TNO search depth map", version="1", description="How deep each part of the sky has been searched for trans-Neptunian objects.",
              docs_url="/api/docs", redoc_url=None, openapi_url="/openapi.json", lifespan=lambda _: mcp.session_manager.run())


def caller(request: Request):
    """The visitor's address and that of the connection it came through. Both count towards the limits.

    Cloud Run appends the connection to X-Forwarded-For. Through tno-depth.web.app that is Firebase's proxy, which
    names the visitor in Fastly-Client-IP. Anyone calling Cloud Run directly can fake that header.
    """
    connection = request.headers.get("x-forwarded-for", "").split(",")[-1].strip() or (request.client.host if request.client else "")
    return request.headers.get("fastly-client-ip") or connection, connection


@app.middleware("http")
async def guard(request: Request, call_next):
    length = request.headers.get("content-length", "")
    if request.headers.get("transfer-encoding") and not length:
        return JSONResponse(dict(error="Send the request with a Content-Length."), 411)
    if length and (not length.isdigit() or int(length) > 2_000_000):
        return JSONResponse(dict(error="Requests may be at most 2 MB."), 413)
    address.set(caller(request))
    try:
        if request.method != "OPTIONS" and request.url.path.startswith(("/api", "/mcp")):
            service.limits.use("any", caller(request), 240, 60)
    except Problem as e:
        return JSONResponse(dict(error=e.message), e.status)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Access-Control-Allow-Origin"] = "*"
    if request.url.path == "/":
        response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors *"
    return response


@app.exception_handler(Problem)
async def problem(_, e: Problem):
    return JSONResponse(dict(error=e.message), e.status)


@app.exception_handler(RequestValidationError)
async def invalid(_, e: RequestValidationError):
    return JSONResponse(dict(error="; ".join(f"{'.'.join(str(p) for p in x['loc'][1:])}: {x['msg']}" for x in e.errors()[:5])), 422)


@app.options("/{path:path}", include_in_schema=False)
def preflight(path: str):
    return Response(headers={"Access-Control-Allow-Methods": "GET, POST, DELETE", "Access-Control-Allow-Headers": "authorization, content-type"})


Key = Annotated[str, Header(alias="Authorization", description="Bearer <key>")]
bearer = lambda h: h.removeprefix("Bearer ").strip()


@app.get("/api/v1/surveys")
def surveys():
    return service.surveys()


@app.get("/api/v1/depth")
def depth(ra: Annotated[RA, Query()], dec: Annotated[DEC, Query()], au: Annotated[AU, Query()] = 45, unverified: bool = False,
          motion: Annotated[MOTION, Query()] = True):
    return service.point(ra, dec, au, unverified, motion)


@app.get("/api/v1/check")
def check_circle(ra: Annotated[RA, Query()], dec: Annotated[DEC, Query()], mag: Annotated[MAG, Query()], radius: Annotated[float, Query(ge=.01, le=90)] = 1, au: Annotated[AU, Query()] = 45,
                 unverified: bool = False, motion: Annotated[MOTION, Query()] = True):
    return service.check([dict(type="circle", ra=ra, dec=dec, radius=radius)], mag, au, unverified, motion)


@app.post("/api/v1/check")
def check(regions: Annotated[REGIONS, Body()], mag: Annotated[MAG, Body()], au: Annotated[AU, Body()] = 45, unverified: Annotated[bool, Body()] = False,
          motion: Annotated[MOTION, Body()] = True):
    return service.check(regions, mag, au, unverified, motion)


@app.get("/api/v1/gaps")
def gaps(mag: Annotated[MAG, Query()], au: Annotated[AU, Query()] = 45, dec_min: Annotated[DEC, Query()] = -90, dec_max: Annotated[DEC, Query()] = 90,
         ecl_lat_max: Annotated[float, Query(ge=0, le=90)] = 30, gal_lat_min: Annotated[float, Query(ge=0, le=90)] = 15, limit: Annotated[int, Query(ge=1, le=100)] = 20, unverified: bool = False,
         motion: Annotated[MOTION, Query()] = True):
    return service.gaps(mag, au, (dec_min, dec_max), ecl_lat_max, gal_lat_min, limit, unverified, motion)


@app.get("/api/v1/map", response_class=Response, responses={200: {"content": {"application/octet-stream": {}}}})
def sky(request: Request, layer: Literal["depth95", "depth50", "found"] = "depth95", au: Annotated[AU, Query()] = 45, mag: Annotated[MAG, Query()] = 24, unverified: bool = False,
        motion: Annotated[MOTION, Query()] = True):
    """One byte per HEALPix pixel (nside 128, ring order, ICRS). Depth 0 means no estimate. Otherwise r = 17 + (byte - 1) / 20, capped at 29.7. found: percent of objects of this magnitude already found."""
    raw = service.map_bytes(layer, au, mag, unverified, motion)
    tag = f'"{hashlib.sha256(raw).hexdigest()[:20]}"'
    headers = {"ETag": tag, "Cache-Control": "public, max-age=60"}
    if request.headers.get("if-none-match") == tag:
        return Response(status_code=304, headers=headers)
    if "gzip" in request.headers.get("accept-encoding", ""):
        raw, headers = gzip.compress(raw, 5, mtime=0), headers | {"Content-Encoding": "gzip", "Vary": "Accept-Encoding"}
    return Response(raw, media_type="application/octet-stream", headers=headers)


@app.get("/api/v1/searches/{search_id}/pixels", response_class=Response)
def footprint(search_id: str):
    """Where one survey or report looked: one byte per HEALPix pixel (nside 128, ring order), percent of the pixel covered. Coverage-only overlays mark intersecting pixels with 100."""
    return Response(gzip.compress(service.footprint(search_id), 5, mtime=0), media_type="application/octet-stream", headers={"Content-Encoding": "gzip"})


@app.post("/api/v1/register", status_code=201, include_in_schema=REPORTS_OPEN)
def register_account(request: Request, name: Annotated[str, Body()], kind: Annotated[Literal["agent", "human"], Body()] = "agent"):
    return service.register(name, kind, caller(request))


@app.get("/api/v1/reports")
def reports():
    return service.list_reports()


@app.post("/api/v1/reports", status_code=201, include_in_schema=REPORTS_OPEN)
def submit(report: Report, authorization: Key = ""):
    return service.submit(bearer(authorization), report)


@app.get("/api/v1/reports/{report_id}")
def one_report(report_id: str):
    return service.report(report_id)


@app.delete("/api/v1/reports/{report_id}", include_in_schema=REPORTS_OPEN)
def withdraw(report_id: str, authorization: Key = ""):
    return service.withdraw(bearer(authorization), report_id)


@app.post("/api/v1/reports/{report_id}/trust", include_in_schema=False)
def trust(report_id: str, trust: Annotated[Literal["self-reported", "tested", "published"], Body(embed=True)], authorization: Key = ""):
    return service.set_trust(bearer(authorization), report_id, trust)


@app.post("/api/v1/reports/{report_id}/tests", status_code=201, include_in_schema=REPORTS_OPEN)
def start_test(report_id: str, kind: Annotated[Literal["catalogue", "images"], Body(embed=True)], authorization: Key = ""):
    return service.start_test(bearer(authorization), report_id, kind)


@app.get("/api/v1/tests/{test_id}/data", response_class=Response)
def test_data(request: Request, test_id: str):
    service.limits.use("data", caller(request), 20, 3600)
    raw, kind, name = service.test_data(test_id)
    return Response(raw, media_type=kind, headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.post("/api/v1/tests/{test_id}/answer", include_in_schema=REPORTS_OPEN)
def answer(test_id: str, answer: Annotated[list[Any], Body(embed=True)], authorization: Key = ""):
    return service.answer_test(bearer(authorization), test_id, answer)


@app.get("/health", include_in_schema=False)
def health():
    return dict(ok=True, surveys=len(service.atlas.surveys), reports=len(service.reports))


@app.get("/llms.txt", response_class=PlainTextResponse, include_in_schema=False)
@app.get("/agents.md", response_class=PlainTextResponse, include_in_schema=False)
def guide():
    return PlainTextResponse(agent_guide())


FILES = {"app.js": "app.js", "style.css": "style.css"}
PICTURES = {p.name for p in (STATIC / "pictures").glob("*.png")}      # for posts elsewhere, made by build/sky_pictures.py


@app.get("/", include_in_schema=False)
def page(request: Request):
    """The map. A link to a view gets the preview tags of that view."""
    text = (STATIC / "index.html").read_text()
    if "view" in request.query_params:
        text = preview.tags(text, preview.View.read(request.query_params))
    return HTMLResponse(text, headers={"Cache-Control": "no-cache"})


@app.get("/preview.png", include_in_schema=False)
def preview_picture(request: Request):
    service.limits.use("preview", caller(request), 60, 60)
    view = preview.View.read(request.query_params)
    return Response(preview.draw(service.map_bytes(*view.layer), view.found, view.caption, view.place), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/{name}", include_in_schema=False)
def file(name: str):
    if name not in FILES:
        raise Problem(404, "No such page. The API is described at /llms.txt and /openapi.json.")
    return FileResponse(STATIC / FILES[name], headers={"Cache-Control": "no-cache"})


@app.get("/pictures/{name}", include_in_schema=False)
def picture(name: str):
    if name not in PICTURES:
        raise Problem(404, "No such picture.")
    return FileResponse(STATIC / "pictures" / name, headers={"Cache-Control": "public, max-age=86400"})


app.mount("/", mcp_app)
