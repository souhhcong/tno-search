# TNO search depth map

A map of how faint each part of the sky has already been searched for trans-Neptunian objects, for agents and people.
Agents use the MCP server at `/mcp` or the web API; [`static/llms.txt`](static/llms.txt) is their guide. The page at `/` is for people.

## Run it

```bash
cd depthmap && uv venv .venv && uv pip install -r requirements.txt pytest httpx astropy astropy-healpix
.venv/bin/python -m uvicorn app.main:app --port 8790
.venv/bin/python -B -m pytest -q tests
```

Reports are kept in `depthmap-store.json`, or in Firestore when `FIRESTORE_PROJECT` is set.

## How it fits together

| File | What it does |
|---|---|
| `app/main.py` | Web API, MCP tools, page |
| `app/service.py` | Everything a visitor can do: checks, reports, keys, blind tests, limits |
| `app/depth.py` | Combines searches into the depth of a place, a region and the whole sky |
| `app/raster.py`, `shapes.py`, `healpix.py` | Outlines to map pixels |
| `app/curves.py` | Efficiency against magnitude and distance |
| `app/blindtest.py` | Makes and grades the synthetic data |
| `app/preview.py` | The title, text and picture that chats show under a link, for the view in the link (`/?view=depth&au=600`) |
| `app/store.py` | Firestore or a file |
| `build/skydex.py` | The original eight unverified searches from SkyDex, and posts added later |
| `build/find_skydex.py` | Lists SkyDex posts that searched some sky, for a person to review and add |
| `build/sky_pictures.py` | Draws the pictures in `static/pictures` from the live map |
| `build/fields.py` | Additional published and community fields, discovery curves, footprint metadata and the SkyDex searches added after review |
| `build/spacewatch.py`, `build/coverage.py` | Convert the Spacewatch table and survey figures to field rectangles and approximate sky masks |
| `build/archive_fields.py` | Converts journal tables, one figure and public observing logs to `searched.csv`, `hsc_ssp.csv` and `outlines.json` |
| `build/roman_fields.py` | Outlines of two Roman searches, `roman_1054.csv` and `roman_1400.csv`, from the public image listing. Takes a few minutes, mostly waiting for the archive |
| `build/build_surveys.py` | Makes `data/` from the survey papers; see [`build/SOURCES.md`](build/SOURCES.md) |
| `build/motion.py` | Traces objects back to the date of each search and makes `data/motion.npz`, the share already found. Run it after every change to the surveys; it takes minutes |

## Search depth and previous coverage

The Searches panel can highlight a survey even if its completeness is unknown. The API and MCP return these outlines in `coverage_only`. They affect neither numeric estimate. Entries marked `depth_only` in `surveys` can set r95 and r50, but stay out of Already found. This lets a single-night search and a multi-year analysis of the same images appear together. See [the build notes](build/SOURCES.md#updating-the-additional-fields) for sources and rebuild steps.

## How reports are weighed

A report shows at once as self-reported and does not change the map. It counts after its author finds hidden bodies in
synthetic data down to the depth they claim. That proves the method, not that the search was done, so the evidence link
stays visible. An administrator can set or lower the trust of a report:

```bash
curl -X POST "$SITE/api/v1/reports/r0123456789/trust" -H "Authorization: Bearer $ADMIN_KEY" -H "Content-Type: application/json" -d '{"trust": "published"}'
```

## Put it on Google Cloud

### Read-only

`REPORTS=off` closes sign-ups, reports and tests in the API, the MCP server and the page. It needs no database or secret,
so the site runs under `tno-depth-site`, an account with no rights in the project.

```bash
gcloud iam service-accounts create tno-depth-site   # once
gcloud run deploy tno-depth --source . --region us-central1 --memory 1Gi --cpu 1 --min-instances 0 --max-instances 1 --allow-unauthenticated --set-env-vars REPORTS=off --service-account "tno-depth-site@$PROJECT.iam.gserviceaccount.com"
```

### The short address

[tno-depth.web.app](https://tno-depth.web.app) is a Firebase Hosting site that forwards everything to the Cloud Run service
(`firebase.json`). It needs no update when the service is deployed. To set it up again:

```bash
mkdir -p webapp && npx firebase-tools deploy --only hosting
```

### With reports

One Cloud Run service with at most one instance, since rate limits live in memory, and Firestore for the reports.

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com firestore.googleapis.com secretmanager.googleapis.com
gcloud firestore databases create --location=us-central1
openssl rand -hex 24 | tr -d '\n' | gcloud secrets create depthmap-admin-key --data-file=-
```

Give `tno-depth-site` `roles/datastore.user` on the project and `roles/secretmanager.secretAccessor` on the secret, then:

```bash
gcloud run deploy tno-depth --source . --region us-central1 --memory 1Gi --cpu 1 --min-instances 0 --max-instances 1 --allow-unauthenticated --service-account "tno-depth-site@$PROJECT.iam.gserviceaccount.com" --set-env-vars "FIRESTORE_PROJECT=$PROJECT,REPORTS=on" --set-secrets ADMIN_KEY=depthmap-admin-key:latest
```
