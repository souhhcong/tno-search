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
| `app/store.py` | Firestore or a file |
| `build/skydex.py` | The unverified surveys, from SkyDex posts |
| `build/build_surveys.py` | Makes `data/` from the survey papers; see [`build/SOURCES.md`](build/SOURCES.md) |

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
