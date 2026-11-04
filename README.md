# Kindred — Smart Donation Coordination Platform

A working local application built from scratch with **React + FastAPI + SQLite + LangGraph**. People and NGOs can both donate and request. Supports electronics, clothes, books, and furniture.

## Run

Open this folder in Visual Studio Code. On this computer, dependencies are already available and the app has been built and tested.

```sh
./start.sh
```

- App: http://127.0.0.1:5178
- API / Swagger: http://127.0.0.1:8018/docs
- Database: `backend/kindred.db` (created and seeded automatically on first start)
- Stop: Ctrl+C. If ports are already in use, the app may already be running.
- VS Code: Terminal → Run Task → **Kindred: Run app**.

### Fresh computer setup

Python 3.11+ and Node.js 20.19+ / 22.12+ are required.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
cd frontend
npm ci
cd ..
cp .env.example .env
./start.sh
```

For MiniLM on a fresh computer, set `EMBEDDING_MODE=download` in `.env` on first run to download `sentence-transformers/all-MiniLM-L6-v2`. The default `local` mode uses the cached model. If unavailable, the app transparently labels its lightweight keyword fallback. Both modes store vectors as JSON in SQLite and use cosine similarity; no PostgreSQL server is needed.

## Try the complete workflow

1. Select **Alex Morgan** in the top-right demo profile selector.
2. **Donate an item** → describe two working laptops with chargers and 8 GB RAM.
3. Use the **Intake Agent** to extract details. Review location, condition, quantity, RAM, pickup window, and optional photo. Review and publish.
4. **Suggested matches** → review an NGO need → choose quantity and accept.
5. Switch to **Asha Foundation**, find the same match, and accept the same quantity.
6. Both acceptances create a booking and atomically reserve quantity from the donation and the need.
7. In **Deliveries**, Alex confirms handover. Asha confirms receipt.
8. See **Notifications** for messages and **Agents & insights** for actual LangGraph definitions and execution traces.

The database includes clearly fictional demo profiles, listings, and one confirmed chair booking. The profile selector intentionally makes both sides easy to demonstrate; it is not authentication. Locations are six Pune neighbourhoods with approximate coordinates. Distance is straight-line distance, not a route estimate.

## Three LangGraph agents

Actual compiled `StateGraph` workflows live in `backend/agents.py`:

```text
Intake:   START → extract_details → request_missing_details → END
Matching: START → semantic_retrieval → suitability_tools → explain_matches → END
Delivery: START → diagnose_risk → completion_prediction → coordinate_pickup → END
```

- **Intake** extracts title, category, quantity, condition, and RAM; asks for missing location and time; requires human review before publishing.
- **Matching** uses MiniLM embeddings and cosine retrieval. Hard checks enforce category, minimum RAM, minimum condition, available quantities, distance, and overlapping pickup windows. Smaller partial matches are allowed and the agreed quantity is explicit. Other detailed specifications remain in the descriptions for human review; this demo does not parse arbitrary specifications.
- **Delivery** calls `RandomForestClassifier.predict_proba`, checks transport and deadlines, and creates follow-up advice. A 60-second background loop sends deduplicated upcoming/overdue notifications. It does not automatically cancel or reject anyone.
- All three use the same SQLite database through controlled backend code. Graph traces are returned by the API; Intake and booking-time Delivery traces are persisted for the activity panel. This demo does not implement durable LangGraph checkpoint/resume.

### Optional LLM reasoning

Copy `.env.example` to `.env` and set `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` to an OpenAI-compatible Chat Completions service. Restart the backend. Each graph can then use the LLM for extraction or explanations, while validated tools and SQLite transactions enforce the rules. Without a key, the LangGraph workflows work with deterministic local tools and are explicitly labelled that way. LLM failures fall back to local tools.

Only descriptions and relevant verified facts are sent to the configured service when a key is supplied. Do not put keys in frontend files.

## Reservation and delivery rules

- SQLite WAL mode, foreign keys, `BEGIN IMMEDIATE`, and conditional decrements prevent competing proposals from overselling stock.
- A donor and recipient must separately accept the same quantity. Repeated acceptance of a booked proposal returns the existing booking.
- Both donation and request remaining quantities are decremented. Five books minus a reservation of three leaves two.
- `Confirmed → Picked up → Delivered`; only the donor records handover, only the recipient records receipt.
- Cancellation before pickup releases stock once. A cancelled pair can start a fresh proposal requiring both acceptances again.
- Problems after pickup become `Failed` and retain the reservation for resolution. Receipt can resolve a failed delivery. No automatic relisting after pickup.
- Coordination messages appear in both profiles’ notifications. Users can propose a new pickup window in booking details. The old window remains effective until the other party accepts; proposals cannot be self-approved or applied after handover.

## Random Forest boundaries

The classifier is used **only for delivery completion**, never semantic matching or recipient eligibility. It is trained on seeded **synthetic demonstration data**, so its probabilities are illustrative and have no established real-world accuracy.

Inputs: distance, category, quantity, arranged transport, pickup-window hours, time until pickup, both-party confirmation, previous completed bookings, travel minutes, and traffic delay ratio. The extended classifier is trained on independently generated synthetic data, not Google Maps content. Booking-time features are saved as an immutable snapshot. Predictions refreshed during coordination use current time, window, transport, and confirmations but do not overwrite that original snapshot. Route preview values may be used transiently at inference; provider results and route-derived feature vectors are never stored as training snapshots.

Outcome labels: receipt within the agreed window = 1; cancellation or confirmed late receipt = 0; pending/unresolved outcomes remain unlabelled. The demo does not automatically train from new outcomes, or label a merely overdue pending booking as a failure. Production training needs explicit outcome reconciliation, sufficient real data, and held-out validation.

## Verify

```sh
python3 -m unittest backend.test_workflow -v
cd frontend && npm run build
```

Integration tests use their own temporary database. They cover actual graph compilation, extraction, specification rejection, role restrictions, partial allocation, mutual acceptance, idempotency, concurrent reservation safety, cancellation/rematching, post-pickup issues, receipt labels, and input validation.

## Structure

```text
backend/
  main.py             FastAPI routes, reservation rules, reminders
  database.py         SQLite schema and transactions
  agents.py           Three LangGraph workflows and optional LLM calls
  intelligence.py     MiniLM embeddings and Random Forest
  test_workflow.py    Isolated integration tests
frontend/
  src/main.jsx        React screens and forms
  src/styles.css      Responsive interface
scripts/run.py        Starts/stops both services
.vscode/              Run, build, test, and debug configuration
```

This is a local development/demo application. Public deployment still needs authenticated accounts, authorization tied to those accounts, rate limiting, monitoring, backups, and production model evaluation.

Implementation references: [LangGraph StateGraph](https://docs.langchain.com/oss/python/langgraph/graph-api), [Sentence Transformers similarity](https://www.sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html), [FastAPI](https://fastapi.tiangolo.com/tutorial/).

## Traffic-aware routes and proactive coordination

Open **Deliveries → a confirmed booking → Your Delivery Agent**.

- **Reassess delivery** checks current transport, named responsibility, declared capacity, availability, distance, and the agreed window. Findings are practical rule checks, not claimed causal explanations of the forest.
- **Check route & reassess** requests driving distance and traffic-aware travel time from Google Routes API, if configured. A fixed RF can use those transient values at inference; this does not validate its synthetic training or guarantee a higher score.
- **Try simulated traffic** works without any API key. It is always labelled as simulation, never Google or live traffic.
- **Update plan** lets the donor commit to delivering or the recipient commit to collecting. Optional driver name, vehicle type, and declared item capacity are self-reported. A participant cannot commit transport on behalf of the other party.
- **Ask the other party to reconfirm** requests a new availability confirmation. The other participant confirms only their own availability.
- **Propose a window** sends a pickup-time change for the other party to accept or decline. No change is applied merely by suggesting it. The original booking-time training snapshot remains unchanged.
- A missing confirmation close to pickup or an overdue window triggers a deduplicated manual-review notification. No automatic cancellation or stock release happens due to low scores or timeouts.
- Cancellation remains a human action before pickup. It releases quantities, after which the Matching Agent discovers candidates on the next refresh. After pickup, resolve the issue without relisting the goods.

### Enable Google Maps

The local `.env` has blank placeholders. Set these on your own computer; do not put your key in React code or share it in chat:

```dotenv
GOOGLE_MAPS_API_KEY=your_server_side_key
MAPS_MODE=auto
```

Enable **Routes API** and billing for the Google Cloud project associated with the key. Restrict the key to Routes API and appropriate server restrictions, and set quotas/budget alerts in that project. No free quota or traffic accuracy is assumed. Restart the backend after changing `.env`.

The backend sends `POST https://routes.googleapis.com/directions/v2:computeRoutes` with `DRIVE`, `TRAFFIC_AWARE_OPTIMAL`, `BEST_GUESS`, a future departure timestamp, and the field mask `routes.distanceMeters,routes.duration,routes.staticDuration`. Past departures are replaced by now for route previews and labelled accordingly. The API key is sent in a server-side header and is never returned to the frontend.

Live route previews show **Google Maps** attribution, driving distance, traffic-aware travel minutes, extra minutes relative to static travel time, and a navigation link. Future departure estimates are forecasts, not observations of future live traffic. The current locations are approximate Pune neighbourhood centres; loading and the collecting driver's journey to the donor are additional. This is not a vehicle routing, dispatch, or route-optimization system.

During matching, a targeted route preview is available in **Review match**. On acceptance, an available Google driving route must respect both listings' maximum-distance preference. Traffic probability alone never blocks acceptance. If Google is unavailable, the straight-line fallback and unknown traffic are explicit.

### Provider content and call control

Google route results are deliberately **not cached in SQLite or an application result cache**, and are not used to train, test, validate, or fine-tune the model. Only local first-party coordinates, original features, coordination facts, advisory scores, and audit events persist. Route details remain in the browser preview until closed or the agreed window changes. No Google content is sent to the optional LLM. See [Google Routes policies](https://developers.google.com/maps/documentation/routes/policies) and [Maps Platform terms](https://cloud.google.com/maps-platform/terms).

Ordinary dashboard refreshes and reminder jobs never make route calls. Previews are user-triggered, plus a check during acceptance. Live provider calls are limited to six per minute per demo profile. Timeouts, provider errors, no-route responses, and malformed results fall back clearly without cancelling a booking. `MAPS_MODE=off` disables provider calls; `MAPS_MODE=demo` enables labelled synthetic traffic for a whole demo session.

An additive SQLite migration preserves your existing data. A pre-upgrade backup is stored locally in `.backups/before-traffic-upgrade.db`. Demo privacy and terms pages are linked from the footer; they are development notices and must be completed for an actual public deployment.

## Free routing mode (current default)

`MAPS_MODE=osrm` is configured in `.env`. This uses the public OSRM demo endpoint over HTTPS for **road distance and estimated driving duration**. There is no signup, API key, credit card, or Google billing connection. Google provider calls are not made in this mode, even if a Google key is present.

Open **Deliveries → booking → Your Delivery Agent → Check road route & reassess**. The application sends only the two approximate neighbourhood coordinates to OSRM, displays its road distance and estimated travel time, and supplies those values to the advisory model at inference. **OSRM does not supply live traffic, forecast delays, or rush-hour predictions**. The interface shows traffic delay as unknown, not zero. The model's traffic-delay input uses a neutral placeholder when no traffic observations are available; its score is still synthetic-demo inference, not a validated traffic-aware prediction.

**Try simulated traffic** remains available to demonstrate a traffic-delay scenario. It is explicitly simulated; it does not add real traffic to the OSRM result.

The public server is for light demonstration use, **not unlimited usage or a guaranteed production service**. The app identifies itself via User-Agent, serializes external OSRM calls, allows at most one new request per second, and reuses successful road previews for 15 minutes in a bounded in-memory cache. No background traffic polling occurs. When unavailable, the app clearly falls back to straight-line distance and unknown road travel time. Matching also checks an available OSRM road route against the users' maximum travel-distance preference. Existing reservations remain intact.

For sustained/production use, deploy your own OSRM instance or choose a provider with suitable terms and capacity. Data attribution and the route-navigation link are shown in the UI. See [OSRM API documentation](https://project-osrm.org/docs/v5.24.0/api/), [OSRM demo usage policy](https://github.com/Project-OSRM/osrm-backend/wiki/Api-usage-policy), and [OpenStreetMap copyright](https://www.openstreetmap.org/copyright). The earlier Google instructions describe an optional provider only.
# KindBridge
