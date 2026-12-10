<h1 align="center">KindBridge</h1>
<p align="center"><strong>Match donated goods to nearby needs and coordinate pickup in one place.</strong></p>
<p align="center">
  <a href="#run-locally"><strong>Run locally</strong></a> ·
  <a href="#try-the-demo">Try the demo</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#machine-learning">Machine learning</a>
</p>

---

KindBridge connects donors with people and organizations that can use their electronics, books, clothes, and furniture. The local demo includes sample profiles and listings in Pune. The interface is branded **Kindred**.

| Publish an offer or need | Review a match | Coordinate delivery |
| :--- | :--- | :--- |
| Draft a listing from plain text and add pickup details. | Check compatibility and agree on the quantity before it is reserved. | Confirm transport, record handover, and acknowledge receipt. |

## How it works

```mermaid
flowchart TD
    A["Donor offers an item or recipient posts a need"] --> B["Optional intake assistant drafts listing details"]
    B --> C["User reviews details and publishes"]
    C --> D["Matching Agent ranks and checks compatible listings"]
    D --> E{"Do both parties accept the same quantity?"}
    E -->|"Waiting"| F["Notify the other party"]
    F --> E
    E -->|"Declined"| G["Close the proposal"]
    E -->|"Accepted"| H["Reserve quantity and confirm booking"]
    H --> I["Delivery Agent assesses the plan and suggests next steps"]
    I --> J["Agree on transport and pickup"]
    J --> K["Donor confirms handover"]
    K --> L["Recipient confirms receipt"]
    L --> M["Delivered"]
    J -->|"Cancelled before pickup"| N["Release quantity for rematching"]
    K -->|"Issue reported"| O["Failed · awaiting resolution"]
    O -->|"Receipt confirmed"| M

    classDef agent fill:#e7f1ff,stroke:#0d6efd,color:#052c65;
    classDef decision fill:#fff3cd,stroke:#997404,color:#664d03;
    classDef success fill:#d1e7dd,stroke:#198754,color:#0a3622;
    classDef issue fill:#f8d7da,stroke:#b02a37,color:#58151c;
    class B,D,I agent;
    class E,F decision;
    class H,M success;
    class G,N,O issue;
```

1. **Publish an offer or a need.** Enter the item, quantity, condition, neighbourhood, and pickup window. The optional Intake Agent drafts details from plain text and asks for missing information. The user reviews the draft before publishing.
2. **Find a suitable match.** The Matching Agent compares offer and request descriptions using cosine similarity. It checks category, available quantity, minimum condition, RAM requirements, distance limits, and overlapping pickup windows before presenting a proposal.
3. **Accept and reserve.** The first acceptance records the agreed quantity and notifies the other party. When both accept that quantity, the API rechecks eligibility and reserves it on both listings in a single SQLite transaction. When a driving distance is available, acceptance also checks it against both listings' travel limits.
4. **Coordinate pickup.** Either party can ask the other to reconfirm availability or propose a different window. A proposed window takes effect after the other party approves it. The responsible party confirms who will transport the items and can enter vehicle details. The Delivery Agent uses the plan and available route estimates to flag issues such as insufficient vehicle capacity or a short pickup window.
5. **Record the outcome.** The donor confirms handover, moving the booking to **Picked up**. The recipient confirms receipt, moving it to **Delivered**. Either party can cancel before handover and release the reserved quantity for rematching. After handover, either party can report an issue for manual resolution. The app sends in-app updates and pickup reminders.

## Architecture

| Component | Implementation |
| --- | --- |
| Web app | React and Vite provide the dashboard, listing forms, match review, delivery coordination, notifications, and agent activity. |
| API | FastAPI validates listings, checks booking participants, and applies reservation and delivery actions. |
| Agent orchestration | Three compiled LangGraph state graphs handle intake, matching, and delivery assessment. The API applies changes to inventory and booking status. |
| Matching and delivery estimates | [MiniLM and Random Forest](#machine-learning) support matching and delivery coordination. |
| Storage | SQLite stores demo profiles, listings, proposals, bookings, coordination events, notifications, and agent traces. |

### LangGraph agents

| LangGraph agent | Node sequence |
| --- | --- |
| Intake | Extract details → ask for missing details → return a draft for review |
| Matching | Retrieve by cosine similarity → check suitability → explain proposed matches |
| Delivery | Diagnose coordination risks → estimate on-time completion → suggest actions |

## Machine learning

| Model | Inputs and outputs |
| --- | --- |
| **MiniLM** · Sentence Transformers | Encodes listing titles and descriptions as vectors stored in SQLite. Cosine similarity ranks offer and request pairs. Keyword-based vectors provide a local fallback. |
| **Random Forest** · scikit-learn | Uses booking information such as quantity, pickup-window length, and transport confirmation, along with travel time and traffic delay when available, to estimate on-time completion. |

> [!IMPORTANT]
> The Random Forest is trained on synthetic demo data. The score helps both parties decide when to check in about a delivery. Booking decisions stay with the donor and recipient.

## Run locally

Use Python 3.11+ and Node.js 22+ with npm. In a macOS or Linux shell, run:

```bash
git clone https://github.com/rahat123-code/KindBridge.git
cd KindBridge

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
npm ci --prefix frontend

cp .env.example .env
./start.sh
```

| Service | Local address |
| --- | --- |
| Web app | [127.0.0.1:5178](http://127.0.0.1:5178) |
| Interactive API docs | [127.0.0.1:8018/docs](http://127.0.0.1:8018/docs) |

The first launch creates the SQLite database and seeds the demo. Use **Ctrl+C** to stop both services. The demo profile selector sets the identity through the `X-User-Id` header. A public deployment requires real authentication.

<details>
<summary>Configuration options</summary>

| Setting | What it controls |
| --- | --- |
| `DATABASE_PATH` | Location of the SQLite database. The example uses `backend/kindred.db`. |
| `EMBEDDING_MODE` | `local` loads cached MiniLM and falls back to keyword matching when unavailable. `download` lets the app fetch MiniLM. `fallback` uses keyword matching directly. |
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | Optional LLM assistance for extracting listing details and phrasing explanations or coordination messages. With an empty key, the same graphs run with local logic. |
| `MAPS_MODE` | `osrm` gives road distance and estimated driving time without live traffic or an API key. `off` uses straight-line distance for offline testing. `demo` supplies labelled simulated traffic. |
| `MAPS_MODE=auto` and `GOOGLE_MAPS_API_KEY` | Enables optional traffic-aware estimates with Google Routes API and billing configured. Route estimates use approximate neighbourhood centres. |

See [`.env.example`](.env.example) for the default values.

</details>

## Try the demo

> [!TIP]
> Use the **Demo profile** menu to play both sides of the same donation from one browser.

1. Open **Suggested matches** as **Alex Morgan** and review the laptop match for **Asha Foundation**.
2. Choose a quantity and accept. Switch to **Asha Foundation** using the **Demo profile** menu, then accept the same match. It now appears in **Deliveries** for both profiles.
3. Open the booking to review the completion estimate. Confirm transport responsibility, preview the route, or propose a different pickup window.
4. Switch to **Alex Morgan** and select **Confirm handover**. Switch back to **Asha Foundation** and select **Confirm receipt**. The booking now shows **Delivered**.
5. Open **Notifications** for updates and **Agents & insights** for graph definitions and recent execution traces.

## Source and tests

| Path | Contains |
| --- | --- |
| [`frontend/src/`](frontend/src/) | React screens and the delivery coordination panel |
| [`backend/main.py`](backend/main.py) | FastAPI routes, demo seed data, booking actions, and reminders |
| [`backend/agents.py`](backend/agents.py) | LangGraph workflows and their tools |
| [`backend/intelligence.py`](backend/intelligence.py) | Embeddings, similarity checks, and the completion model |
| [`backend/database.py`](backend/database.py) · [`backend/routing.py`](backend/routing.py) | SQLite schema and transactions, plus routing providers |
| [`backend/test_workflow.py`](backend/test_workflow.py) | Workflow and routing tests using temporary SQLite storage and mocked provider responses |

With the virtual environment active, run the backend tests from the repository root.

```bash
python -m unittest backend.test_workflow -v
```
