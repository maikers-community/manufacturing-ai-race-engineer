# Paddock Pulse

**Turn race data into the next call.** Paddock Pulse is an AI-powered decision-support prototype for endurance racing. It brings vehicle health, race strategy, and race context into one workflow so engineers can investigate developing issues and compare their options.

> **Prototype scope:** Paddock Pulse is not connected to a live race car and does not control the simulation or approve pit calls. Public race timing and weather are replayed; private onboard telemetry and injected faults are simulated.

## The product

Modern endurance racing produces more information than a person can continuously correlate. A subtle mechanical issue can develop while competitors, weather, and race-control conditions change the cost of stopping. Paddock Pulse connects those questions:

- **Predictive vehicle health** learns normal relationships across sensor signals, highlights anomalies, and estimates likely causes and time to failure.
- **Race strategy** compares pit options using race state, historical pit-loss patterns, rival behavior, and sampled future scenarios.
- **Combined decisions** weighs technical risk and strategic cost, with a clear explanation for human review.
- **Apex race assistant** answers questions against the current replay using read-only tools and historical context.

The team remains in control: recommendations are advisory, Apex cannot change the replay, and technical calls require human judgment.

## Product tour

The dashboard is organized into five workspaces: **Race overview**, **Vehicle health**, **Race strategy**, **Telemetry**, and **Apex**. The home page includes guided demos for a cooling issue, an FCY pit window, and a clean race.

| Guided demo home | Race overview | Strategy workspace |
|---|---|---|
| ![Paddock Pulse home page with guided demos](dashboard-home.png) | ![Live Le Mans replay dashboard with track map, car status, and timing tower](dashboard-live.png) | ![Race strategy options and combined technical decision](dashboard-strategy.png) |

The project also includes a short, standalone pitch deck in [`presentation/`](presentation/index.html):

![Paddock Pulse presentation cover](presentation-cover.png)

## Dashboard workspaces

| Tab | What it shows |
|---|---|
| **Race overview** | Track map, standings, race-control state, event log, and the focus car. |
| **Vehicle health** | Simulated sensor readings, anomaly status, likely diagnosis, and failure-time estimate. |
| **Race strategy** | Pit options, race-condition assumptions, rival stop outlook, and expected trade-offs. |
| **Telemetry** | Sensor and lap traces over the replay timeline. |
| **Apex** | Replay-aware questions answered with read-only race tools and historical evidence. |
## Data transparency

The prototype uses the **2024 24 Hours of Le Mans** as its replay and **2023 Le Mans** as historical reference data. Race data is downloaded locally and is not committed to this repository.

| Input or output | What it represents |
|---|---|
| Lap times, sectors, pit stops, drivers, flags, classification, and trackside weather | Public Le Mans race data sourced from FIA WEC timing via [MotorsportDB](https://github.com/tobi/imsa_data). |
| Track layout | OpenStreetMap relation [2126739](https://www.openstreetmap.org/relation/2126739), under the ODbL. |
| Onboard temperatures, pressures, vibration, tyre, brake, and energy signals | **Simulated**, driven by real laps, stints, and weather. Team telemetry is not public. |
| Mechanical faults such as a cooling leak or gearbox wear | **Injected synthetic scenarios** with known evaluation ground truth. |
| Rain forecast feed | **Simulated** from the observed 2024 weather record; an archived forecast feed is unavailable. |
| Predictive-maintenance model | Learned from 2023 data and synthetic fault runs; evaluated on 2024 replay scenarios. |
| Strategy priors | Pit-loss and race-behavior estimates measured from 2023 timing data. |

The replay is useful for demonstrating and back-testing a decision workflow. It does not establish live-race performance or prove that a recommendation would improve a real race outcome.

## Evaluation snapshot

Repository evaluations report the following prototype results:

- In the cooling-leak scenario, the predictive model warned **1 hour 15 minutes** before the injected failure; a classic threshold alarm warned **11 minutes** before it.
- The clean 24-hour replay produced **zero false warnings** in the documented evaluation.
- In a strategy back-test, the "box this lap?" recommendation agreed with real team actions in **83% of 216 sampled decisions**. Agreement is a comparison with observed behavior, not proof of optimality.
- The combined-decision back-test saved all five cars in evaluated fault scenarios, with one extra stop and no technical stop recommendations in no-fault scenarios.

These are replay/back-test findings on the project datasets and scenarios, not deployment claims. See the implementation and evaluation commands below to reproduce them.

## Architecture

```mermaid
flowchart LR
  real["Public race timing and weather"] --> replay["FastAPI replay and analysis API"]
  simulated["Simulated sensors and fault scenarios"] --> replay
  history["2023 historical race data"] --> priors["Strategy priors and race-history retrieval"]

  replay <--> dashboard["Next.js dashboard"]
  replay --> health["Predictive health model"]
  replay --> strategy["Strategy simulator"]
  priors --> strategy
  replay --> decision["Combined decision engine"]
  dashboard --> api["Apex API"]
  api --> agent["Apex race engineer"]
  agent --> tools["Read-only race tools"]
  tools --> health
  tools --> strategy
  tools --> decision
  tools --> priors
```

| Area | Stack |
|---|---|
| Backend | Python 3.12+, FastAPI, NumPy, pandas |
| Frontend | Next.js 16, React 19, TypeScript, Tailwind CSS 4 |
| Race engineer | OpenAI API, configured server-side; read-only function tools |
| Tests | pytest, Vitest, React Testing Library |

## Run locally

### Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- Node.js 20 or 22 and npm

### Install and fetch race data

Run from the repository root in PowerShell, macOS, or Linux:

```bash
cd backend
uv sync
uv run python -m app.data.fetch

cd ../frontend
npm ci
```

The fetch command downloads the Le Mans 2023 and 2024 timing/weather files into `backend/data/raw/`.

### Start the services

Open two terminals from the repository root:

```bash
# Terminal 1: API at http://localhost:8000 (API docs: /docs)
cd backend
uv run uvicorn app.api.main:app --reload --port 8000
```

```bash
# Terminal 2: dashboard at http://localhost:3000
cd frontend
npm run dev
```

Open [http://localhost:3000](http://localhost:3000), choose a guided demo, and select **Start demo**. For a useful first walkthrough, choose **Protect the cooling system**. Start at the suggested speed, inspect Vehicle health, compare the Race strategy options, and review the combined decision.

### Configure Apex (optional)

Copy `backend/.env.example` to `backend/.env` and set `OPENAI_API_KEY`. The configured model defaults to `gpt-6-luna`; override it with `OPENAI_MODEL` if needed. Restart the backend after changing the file. The API key stays on the backend and must never be committed. Without a key, the replay, dashboard, health model, and strategy tools remain usable; Apex responses require the key.

## Tests and evaluation

```bash
# Backend tests
cd backend
uv run pytest
uv run pytest -m "not realdata"        # fast tests that do not need downloaded race data
uv run ruff check .
uv run ruff format --check .
```

```bash
# Frontend tests and checks
cd frontend
npm test
npm run typecheck
npm run lint
npm run build
```

Selected evaluation commands (run from `backend/`):

```bash
uv run python -m app.pm.evaluate
uv run python -m app.strategy.evaluate --quick
uv run python -m app.decision.evaluate --quick
uv run python -m app.agent.evaluate --limit 1   # requires OPENAI_API_KEY
```

## Repository map

```text
backend/app/data/       Race data catalog, downloaders, and track geometry
backend/app/sim/ Replay engine, vehicle signals, and fault scenarios
backend/app/pm/         Predictive-maintenance model and evaluation
backend/app/strategy/   Pit strategy priors, simulator, and evaluation
backend/app/decision/   Combined technical and strategy decisions
backend/app/agent/      Apex tools, retrieval, feedback, and evaluation
backend/app/api/        FastAPI routes and WebSocket race stream
backend/tests/          Backend unit, integration, and real-data tests
frontend/src/            Dashboard, charts, tabs, and client-side tests
presentation/            Standalone animated product pitch deck and assets
```

## Safety and project boundaries

- The application is an analysis prototype, not a vehicle-control system.
- AI and strategy recommendations are advisory and should be reviewed by people.
- Do not upload private telemetry, driver information, or secrets to the repository.
- Local `.env` files and downloaded race data are excluded from Git.

## License and attribution

The map uses OpenStreetMap data (c) OpenStreetMap contributors under the [ODbL](https://www.openstreetmap.org/copyright). The dashboard and bundled assets are provided for this project; see individual asset notices in `presentation/assets/`.
