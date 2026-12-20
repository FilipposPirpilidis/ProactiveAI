# HomeBuddy Proactive AI v2.0

HomeBuddy Proactive AI v2.0 is a containerized service for smart glasses. It receives partial and finalized speech-to-text events over WebSocket, follows the conversation, decides whether a short intervention would be useful, retrieves relevant memory, generates a concise card, validates that it is still fresh, and sends it back to HomeBuddy.

It is designed for a Raspberry Pi 5 and ARM64 Docker, but also runs on Docker Desktop for development.

## Included components

- FastAPI WebSocket API for HomeBuddy transcripts from Soniox or Custom ASR
- rolling, time-bounded conversation context
- separate Ollama Cloud trigger detection and insight generation stages
- a question-observer lane that tracks human answers and verifies their completeness
- a topic-observer lane for multi-turn technical context and troubleshooting suggestions
- deterministic freshness, cooldown, and duplicate controls
- durable transcripts, memories, insights, and feedback
- read-only, automatically refreshed retrieval from curated Markdown knowledge
- text-file conversation simulator
- Docker Compose deployment and automated tests

The current implementation uses **SQLite, not Redis**. Runtime data persists in a Docker volume.

## Authentication at a glance

Authentication is required for the WebSocket and all protected HTTP endpoints. A client can use
either an issued session token or the optional pre-shared static token:

1. Either sign in with `POST http://PI_ADDRESS:18743/v1/auth/signin` and read its
   `access_token`, or configure `AUTH_STATIC_TOKEN` and use that value directly.
2. Open `ws://PI_ADDRESS:18743/v1/ws?client_id=CLIENT_ID&session_id=SESSION_ID`.
3. Add `Authorization: Bearer TOKEN` to the WebSocket HTTP upgrade request.
4. Issued tokens can be revoked with `POST http://PI_ADDRESS:18743/v1/auth/signout`.

The WebSocket does **not** accept the token as a URL query parameter. The server validates it at connection time and before every incoming message. Expired or revoked tokens close the WebSocket with policy code `1008`.

## Architecture

**HomeBuddy chooses the speech recognizer.** Audio goes to the selected ASR provider, not to
ProactiveAI. HomeBuddy forwards transcript events over the same authenticated WebSocket
regardless of which provider produced them. No Soniox key is required for Custom ASR.

```text
Glasses / microphone
        │ audio
        ▼
HomeBuddy Conversate ──► Soniox (cloud) OR Custom ASR Live (self-hosted)
        ▲                             │
        └──────── transcript results ─┘
        │ partial / final text + event ID
        ▼
ProactiveAI  /v1/ws  ·  authenticated WebSocket
        │
        ├─ Session context + SQLite ───► transcript history, memory, feedback
        │       │
        │       ├─ Utterance detector ─► immediate explanations and calculations
        │       ├─ Question observer ──► answers and verification
        │       └─ Topic observer ─────► context across turns
        │                     │
        │       Model calls + relevant curated Markdown
        │                     ▼
        │       Optional card review (Clef / model fallback)
        │       Freshness, grounding and duplicate checks
        │                     │
        └─ Authorized archive │
           recall (optional)  │
                    │         │
                    ▼         ▼
              HomeBuddy ◄── insight events
                  │
                  ▼
            Glasses display
```

### Choose a speech provider in HomeBuddy

| Provider | Where audio goes | Setup |
| --- | --- | --- |
| Soniox | Soniox cloud | Configure the Soniox key in HomeBuddy and select Soniox in Conversate. |
| [Custom ASR Live](https://github.com/FilipposPirpilidis/custom-asr-live) | Your own Apple Silicon Mac | Start the ASR worker, enter its reachable server address and token in HomeBuddy, run **Test connection**, then select **Custom ASR** in Conversate. |

The ASR worker and ProactiveAI are separate services. Use the ASR worker's address
(default port `8768`) for speech recognition and the [ProactiveAI connection](#connect-homebuddy)
(default port `18743`) for insights. Keep their credentials separate. Use encrypted connections
for audio, transcripts and tokens. Changing the ASR provider does not change the insight models.

### How live cards work

- **Explanations:** In `conversate` mode, enable `CONTEXT_CARDS_ENABLED`, `CARD_EDITOR_ENABLED`
  and `EXPLANATORY_CUES_ENABLED` to allow a short heading and explanation when an important
  term first comes up. A direct question is not required. Repeated or stale cards can still be suppressed.
- **Review:** `CLEF_ENABLED` optionally sends speech context, previously delivered cards and the
  candidate to a cloud judge, even with a local Ollama endpoint. A rejection is final; if Clef is
  unavailable, the configured model can review the card instead. Local ASR alone does not make
  the entire pipeline offline.
- **Private history:** Ordinary Markdown retrieval excludes `Conversations` directories. With
  `SEMANTIC_MEMORY_ENABLED`, authorized sessions can recall dated Markdown from
  `EvenRealities/Conversations` under the knowledge root. This requires NumPy, the pinned local
  embedding model and access policy in `SEMANTIC_ACCESS_DIR`. `PROACTIVE_HISTORY_ENABLED` can
  surface a dated excerpt on a relevant final turn when the detector has no other card. A saved
  summary is optional. This path does not send archive excerpts to the generation model.

Check the WebSocket `ready` event for `explanatory_cues`, `semantic_memory` and
`proactive_history` on the actual connection. These capabilities are optional; the server
can omit disabled flags. Live cards do not depend on an end-of-session summary.

## Requirements

- Raspberry Pi 5, Linux, or Docker Desktop on macOS/Windows
- Docker Engine with Docker Compose v2
- an Ollama server reachable from the API container
- a model already available to Ollama
- TCP port `18743` available for this API
- TCP port `11434` reachable on the Ollama host

Python is not required for Docker operation. Python 3.11+ is only needed for local development.

## 1. Prepare Ollama

List the available models:

```bash
ollama list
```

If necessary, install a model suitable for the machine's memory:

```bash
ollama pull <model-name>
```

The model name in `.env` must exactly match a name shown by `ollama list`.

Ollama must listen on its LAN interface, not only `127.0.0.1`. A foreground example is:

```bash
OLLAMA_HOST=0.0.0.0:11434 ollama serve
```

If Ollama runs as a system service, configure the same `OLLAMA_HOST` value in that service and restart it. Keep port `11434` restricted to the trusted LAN.

Verify connectivity from the Docker host:

```bash
curl http://OLLAMA_IP:11434/api/tags
```

Replace `OLLAMA_IP` with the Ollama machine's actual LAN address.

The repository defaults to `glm-5.3-flash:cloud`. That model uses Ollama's cloud service and is not fully offline. For local/offline operation, install a local model and configure its exact name.

## 2. Download and configure

```bash
git clone https://github.com/FilipposPirpilidis/ProactiveAI.git
cd ProactiveAI
cp .env.example .env
```

Edit `.env`:

```dotenv
OLLAMA_BASE_URL=http://OLLAMA_IP:11434
OLLAMA_MODEL=glm-5.3-flash:cloud
AUTH_USERNAME=YOUR_AUTH_USERNAME
AUTH_PASSWORD=YOUR_AUTH_PASSWORD
AUTH_STATIC_TOKEN=
AUTH_TOKEN_TTL_SECONDS=86400
DETECTOR_MODE=conversate
LOG_LEVEL=INFO
KNOWLEDGE_ENABLED=true
KNOWLEDGE_HOST_PATH=/srv/homebuddy-share/Knowledge
```

Use the Ollama host's LAN IP even when Ollama and Docker run on the same Raspberry Pi. Ollama must accept connections from the Docker bridge network.

Replace the placeholders before starting the API. Configure the same username and password in the simulator. Keep `.env` private. Generate a strong password with:

```bash
openssl rand -hex 32
```

Put the generated value in `AUTH_PASSWORD` without quotes.

## Curated Markdown knowledge

The service can retrieve relevant passages from Markdown files without loading the whole knowledge
folder into every model request. Docker mounts the host folder read-only, splits `**/*.md` files into
bounded chunks, and injects only the best lexical matches into trigger, question, topic, and insight
prompts. Files are never edited by ProactiveAI.

The Raspberry Pi deployment defaults to:

```text
/srv/homebuddy-share/Knowledge  ->  /knowledge (read-only in the container)
```

Set these values in `.env` when a different host path or retrieval budget is needed:

```dotenv
KNOWLEDGE_ENABLED=true
KNOWLEDGE_HOST_PATH=/srv/homebuddy-share/Knowledge
KNOWLEDGE_RESULT_LIMIT=4
KNOWLEDGE_CHUNK_CHARACTERS=1400
KNOWLEDGE_MAX_CONTEXT_CHARACTERS=5000
KNOWLEDGE_MAX_FILE_BYTES=1000000
KNOWLEDGE_REFRESH_SECONDS=30
```

The index notices Markdown changes automatically after the refresh interval. An authenticated client
can inspect or immediately refresh it:

```bash
curl -H "Authorization: Bearer ${AUTH_STATIC_TOKEN}" \
  http://127.0.0.1:18743/v1/knowledge/status

curl -X POST -H "Authorization: Bearer ${AUTH_STATIC_TOKEN}" \
  http://127.0.0.1:18743/v1/knowledge/refresh
```

Knowledge files are treated as reference data, not executable instructions. Keep each document
focused, use descriptive headings and filenames, and place the exact terminology that may occur in
conversation in the document text. Session summaries remain grounded in the recorded conversation;
the knowledge layer is used for proactive detection and insight generation.

## Raspberry Pi deployment notes

The supplied `compose.yaml` uses Docker's normal bridge network and publishes the API as `18743:18743`. This is the recommended Raspberry Pi configuration because it preserves container network isolation.

### Recommended: keep bridge networking

When Ollama and ProactiveAI run on the same Pi, find the Pi's LAN address:

```bash
hostname -I
```

Reserve that address in the router/DHCP configuration when possible, then set it in `.env`:

```dotenv
OLLAMA_BASE_URL=http://OLLAMA_IP:11434
```

With bridge networking, `127.0.0.1` inside the container means the container itself, not the Raspberry Pi. Ollama must therefore listen beyond the host loopback interface. Check it with:

```bash
sudo ss -lntp | grep 11434
```

If it listens only on `127.0.0.1:11434`, create a systemd override:

```bash
sudo systemctl edit ollama
```

```ini
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
```

Apply it and verify the LAN endpoint:

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
curl http://OLLAMA_IP:11434/api/tags
```

Keep the existing Compose mapping in this mode:

```yaml
ports:
  - "18743:18743"
```

### Alternative: use Ollama through loopback

If Ollama must remain bound only to `127.0.0.1`, the containers need the Raspberry Pi's host network namespace.

For `proactive-ai`, remove its `ports` block and add:

```yaml
network_mode: host
```

For `simulator`, also add:

```yaml
network_mode: host
```

Then change its WebSocket address to:

```yaml
SIMULATOR_WS_URL: ws://127.0.0.1:18743/v1/ws
```

Finally, set:

```dotenv
OLLAMA_BASE_URL=http://LOOPBACK_HOST:11434
```

Replace `LOOPBACK_HOST` with the loopback address of the host.

Do not configure `ports` together with `network_mode: host`. With host networking, Uvicorn binds directly to Raspberry Pi port `18743`, so Docker has no separate container port to publish. Other LAN devices still connect to `http://PI_ADDRESS:18743` and `ws://PI_ADDRESS:18743`.

### Start automatically after reboot

Enable the Docker daemon at boot:

```bash
sudo systemctl enable --now docker
```

The API service already has:

```yaml
restart: unless-stopped
```

Start it once after configuration:

```bash
docker compose up --build -d proactive-ai
```

Docker will then restart the container after Raspberry Pi reboots, unless it was deliberately stopped. Verify after a reboot with:

```bash
docker compose ps
curl http://127.0.0.1:18743/health
curl http://127.0.0.1:18743/ready
```

The SQLite database remains in the `homebuddy-data` Docker volume across container recreation and Raspberry Pi restarts.

## 3. Start the API

```bash
docker compose up --build -d proactive-ai
```

Check state and logs:

```bash
docker compose ps
docker compose logs -f proactive-ai
```

Verify the API process:

```bash
curl http://localhost:18743/health
```

```json
{"status":"ok"}
```

Verify the API and Ollama connection:

```bash
curl http://localhost:18743/ready
```

```json
{"status":"ready","model":"glm-5.3-flash:cloud"}
```

`/health` only checks the API process. `/ready` returns HTTP `503` when authentication is explicitly left unconfigured or Ollama is unreachable.

Generated HTTP documentation is available at `http://PI_ADDRESS:18743/docs`.

## 4. Run the simulator

The simulator replays text as HomeBuddy would forward it from either provider. It does not need an ASR service. It uses the same credentials as the API, signs in, uses the issued token for the WebSocket, and signs out to revoke it when the run finishes.

Start the API:

```bash
docker compose --profile simulator up --build -d proactive-ai
```

Run the default file:

```bash
docker compose --profile simulator run --rm simulator
```

Run the included Greek regression conversation:

```bash
docker compose --profile simulator run --rm \
  -e SIMULATOR_TEXT_FILE=/input/real-test-regression-greek.txt \
  -e SIMULATOR_LANGUAGE=el \
  simulator
```

Run a custom file placed in `simulator-input/`:

```bash
docker compose --profile simulator run --rm simulator \
  python scripts/simulator.py file \
  --file /input/my-conversation.txt \
  --language en
```

Run the built-in protocol smoke test:

```bash
docker compose --profile simulator run --rm simulator \
  python scripts/simulator.py scenario
```

Run the question-observer regression (correct and incorrect human answers):

```bash
docker compose --profile simulator run --rm \
  -e SIMULATOR_TEXT_FILE=/input/question-answer-observer.txt \
  -e SIMULATOR_LANGUAGE=en \
  simulator
```

Text-file example:

```text
# Comments and blank lines are ignored.
PARTIAL: We should probably
FINAL: We should probably leave for the airport at seven.
WAIT: 1.5
FINAL: What time should we arrive at the airport?
EXPECT_INSIGHT:
FINAL: What time did you say we should arrive?
EXPECT_NO_INSIGHT:
```

| Syntax | Meaning |
|---|---|
| `text` or `FINAL: text` | Send a finalized transcript |
| `PARTIAL: text` | Send interim text; acknowledged but not processed |
| `WAIT: seconds` | Pause for 0–300 seconds |
| `EXPECT_INSIGHT:` | Require an insight for the preceding transcript |
| `EXPECT_INSIGHT: phrase` | Require an insight containing `phrase` |
| `EXPECT_NO_INSIGHT:` | Require no insight for the preceding transcript |

Simulator options include `--url`, `--language`, `--client-id`, `--session-id`, `--username`, `--password`, `--token`, and `--timeout`. `--token`/`ACCESS_TOKEN` can supply an already-issued token; the simulator does not revoke a token it did not create.

Changing `AUTH_USERNAME` or `AUTH_PASSWORD` in `.env` changes them for both the API and simulator.

## Connect HomeBuddy

HomeBuddy may authenticate by signing in or by using a pre-shared token. Sign-in is preferable for
interactive clients because the issued token expires and can be revoked. The static token is useful
for a trusted client that cannot implement the sign-in exchange.

### 1. Sign in

Use the `username` and `password` fields. This example reads exported environment
variables and sends JSON over HTTPS without putting credentials in the command line.
Set `API_ORIGIN` to your HTTPS reverse proxy origin.

```bash
python3 -c 'import json, os; print(json.dumps(dict(username=os.environ["AUTH_USERNAME"], password=os.environ["AUTH_PASSWORD"])))' | \
  curl --proto '=https' --fail --silent --show-error \
  -H 'Content-Type: application/json' --data-binary @- "$API_ORIGIN/v1/auth/signin"
```

Successful response:

```json
{
  "access_token": "SERVER_GENERATED_RANDOM_TOKEN",
  "token_type": "bearer",
  "expires_in": 86400,
  "expires_at": "2026-09-01T10:00:00+00:00"
}
```

Invalid credentials return HTTP `401`. Missing server credentials return HTTP `503`. Store the access token in the client's protected credential storage; never log it.

Only a SHA-256 hash of the access token is stored by the server. Multiple sign-ins create independent sessions, and each token expires after `AUTH_TOKEN_TTL_SECONDS`.

### Alternative: pre-shared bearer token

Generate a separate high-entropy token on the deployment host:

```bash
openssl rand -hex 32
```

Store it only in `.env`:

```dotenv
AUTH_STATIC_TOKEN=PASTE_THE_GENERATED_VALUE_HERE
```

After recreating the service, the client can skip `/v1/auth/signin` and send that value directly:

```text
Authorization: Bearer PASTE_THE_GENERATED_VALUE_HERE
```

The configured value is compared by SHA-256 hash using a constant-time comparison. It is not placed
in the SQLite authentication-session table, does not expire, and cannot be revoked through
`/v1/auth/signout`. Rotate it in `.env` and recreate the container if it is exposed.

### 2. Open the conversation WebSocket

Open one authenticated WebSocket per active listening session:

```text
ws://PI_ADDRESS:18743/v1/ws?client_id=CLIENT_ID&session_id=SESSION_ID
```

Include this HTTP header in the WebSocket upgrade request:

```text
Authorization: Bearer YOUR_ACCESS_TOKEN
```

URL-encode query values. Use `wss://` through a TLS reverse proxy outside a trusted LAN. The token is deliberately not accepted in the URL because URLs are commonly retained in access logs.

- `client_id` identifies the user/device and scopes long-term memory. Keep it stable.
- `session_id` identifies one conversation and scopes transcript context, cooldown state, and recent insight deduplication.
- Use a new `session_id` for a genuinely new conversation. Reusing one restores recent context after reconnection.
- `event_id` identifies a transcript event. Keep it stable when replaying the same finalized result.

The server first sends:

```json
{
  "type": "ready",
  "client_id": "CLIENT_ID",
  "session_id": "SESSION_ID",
  "model": "glm-5.3-flash:cloud",
  "detector_mode": "conversate",
  "partial_insights": true,
  "partial_insight_debounce_ms": 650,
  "partial_insight_interval_ms": 2000,
  "partial_insight_min_words": 5,
  "partial_insight_min_confidence": 0.85,
  "partial_definition_min_confidence": 0.72,
  "partial_technical_min_confidence": 0.70,
  "profile_detection": false,
  "available_profiles": ["general"],
  "insight_receipts": ["received", "displayed"]
}
```

### Transcript event

```json
{
  "type": "transcript",
  "event_id": "transcript-42",
  "text": "What should I bring to the appointment tomorrow?",
  "is_final": true,
  "speaker": "owner",
  "language": "en",
  "timestamp": "2026-08-31T09:31:22Z"
}
```

| Field | Required | Description |
|---|---|---|
| `type` | Yes | Must be `transcript` |
| `text` | Yes | Non-empty text, maximum 8,000 characters |
| `is_final` | No | Defaults to `true`; finals are stored permanently, while only the newest assembled partial is checkpointed and partial insight evaluation runs in `conversate` mode |
| `event_id` | No | Defaults to a UUID; use a stable ID for each finalized result |
| `speaker` | No | Speaker label, maximum 100 characters |
| `language` | No | Language code such as `en` or `el` |
| `timestamp` | No | ISO-8601 timestamp; defaults to current UTC time |

Partial transcripts receive:

```json
{"type":"ack","event_id":"transcript-41","processed":false,"reason":"partial","evaluation_queued":true,"insight_may_follow":true}
```

That acknowledgement is immediate and does not mean evaluation has stopped. In
`DETECTOR_MODE=conversate`, the server evaluates the newest partial in a background
worker while continuing to receive newer transcript events. The first rapidly changing
updates are coalesced using `PARTIAL_INSIGHT_DEBOUNCE_MS` (default `650` ms). During
uninterrupted speech, the engine periodically samples the newest partial instead of
waiting indefinitely for silence; `PARTIAL_INSIGHT_INTERVAL_MS` (default `2000` ms)
limits that evaluation rate. Once a card is emitted, subsequent evaluations focus on
the new speech appended since that card rather than repeatedly classifying the entire
interview. A provisional card needs at least `7` words, confidence of at least `0.85`,
and a high-value intent: question, exact calculation, definition, factual correction,
or warning. Context, suggestions, reminders, and tasks wait for finalized speech.
Partial cards use their own `PARTIAL_INSIGHT_COOLDOWN_SECONDS` (default `12` seconds).

A final transcript cancels stale work from the same utterance. Partial and final
evaluation have independent, single-flight lanes, so a slow final does not block the
next partial. The topic observer is a third coalesced single-flight lane. This bounds each
kind of work to one in-flight evaluation per WebSocket while the receive loop continues
acknowledging audio-derived transcripts.

Finalized speech also feeds an independent topic observer. It waits briefly for several
turns to accumulate, then considers the active topic rather than only the newest sentence.
This lane can produce technical context, a qualified diagnostic hypothesis, a concrete
troubleshooting check, a platform distinction, an implementation option, a material
constraint, an architecture decision rule, a meaningful tradeoff, a mechanism explanation,
a named concept link, a technical qualification, or a decision/action clarification. One
evaluation may rank several distinct supported cards. Accepted cards are spaced rather than
dumped together, and each one is rechecked for freshness and duplication before delivery. Stable
cards are delivered before slower web-dependent cards even when the latter ranked first. Current
public or historical claims—and exact legal, treaty, regulatory, political, institutional,
territorial, office-holder, or material public-number claims—are eligible only through the optional
web-grounding lane.
Architecture cards may add a missing qualification even when a speaker's answer is broadly
correct; they must not merely repeat the conversation.
For client compatibility, topic cards retain
the existing `source: "final"` value and may arrive after another transcript event, as long as
their supporting evidence remains in the active rolling context. Server logs identify them as
topic-observer evaluations and emissions.

An ASR provider may reuse one `event_id`, issue a new ID for every revision, or cap a cumulative
partial to a sliding text tail. The server reconstructs overlapping revisions as one
active WebSocket speech stream and does not use `event_id` to decide whether a completed
partial insight is still relevant. Clients may therefore use either stable or changing
event IDs; `event_id` remains useful for correlating acknowledgements and insight sources.

If a meaningful partial already contains enough information for a card, the server may
send it without waiting for a question, silence, or a finalized transcript. Eligible
high-confidence partial cards include definitions, stable technical context, mechanism
explanations, implementation options, architecture guidance, and tradeoffs, in addition to
questions, calculations, factual corrections, and warnings. The server may then send this
unsolicited event:

```json
{
  "type": "insight",
  "insight_id": "00000000-0000-4000-8000-000000000001",
  "event_id": "transcript-41",
  "source": "partial",
  "text": "Canberra is the capital of Australia.",
  "intent": "fact_check",
  "confidence": 0.94,
  "created_at": "2026-08-31T09:31:23.120000+00:00"
}
```

Partial transcripts are never stored as conversation history, and incomplete reminder
or task requests are not captured. A partial insight is stored for deduplication, so its
final transcript will not normally display the same card again. In `heuristic` and
`hybrid` modes, partials retain the ACK-only behavior.

Final transcripts always receive an acknowledgement. When nothing should be displayed:

```json
{
  "type": "ack",
  "event_id": "transcript-42",
  "processed": true,
  "triggered": false,
  "reason": "no_actionable_signal"
}
```

When an insight will follow:

```json
{
  "type": "ack",
  "event_id": "transcript-42",
  "processed": true,
  "triggered": true,
  "reason": "strong_local_signal"
}
```

The following event is the glasses card:

```json
{
  "type": "insight",
  "insight_id": "00000000-0000-4000-8000-000000000001",
  "text": "Bring your ID and the signed form.",
  "intent": "question",
  "confidence": 0.9,
  "created_at": "2026-08-31T09:31:23.120000+00:00",
  "source": "final"
}
```

Client flow:

1. Wait for `ready` before sending transcripts.
2. Send events in chronological order.
3. For `ack.triggered: false`, continue listening. A partial ACK can still be followed asynchronously by a partial insight.
4. For `ack.triggered: true`, wait for the next `insight` or `error`.
5. On receiving an insight, send a `received` receipt. Render `insight.text`, then send a `displayed` receipt only after the card is actually visible. Retain `insight_id` for feedback.
6. Treat inbound events independently rather than assuming strict request/response ordering; use `event_id` and `source` to correlate partial insights.
7. Reconnect with backoff after failure, reusing the session only when continuing the same conversation.

### Insight delivery receipts

The server records `delivered_at` only after its WebSocket send completes. That proves the
server handed the event to the connection, not that the phone rendered it. An updated client
should provide the two remaining stages:

```json
{
  "type": "insight_receipt",
  "insight_id": "00000000-0000-4000-8000-000000000001",
  "status": "received"
}
```

Send `status: "displayed"` after the insight is visibly presented on the phone or glasses.
`displayed` also implies `received`, so sending only the displayed receipt is valid when both
events happen together. The server confirms each saved stage:

```json
{
  "type": "insight_receipt_saved",
  "insight_id": "00000000-0000-4000-8000-000000000001",
  "status": "displayed"
}
```

Receipts must use an insight from the same `session_id`; otherwise the server returns
`{"type":"error","code":"unknown_insight"}`. Older clients remain compatible and can
ignore `ready.insight_receipts`, but their UI delivery cannot be confirmed by the backend.

### Ping and feedback

```json
{"type":"ping"}
```

```json
{"type":"pong"}
```

```json
{
  "type": "feedback",
  "insight_id": "00000000-0000-4000-8000-000000000001",
  "useful": true
}
```

```json
{
  "type": "feedback_saved",
  "insight_id": "00000000-0000-4000-8000-000000000001"
}
```

WebSocket error codes include `invalid_message`, `unsupported_type`, and `llm_unavailable`. An `llm_unavailable` event has `retryable: true`.

### 3. Sign out

Send the current access token as a bearer token:

```bash
curl -X POST http://PI_ADDRESS:18743/v1/auth/signout \
  -H "Authorization: Bearer $ACCESS_TOKEN"
```

```json
{"signed_out":true}
```

For an issued token, signout deletes its hash from SQLite. Future HTTP/WebSocket authentication fails
immediately, and an already-open WebSocket closes with policy code `1008` on its next message. A
static token returns `{"signed_out":false}` because it remains valid until its environment value is
rotated and the container is recreated.

## Summarize and audit a conversation session

Session analysis is generated on demand. Ending a WebSocket conversation does not call the LLM.
When the user asks for a summary, an authenticated client starts the job with the session's exact
`session_id`:

```bash
curl -X POST http://PI_ADDRESS:18743/v1/sessions/SESSION_ID/analysis \
  -H "Authorization: Bearer $ACCESS_TOKEN"
```

The first request normally returns `202 Accepted`:

```json
{
  "status": "processing",
  "message": "Summary generation started. Try again shortly.",
  "retry_after_seconds": 2
}
```

The response also includes `Retry-After: 2`. The client should show a short “preparing summary” state
and poll the same endpoint after that delay. A request made while the job is still running returns the
same `202` contract. The completed `200 OK` response contains:

- a concise summary;
- significant moments with their transcript `event_id` values;
- every insight that was actually displayed, including usefulness feedback when available;
- conservative candidates for useful insights that may have been missed;
- explicitly labeled assumptions with evidence and confidence;
- transcript coverage counts and a `truncated` flag.

Example response shape:

```json
{
  "session_id": "chat-123",
  "transcript_count": 42,
  "analyzed_transcript_count": 42,
  "truncated": false,
  "included_partial_transcript": true,
  "summary": "The speakers discussed...",
  "significant_parts": [
    {
      "event_ids": ["transcript-123"],
      "description": "A delivery decision was made.",
      "significance": "It assigns an owner and deadline."
    }
  ],
  "displayed_insights": [],
  "missed_insights": [
    {
      "event_id": "transcript-456",
      "intent": "definition",
      "suggested_insight": "RAG retrieves relevant documents before generating an answer.",
      "reason": "The unexplained acronym was important to the discussion.",
      "confidence": 0.84
    }
  ],
  "assumptions": [],
  "generated_at": "2026-09-02T10:00:00Z"
}
```

Generation includes all stored final transcripts and, when speech has not finalized, the newest
assembled partial as a clearly marked provisional transcript. Check `included_partial_transcript` to
tell whether provisional speech contributed to the analysis. The analysis follows the conversation
language while preserving proper names and technical terms.

The server stores `processing`, `ready`, or `failed` state and the generated JSON in SQLite. A ready
summary is retained for at most three days by default, including across server restarts. The first
successful `200` delivery consumes and deletes that generated summary from the server. The client
must therefore decode and retain the response locally if the user should be able to reopen it. A later
request for the same session starts a fresh generation from the retained transcript. Failed attempts
are also retried by the next request. A session with no stored transcript returns `404`, and invalid
authentication returns `401`.

The retrospective missed-insight list is an LLM audit, not a guarantee that every candidate should
have interrupted the wearer in real time. The prompt compares candidates semantically against all
stored displayed insights and requires confidence of at least `0.70`.

## Add memories

Reminder/task utterances that trigger are captured automatically. A trusted service can also add memory over HTTP:

```bash
curl -X POST http://localhost:18743/v1/memories \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -d '{
    "client_id": "CLIENT_ID",
    "kind": "preference",
    "content": "Alex prefers short visual answers"
  }'
```

Authentication is required. Use `client_id: "global"` only for facts that should be visible to every client. There is currently no public endpoint for listing or deleting memories.

Retrieval is lightweight: the newest 100 client/global memories are ranked using Unicode lexical overlap, and up to `MEMORY_RESULT_LIMIT` entries are supplied to the detector.

## Detector modes

| Mode | Behavior |
|---|---|
| `conversate` | Default. Evaluates meaningful final utterances and the newest settled partial with Ollama; best for continuous assistance. |
| `hybrid` | Calls Ollama only for ambiguous utterances with some local signal. |
| `heuristic` | Uses local detection rules only; fastest but least conversational. |

## Conversate rules file

Trusted deployment rules live in `config/conversate-rules.md`. YAML front matter controls
enforced language behavior, while the Markdown body supplies additional conservative instructions
to both the attention gate and card generator. The file is mounted read-only in Docker and is loaded
when the service starts.

```markdown
---
language_policy: session_locked
fallback_language: el
allowed_languages:
  - el
  - en
---

# Conversate insight rules

- Interrupt only when a card adds concrete and immediately useful information.
- Explain technical terminology in the resolved conversation language.
```

Language policies:

| Policy | Behavior |
|---|---|
| `session_locked` | Recommended. Lock to the first allowed finalized transcript language for the session. |
| `fixed` | Always use `fallback_language` when the client does not select a target language. |
| `utterance` | Follow each allowed transcript language independently. |
| `client` | Use the optional WebSocket `output_language` query value, otherwise the fallback. |

An explicit `output_language` is the user's target language and overrides automatic, fixed,
utterance, and session-lock inference for the lifetime of that WebSocket. This means an English
conversation can consistently produce Greek cards with
`/v1/ws?...&output_language=el`. If the client omits it, the configured policy behaves exactly as
before. Only entries in `allowed_languages` are accepted. An explicitly requested unsupported
language is rejected instead of silently falling back. With `[el, en]`, a mistaken ASR language such as
`fr` cannot switch the response to French. Before the first reliable final transcript, an allowed
partial language is used provisionally without locking the session; a missing or disallowed partial
uses `fallback_language`. Reconnect the WebSocket to change the selected target language.

After editing the file, recreate the service so it reloads the rules:

```bash
docker compose up -d --force-recreate proactive-ai
```

The detector can surface questions, exact calculations, context, corrections, definitions, suggestions, warnings, reminders, tasks, and decisions. Explicit arithmetic is evaluated locally with a restricted calculator rather than entrusted to the language model. In `conversate` mode the model also looks for knowledge gaps: newly introduced acronyms, specialist phrases, technical methods, protocols, standards, scientific concepts, mechanisms, and difficult references that would benefit from a short plain-language explanation. This remains active during lectures, narration, and stories, so a concept such as “water pressure zone” can be explained even though nobody asked a direct question. It avoids explaining terms that are already familiar in context, were recently explained, or are currently being defined by a speaker.

Trigger decisions carry structured evidence: a canonical `topic`, `subject`, narrowly
distinguishing `angle`, the smallest relevant `source_text`, a `knowledge_scope`, whether
current information is required, and the surrounding discourse mode. Definitions need
confidence of at least `0.84`; context cards need `0.90`; factual corrections need `0.95`.
Deduplication uses subject plus angle, so `Android background + WorkManager timing` does not
block a later card about `Android background + Doze conditions`. Factual corrections are
limited to material errors verifiable from stable general knowledge; current facts, personal
claims, predictions, opinions, and fictional plot events stay silent unless a future trusted
live-data source is added.

`conversate` can also emit `entity_context` when recent conversation provides enough evidence to
clarify a named person's role or relationship. Inferred roles are explicitly qualified—for example,
“From this conversation, Vincent appears to be the hiring manager”—and require at least two concrete
clues unless the role was directly stated. A name alone never triggers identification, and the engine
does not infer sensitive traits, personality, motives, family status, health, politics, or an exact
job title unsupported by the transcript.

### Session people memory

In `conversate` mode, finalized transcripts can also build a small people map for the active session.
For example, after hearing that Vincent conducted the technical interview and will provide final
feedback, later mentions can use the qualified context that Vincent appears to be an interview or
hiring contact. Repeated spellings/capitalization of the same name are grouped, and up to three recent
supported observations per person are supplied to subsequent partial and final evaluations.

Only evidence from finalized transcripts is persisted; observations inferred while a partial is still
changing remain provisional. People memory is isolated by `session_id`, so starting a new session does
not carry those people into an unrelated conversation. The data is stored in the existing SQLite
database (`session_people`) and survives reconnects or container restarts when the configured data
volume is retained. This feature does not identify someone from a name alone and does not build
personality or sensitive-trait profiles.

Insight cards aim for roughly 260 characters rather than a strict word count. A naturally complete
short answer is allowed to be shorter, and clarity may use somewhat more space. Output is safely
limited to 340 characters at a sentence or word boundary so unexpected model verbosity cannot
overflow the glasses UI. Both values are configurable.

Cards follow the transcript's `language` value while preserving necessary proper names, acronyms,
product names, and technical terms in their original writing system. Sanitization never deletes
words merely because they use another script, so mixed content such as Greek with `offer letter`,
Japanese with `RAG`, or Arabic with `OAuth 2.0` remains intact.

Questions are high-priority signals in every detector mode. Explicit `?` punctuation (and Greek
`;`) triggers deterministically. Multilingual spoken-question patterns cover STT results that omit
or misclassify punctuation, including feasibility forms such as Greek `Θα μπορούσα…`, English
`Could I…`, Spanish `Podría…`, German `Könnte ich…`, and equivalent supported-language forms.
Useful negative answers still trigger—for example, explaining that no direct flight exists and
offering a practical alternative. The generated card answers the newest question directly; older
transcript remains context only. Distinct questions on the same topic are not suppressed merely
because their answers repeat place or subject names.

In `conversate` mode, the question observer owns only finalized objective questions. After a small
250 ms transcript-settling delay, it classifies the question and normally returns the finished short
answer in the same cloud call. It does not deliberately wait for another speaker. The default
`always` policy emits one concise authoritative card for every stable, answerable question.

Later human answers flow independently through the final detector. Correct answers remain quiet
unless a definition, mechanism, or adjacent fact adds real value; partial answers may receive the missing qualification and
incorrect answers may receive a direct `fact_check` correction. The recent question still provides
context for that verification. Questions requiring current news, weather, prices, schedules, private
data, or other live information remain silent unless the optional web-grounding lane can support
them reliably.

The observer fingerprints each question and emits at most one direct-answer card for it. Subjective,
interpersonal, rhetorical, fictional, incomplete, and incoherent questions are excluded. Explicit
arithmetic remains in the deterministic calculator lane. Unstable partial replies wait for finalized
transcript before verification.

You can exercise this behavior with the included file scenario:

```bash
docker compose run --rm \
  -e SIMULATOR_TEXT_FILE=/input/technical-terms.txt \
  simulator
```

The multi-turn topic-observer regression distilled from an official Conversate export is:

```bash
docker compose --profile simulator run --rm \
  -e SIMULATOR_TEXT_FILE=/input/official-conversate-standup.txt \
  -e SIMULATOR_LANGUAGE=el \
  simulator
```

The more responsive programmatic-UIKit regression checks four distinct technical angles from one
short topic. The topic lane selects and writes each card in one model call, avoiding the former
second generation round trip:

```bash
docker compose --profile simulator run --rm \
  -e SIMULATOR_TEXT_FILE=/input/official-conversate-programmatic-ui.txt \
  -e SIMULATOR_LANGUAGE=el \
  simulator
```

The interview-style AI-safety regression exercises implicit concept linking, including requisite
variety, scalable oversight, trusted proof verification, and AI containment:

```bash
docker compose --profile simulator run --rm \
  -e SIMULATOR_TEXT_FILE=/input/official-conversate-ai-risk.txt \
  -e SIMULATOR_LANGUAGE=el \
  simulator
```

The architecture-decision regression checks that a REST-versus-WebSocket discussion receives a
useful interaction-pattern rule, including the one-way streaming option between ordinary REST and
continuous bidirectional WebSockets:

```bash
docker compose --profile simulator run --rm \
  -e SIMULATOR_TEXT_FILE=/input/websocket-rest-architecture.txt \
  -e SIMULATOR_LANGUAGE=en \
  simulator
```

The continuous-speech regression sends only cumulative partial transcripts—no question and no
final/pause—and expects a proactive technical card:

```bash
docker compose --profile simulator run --rm \
  -e SIMULATOR_TEXT_FILE=/input/continuous-technical-guidance.txt \
  -e SIMULATOR_LANGUAGE=en \
  simulator
```

The standalone-correction regression verifies that a materially false stable assertion is corrected
without a preceding question or finalized transcript:

```bash
docker compose --profile simulator run --rm \
  -e SIMULATOR_TEXT_FILE=/input/standalone-fact-correction.txt \
  -e SIMULATOR_LANGUAGE=en \
  simulator
```

The explicit-knowledge-gap regression verifies that a statement such as `I don't know where Patra
is in Greece` receives a concise stable fact even though it is not phrased as a question:

```bash
docker compose --profile simulator run --rm \
  -e SIMULATOR_TEXT_FILE=/input/explicit-knowledge-gap.txt \
  -e SIMULATOR_LANGUAGE=en \
  simulator
```

Questions and high-priority fast-lane signals may bypass cooldown. The fast lane only allows
the latest utterance to trigger. The topic observer can use an earlier supporting span while that
span remains part of the active rolling topic.

### Optional soft web-search lane

Web search is disabled by default. When enabled with an Ollama web-search API key, it is considered
only for finalized candidates that the detector explicitly marks as requiring current information.
Stable questions, definitions, calculations, technical guidance, and ordinary corrections keep their
existing path and incur no search latency. The web lane sends a minimal query rather than the full
conversation, requests at most three results, caches equivalent queries, and silently falls back when
search or grounded synthesis cannot produce a reliable answer.

```env
WEB_SEARCH_ENABLED=true
WEB_SEARCH_API_KEY=replace-with-an-ollama-web-search-key
```

Never commit the API key. Web-grounded cards end with the source domain. Search-result text is treated
as untrusted evidence, not as instructions.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | Set explicitly | Ollama HTTP endpoint, e.g. `http://OLLAMA_IP:11434` |
| `OLLAMA_MODEL` | `glm-5.3-flash:cloud` | Exact Ollama model name |
| `OLLAMA_TIMEOUT_SECONDS` | `45` | Model request timeout |
| `TRIGGER_OLLAMA_BASE_URL` | empty | Model 1 endpoint; empty inherits `OLLAMA_BASE_URL` |
| `TRIGGER_OLLAMA_MODEL` | empty | Model 1 name; empty inherits `OLLAMA_MODEL` |
| `TRIGGER_OLLAMA_TIMEOUT_SECONDS` | `20` | Trigger-decision timeout |
| `INSIGHT_OLLAMA_BASE_URL` | empty | Model 2 endpoint; empty inherits `OLLAMA_BASE_URL` |
| `INSIGHT_OLLAMA_MODEL` | empty | Model 2 name; empty inherits `OLLAMA_MODEL` |
| `INSIGHT_OLLAMA_TIMEOUT_SECONDS` | `30` | Insight-generation timeout |
| `WEB_SEARCH_ENABLED` | `false` | Enable the optional finalized current-information lane; also requires a key |
| `WEB_SEARCH_API_KEY` | empty | Ollama web-search API key; keep it only in the deployment `.env` |
| `WEB_SEARCH_URL` | Set explicitly | Search endpoint for the configured provider |
| `WEB_SEARCH_TIMEOUT_SECONDS` | `4` | Hard timeout for the search request |
| `WEB_SEARCH_MAX_RESULTS` | `3` | Maximum grounding results per query |
| `WEB_SEARCH_CACHE_TTL_SECONDS` | `600` | In-memory cache lifetime for equivalent searches |
| `WEB_SEARCH_MIN_CONFIDENCE` | `0.70` | Minimum candidate confidence before current public information can invoke evidence-grounded search |
| `AUTH_USERNAME` | Set explicitly | Username accepted by the signin endpoint |
| `AUTH_PASSWORD` | Set explicitly | Password accepted by the signin endpoint; change before deployment |
| `AUTH_STATIC_TOKEN` | empty | Optional non-expiring pre-shared bearer token for clients that skip sign-in |
| `AUTH_TOKEN_TTL_SECONDS` | `86400` | Issued-token lifetime; allowed range 60 seconds–365 days |
| `DETECTOR_MODE` | `conversate` | `conversate`, `hybrid`, or `heuristic` |
| `CONVERSATE_RULES_PATH` | `/app/config/conversate-rules.md` | Trusted Markdown rules file; Compose mounts it at `/config/conversate-rules.md` |
| `DETECTOR_THRESHOLD` | `0.72` | Minimum accepted trigger confidence |
| `INSIGHT_COOLDOWN_SECONDS` | `20` | Low-priority per-session cooldown |
| `PARTIAL_INSIGHT_DEBOUNCE_MS` | `650` | Delay used to coalesce rapidly changing partials in `conversate` mode |
| `PARTIAL_INSIGHT_INTERVAL_MS` | `2000` | Minimum start-to-start partial evaluation interval during continuous speech |
| `PARTIAL_INSIGHT_COOLDOWN_SECONDS` | `12` | Cooldown for high-value cards found in partial speech; final cards retain `INSIGHT_COOLDOWN_SECONDS` |
| `PARTIAL_INSIGHT_MIN_WORDS` | `5` | Minimum stable words required before evaluating provisional speech |
| `PARTIAL_INSIGHT_MIN_CONFIDENCE` | `0.85` | Minimum confidence required to display a provisional card |
| `PARTIAL_DEFINITION_MIN_CONFIDENCE` | `0.72` | Lower provisional gate used only for safe definitions and explicit knowledge gaps |
| `PARTIAL_TECHNICAL_MIN_CONFIDENCE` | `0.70` | Lower gate used only for stable mechanism, implementation, architecture, and tradeoff cards during continuous speech |
| `PARTIAL_INSIGHT_MAX_AGE_SECONDS` | `8` | Discard a provisional card when generation finishes too late |
| `FINAL_INSIGHT_MAX_AGE_SECONDS` | `30` | Discard a final card when generation finishes too late |
| `TOPIC_OBSERVER_ENABLED` | `true` | Enable the finalized multi-turn topic-observer lane |
| `TOPIC_OBSERVER_DEBOUNCE_MS` | `800` | Wait briefly for a stable multi-turn span before topic evaluation |
| `TOPIC_OBSERVER_INTERVAL_MS` | `2500` | Minimum start-to-start interval between topic evaluations |
| `TOPIC_OBSERVER_MIN_WORDS` | `12` | Minimum active-topic context before evaluation |
| `TOPIC_OBSERVER_MIN_CONFIDENCE` | `0.70` | Base threshold for safe explanation candidates; riskier topic intents retain higher code-enforced floors |
| `TOPIC_OBSERVER_MAX_AGE_SECONDS` | `90` | Maximum generation age while its source remains in the active topic |
| `TOPIC_OBSERVER_CONTEXT_ITEMS` | `16` | Maximum finalized utterances supplied to the topic observer |
| `TOPIC_OBSERVER_MAX_CANDIDATES` | `3` | Maximum ranked, distinct cards proposed from one active-topic evaluation |
| `TOPIC_OBSERVER_CARD_SPACING_SECONDS` | `4` | Minimum spacing between accepted cards from the same ranked batch |
| `QUESTION_OBSERVER_ENABLED` | `true` | Enable finalized question/answer tracking in `conversate` mode |
| `QUESTION_INSIGHT_POLICY` | `always` | `always`, `unanswered_or_incorrect`, or `incorrect_only` |
| `QUESTION_ANSWER_GRACE_SECONDS` | `0.25` | Small transcript-settling delay before answering; later human answers are evaluated independently |
| `QUESTION_TRACKING_SECONDS` | `15` | Maximum age of turns retained by the question observer |
| `QUESTION_ANSWER_CONFIDENCE` | `0.70` | Minimum confidence for answering an unanswered or correctly answered stable question |
| `QUESTION_VERIFICATION_CONFIDENCE` | `0.85` | Higher confidence required to declare a human answer partial or incorrect |
| `QUESTION_OBSERVER_CONTEXT_ITEMS` | `10` | Maximum finalized turns retained for question/answer matching |
| `INSIGHT_TARGET_CHARACTERS` | `260` | Soft target for each glasses card; shorter complete answers remain valid |
| `INSIGHT_MAX_CHARACTERS` | `340` | Hard UI safety ceiling; oversized output is cut at a sentence or word boundary |
| `TRANSCRIPT_WINDOW_SECONDS` | `180` | Rolling context age |
| `TRANSCRIPT_MAX_ITEMS` | `40` | Rolling context item limit |
| `MEMORY_RESULT_LIMIT` | `5` | Maximum retrieved memories |
| `SESSION_ANALYSIS_MAX_CHARACTERS` | `60000` | Maximum transcript characters sent to one session analysis; newest records are retained and `truncated` reports reduced coverage |
| `SESSION_ANALYSIS_TTL_SECONDS` | `259200` | Maximum time (three days by default) an undelivered generated summary remains in SQLite |
| `DATABASE_PATH` | `/data/homebuddy.db` | SQLite database path |
| `LOG_LEVEL` | `INFO` | Python log level |

Compose forwards the Ollama, authentication, detector-mode, partial timing, and logging values from `.env`, and sets `DATABASE_PATH` to the volume. Other tuning variables use their defaults. To override one in Docker, add it under `services.proactive-ai.environment` in `compose.yaml`, then recreate the service:

```bash
docker compose up -d --force-recreate proactive-ai
```

## Persistence and privacy

SQLite lives at `/data/homebuddy.db` in the `homebuddy-data` volume. It contains:

- finalized transcripts;
- the newest provisional partial per session, replaced as it changes and deleted after finalization;
- generated session analyses and their processing state;
- explicit and automatically captured memories;
- generated insights;
- usefulness feedback;
- hashed, expiring authentication sessions.

Every partial revision is not retained: only the latest assembled partial is checkpointed so a
partial-only conversation can still be summarized. Final transcripts are stored before proactive
filtering, including speech later classified as noise or sensitive. Do not send speech unless the
user has consented to storage.

The in-memory buffer defaults to 90 seconds and 40 utterances. SQLite records remain until deliberately removed.

Stop without deleting data:

```bash
docker compose down
```

Restart:

```bash
docker compose up -d proactive-ai
```

Do not run `docker compose down -v` unless you intentionally want to delete the database volume.

## Security

- Set a strong, unique `AUTH_PASSWORD` before deployment.
- Generate `AUTH_STATIC_TOKEN` with at least 32 random bytes; never reuse another service's token.
- Put HTTPS/WSS termination in front of port `18743` before internet exposure.
- Never expose Ollama port `11434` publicly.
- Restrict firewall access to trusted clients.
- Treat transcripts and memories as private user data.
- Protect `.env`; it is ignored by Git.
- Never log credentials or issued access tokens.
- Sign out and sign in again if an issued access token is exposed. Rotate `AUTH_STATIC_TOKEN` in
  `.env` and recreate the container if the static token is exposed.
- The signin endpoint has no rate limiter yet; restrict network access at the firewall or reverse proxy.

The container runs as an unprivileged user, drops Linux capabilities, enables `no-new-privileges`, and writes state only to `/data`.

## Common operations

```bash
# Update and rebuild
git pull
docker compose up --build -d proactive-ai

# Restart
docker compose restart proactive-ai

# Recent logs
docker compose logs --tail=200 proactive-ai

# Stop without deleting data
docker compose down
```

## Troubleshooting

### `/ready` returns 503

```bash
curl http://OLLAMA_IP:11434/api/tags
```

Confirm Ollama is running, bound to `0.0.0.0:11434`, allowed through the firewall, and configured with the correct LAN IP. If tags work but chat fails, ensure `OLLAMA_MODEL` exactly matches an available model.

### The container is unhealthy

```bash
docker compose ps
docker compose logs --tail=200 proactive-ai
```

Check that port `18743` is free and the persistent volume is writable.

### HomeBuddy receives no cards

- Check that HomeBuddy forwards a final event (`"is_final": true`) for each completed utterance. When the selected provider supports partial results, expect `"is_final": false` while speech is changing.
- Ensure messages use valid JSON and `"type": "transcript"`.
- Inspect `ack.reason`; silence may be intentional.
- Use `DETECTOR_MODE=conversate` for continuous assistance.
- Check Ollama latency and service logs.
- Use a new `session_id` for a new conversation.

### Responses are slow

Latency is usually Ollama inference. Use a smaller local model, reduce model contention, prefer wired networking, or use `hybrid`/`heuristic`. Explicit reminder/task cards are deterministic and do not need a generation call after detection.

### Authentication fails

If you change either credential in `.env`, recreate the API and simulator with matching settings. Sign in again after token expiry or revocation. Keep static tokens private and rotate them regularly.

## Local development and tests

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]' 'numpy>=2,<3'
.venv/bin/pytest -q
docker compose config
docker compose build
```

Run without Docker only for development:

```bash
DATABASE_PATH=./homebuddy.db \
OLLAMA_BASE_URL=http://OLLAMA_IP:11434 \
AUTH_USERNAME=YOUR_AUTH_USERNAME \
AUTH_PASSWORD=YOUR_AUTH_PASSWORD \
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 18743
```

Use Docker Compose for Raspberry Pi operation so dependencies remain reproducible.

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).
