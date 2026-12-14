# ScriptBots Web Demo Harness

Browser harness for exercising the `scriptbots-web` WASM bindings with Canvas
2D or WebGPU. The setup
uses the produced browser package and a static server. It requires no bundler or
package-manager installation.

## Build steps

```bash
# Run packaging inside the source-pinned DSR profile. This path and its
# .wasm-pack sibling must be absent in the fresh checkout.
bash scripts/package_wasm.sh "$PWD/crates/scriptbots-web/web/pkg"

# Serve the demo and its produced package with the existing Python server.
cd crates/scriptbots-web/web
python -m http.server 8000
```

Open `http://localhost:8000/` and the harness will auto-load the wasm module, display build information, and begin ticking.

The producer pins wasm-pack 0.15.0, preserves its original generated output in
the `.wasm-pack` sibling, and emits package metadata with module/type/WASM exports
plus license notices. For an external DSR package directory, the existing browser
smoke serves that exact directory at `/pkg`:

```bash
SCRIPTBOTS_WASM_PACKAGE_DIR=/absolute/fresh/scriptbots-web-package \
  SCRIPTBOTS_WASM_PROOF_DIR=/absolute/existing/dsr-proof \
  bash scripts/e2e_wasm_browser_stats_dom.sh
```

The smoke retains the three injected DOM controls and adds a real-package case
with exact loaded-file hashes, progressing DOM metrics, public API calls and an
isolated corrupt-WASM refusal. It uses already provisioned Bun/Playwright and
retains raw logs. Packaging/browser acceptance is DSR-only and remains pending
under bd-azi3 until actual qualification; this setup does not implement Vite.
The pinned DSR profile can select its provisioned Chrome binary with
`SCRIPTBOTS_CHROMIUM_EXECUTABLE`; the smoke records the actual browser version.

The same test has a live remote mode. Inside a source-pinned DSR profile, build
the native `scriptbots-app` binary and the WASM package from that source, then run:

```bash
SCRIPTBOTS_WEB_REMOTE_TESTS=1 \
  SCRIPTBOTS_APP_BINARY=/absolute/source-bound/scriptbots-app \
  SCRIPTBOTS_WASM_PACKAGE_DIR=/absolute/fresh/scriptbots-web-package \
  SCRIPTBOTS_WASM_PROOF_DIR=/absolute/existing/dsr-proof \
  bun crates/scriptbots-web/web/tests/stats_dom.test.js
```

This starts the production server with a fresh file-backed run, one simulation
thread and the static server's exact allowed Origin. It checks actual native
binary frames through the packaged WASM decoder, per-channel credits, browser
pause/step/resume controls against independent HTTP reads, durable command
receipts, read-only original-key recovery after a deliberately dropped receipt and cursor reconnect,
Canvas/software-WebGPU remote PNG pixels/identity and saved
local-owner freeze/return. Truncated/version-mismatched native frames and an
unlisted browser Origin must fail. The test retains the database, native log,
wire samples, PNG and structured observations; it requests owner shutdown on
exit. This bounded software journey does not qualify hardware, stream latency,
saturation, long-run persistence or the complete remote/browser acceptance. The
initial event subscription records how many native narrative records were
observed and verifies their displayed text. An empty page qualifies only empty
history/credit handling; nonempty narrative delivery requires observed records.

### Recovering remote command outcomes

The browser retains up to 32 mutating control requests with their original
owner session and exact request identity. Admission and journal completion are
separate observations: an admitted command or an uncertain error does not free
its retention slot. A separate bounded lookup slot keeps outcome inspection
available when all 32 commands are unresolved.

Receipts expose an owner-derived `settled` flag. A `committed_volatile` journal
receipt can settle an explicitly volatile owner, but remains unresolved when
the owner requires durable storage. Both the retained-command list and native
step batches wait for this actual requirement before releasing evidence or
reporting completion. A later journal failure settles the outcome as a failure,
preserving the already-applied scientific step and stopping further batch steps;
it never becomes a durability or success claim. Older servers without the flag
leave volatile commitment unconfirmed. A missing or delayed weaker observation
cannot erase a previously observed final outcome.

Use **Retained Command** to select any retained request, including an earlier
command whose first receipt was lost. Each choice shows its operation and
application/journal outcomes; the summary counts unresolved requests. A later
response for a different request updates that request's evidence without
changing the selection or replacing the displayed outcome. Explicit recovery
and status refresh remain available while reviewing a saved world or inspecting
a faulted owner, provided the selected command belongs to the connected owner.

The command list survives **Reconnect with Cursor**, a fresh connection to the
same endpoint, and **Return to Local Simulation**. The disconnected client keeps
its observed receipts in memory. An unresolved Pause, Resume, Step or Speed also
saves its original lookup reference to this tab's `sessionStorage` synchronously
before socket delivery. The one-record format is bounded to 32 references and
256 KiB, with exact endpoint, owner session, request key, command arguments and
any already observed canonical command ID. Only observed owner settlement
removes a reference automatically; an admission, volatile intermediate receipt,
missing history or failed lookup does not.

After reloading, **Reconnect Saved Commands** explicitly connects to the original
endpoint and restores the unresolved list. Select **Retained command**, then
**Recover Command Outcome**. Reloading itself never opens a socket or repeats a
mutation. Saved references contain no receipts, health, connection authority,
stream cursors or completion flags: outcome inspection waits for a newly
negotiated matching owner session. A replacement owner cannot recover the prior
session's commands or make their outcome appear known.

Storage restrictions, quota failures, invalid records and conflicting saved
references produce a visible recovery notice. In-memory evidence remains
available. Endpoints containing query strings or fragments are never persisted;
their histories survive same-page connection replacement and returning to local,
but not a page reload. **Retry Saving References** explicitly rereads storage
before retrying, and a stale client cannot replace saved originals it has not
retained or observed settling. Switching servers refuses to discard unresolved
references silently. **Forget Command References** explicitly clears the saved
record and disconnects/discards the retained command client; it does not cancel
or repeat any server action. A failed clear keeps the references available.

Tab storage can disappear when the tab closes or browser data is cleared; it is
not the owner's durable command journal. Only one outcome lookup runs at a time.
If its reply is lost while the socket remains connected, **Reconnect with
Cursor** releases the pending read while preserving the originals; select
**Recover Command Outcome** to read the outcome again. These single-command
references are separate from the batch, intervention, checkpoint and experiment
controllers' own recovery contracts.

**Recover Command Outcome** only reads existing owner evidence. If a receipt
already identified the command, recovery requests its status. If the first
receipt was lost, recovery uses the original request key and owner session:

```json
{
  "protocol_version": 1,
  "request_id": "a-new-lookup-correlation-id",
  "command": "status_by_key",
  "idempotency_key": "the-original-control-request-id",
  "session_id": "the-original-owner-session"
}
```

This operation derives the existing command identity and queries it without
submitting a command. Reconnecting or recovering therefore cannot replay a Step
after the owner's bounded command history has evicted its duplicate-detection
entry. A missing record remains an unknown outcome; it does not prove that the
original command was never admitted. An older server that does not recognize
the lookup refuses it; the browser does not fall back to resubmission. Late
admission receipts cannot replace a later terminal outcome, and observations
from another owner cannot settle or recover the retained request.

### Controls & metrics

- **Simulation speed**: choose the host playback multiplier (default `2×`;
  `0` pauses). An independent timer supplies monotonic elapsed time to the Rust
  host scheduler. RAF reads the latest snapshot and never authorizes a tick.
  Hidden pages pause; becoming visible resumes the selected speed without
  replaying the hidden interval. A late timer retains the host's bounded catch-up
  policy and logs actual skipped tick opportunities. This main-thread adapter
  cannot guarantee deadlines when the browser suspends or blocks JavaScript.
- **Population**: select the spawn count used the next time you reset.
- **Brain for new worlds**: the default MLP starts creatures with canonical
  inherited genomes and evaluator state. DWRAON offers a recurrent network;
  Assembly is an experimental evolving program. These three families use the
  same versioned adapters as native worlds, including inherited offspring and
  saved continuations. Unbound creates passive agents. The legacy Wander
  movement demo has no supported continuation export. Selections take effect
  when you reset.
- **Renderer**: Automatic prefers WebGPU and falls back to Canvas 2D. You can
  also select either backend explicitly. Canvas presents immediately while
  WebGPU initializes, so a delayed device cannot block simulation startup.
  Missing support, adapter/device
  creation failure and device loss fall back visibly to Canvas; the status and
  log retain the reason. Changing renderer keeps the current simulation.
  Both backends scale world positions to the canvas and draw circular agents
  with boost rings. The canvas keeps its intrinsic aspect ratio when displayed
  beside the controls. The demo consumes one latest JSON snapshot per paint;
  binary bindings are separate from these controls.
- **World layers**: choose the combined view, terrain, food, water, or agents
  only. Canvas and WebGPU use the same overview captured with the agents'
  committed publication, both locally and when connected to a server. Source
  grids up to 128 cells per side retain every cell; larger grids use at most
  128 × 128 center-cell samples covering the whole world. These samples are not
  scientific averages. Food uses the configured food maximum and water uses
  observed depth. The layer status identifies sampling and disabled hydrology.
  Changing the view never submits a simulation command or advances a tick.
- **Creature inspector**: click a creature on the canvas, or enter its stable
  decimal UID in the inspector. Both renderers mark the selected creature with
  a gold ring. The panel reads actual owner health, age, generation, energy,
  accumulated net food/energy balance, reproduction progress, inherited traits,
  parent UIDs, brain description, 25 named sensor values and nine named outputs.
  These are recorded scientific values; inspection does not run the brain or
  recompute its senses. Inputs and outputs follow the core's canonical channel
  names. The lightweight read does not decode genomes or request topology, so
  families without a genome-browser implementation can still be inspected.
  Detail refreshes at most four times per second when publications advance,
  with at most one request in flight. A paused publication is read once; use
  **Refresh detail** for an explicit reread. The source line distinguishes the
  inspected tick from a newer displayed frame immediately, including while a
  remote request is pending. Clear the selection with the button, Escape, or an
  empty part of the canvas. Selection survives a renderer switch and ordinary
  creature motion; world/session/epoch changes clear it. A creature's death or
  disappearance removes its old detail, and a reused arena handle cannot take
  over its stable UID. Selection, highlights and inspection never advance science
  or alter the simulation's selection state.
- **World exploration**: drag the canvas to pan, scroll to zoom around the pointed
  location, or use the visible zoom and **Fit world** controls. Zoom is bounded
  from 1× through 32×. With the canvas focused, arrow keys pan, `+`/`-` zoom,
  `Home` or `0` fits, and `F` toggles **Follow selected**. Follow tracks the
  selected stable creature UID through toroidal seams and stops if it disappears;
  a manual pan also stops following. Terrain, creatures, selection and hit-testing
  share the same wrapped projection in Canvas and WebGPU. Picking uses the last
  accepted paint even if a new camera view is waiting for the next frame. Camera
  changes repaint paused worlds, survive renderer switches, and reset on a new
  owner, epoch, world extent or saved-world review. Touch dragging pans; the
  buttons provide touch zoom. These controls never advance science or submit an
  owner command. Zooming does not invent detail beyond the bounded environment
  overview described above.
- **Reset Simulation**: reseeds with a fresh RNG seed and reuses the slider settings. A rolling 5-second performance log is appended to the console pane (`FPS`, `TPS`, population).
- **Initial-world recipes**: the launch panel displays the actual decimal seed,
  founder count and brain family. Copying a recipe records these inputs and the
  full effective configuration, including randomly initialized worlds. Opening
  it restarts those founders at tick zero. Creating a variant changes the chosen
  registered knobs while retaining the remaining launch inputs; it does not
  branch the currently evolved state. Loaded continuations explicitly disable
  recipe sharing and variants because their original founders are unknown.
  Share those worlds with a continuation file instead. Browser recipes use
  `sbb1`; existing `sbw1` gallery links remain supported. Build banners compare
  recorded build inputs and identify missing metadata without claiming a proven
  cross-build replay match.
- **Scientific timeline**: both local worlds and remote sessions display the
  canonical detector's event text, event tick and exact sequence. The source line
  distinguishes the last history observation from a newer world publication.
  Local reads occur at most four times per second, one bounded page at a time;
  a paused unchanged publication is read once unless retained pages remain.
  Hidden pages stop local reads. The view retains 48 rows and reports both
  display omissions and exact gaps in the owner's retained history. Reset,
  continuation replacement and local/remote switches cannot mix owners' events.
  **Refresh history** explicitly retries an unavailable read. These observations
  come from retained memory or a saved continuation, and do not establish a
  durable event journal. Reading the timeline never ticks the simulation.
  In a connected remote world, select an event to reconstruct its tick on the canvas.
  The host finds its nearest acknowledged checkpoint at or before the event. The
  browser then requests replay from that exact checkpoint. If the host has no suitable
  checkpoint or cannot verify the intervening history, the previous view stays visible.
  **Return to live** switches back to the current world.
- **Search recorded narratives (remote)**: open **Search server narratives** and
  choose **Refresh stored runs** to discover runs in the server's narrative
  database. Pages show up to 16 manifests in descending start-time/run-ID order;
  **Next run page** follows the returned cursor and **First run page** starts
  again. Choose a candidate to inspect its scenario, start time and optional
  experiment/variant attribution, then explicitly select **Use selected run for
  searches**. Loading pages and choosing a candidate leave the active run field
  unchanged; applying a run clears old query results without submitting a search
  or changing the live world. The existing manual run-ID field remains available.
  A blank ID uses the server's default source, which refuses an ambiguous
  multi-run database. Catalog reads require accessible stored manifests and do
  not substitute the live timeline when storage is unavailable. Manifest
  metadata does not establish that a run completed, recorded events, or passed
  durability or reproducibility qualification.
  Search by text, optional island and exact tick range, then use **Show context**
  on a match to read its chronological event window. Results keep the queried
  run and island even if a newer live frame arrives. Closing the panel or
  changing the connected source cancels pending reads and rejects late results.
  Reads and run selection never replay, advance, or replace the live owner.
- **Local paired study**: Pause a local world and choose an action in the
  scientific intervention toolbox. **Run local comparison** restores two copies
  of the same complete continuation and advances both copies by the chosen
  1–512 scientific ticks. Run the selected action once, or use **Add selected
  intervention to schedule** to build a sequence of up to 16 actions, such as
  drought followed by a food bloom. Adding snapshots the action and its region;
  subsequent toolbox edits do not change saved entries. Once the schedule has
  entries, Run uses only that schedule. Entries must have nondecreasing delays;
  actions at the same delay execute in the displayed order, which can be changed
  with the earlier/later buttons. Remove entries or clear the schedule to return
  to the single-action workflow. Each delay is relative to the saved tick; zero
  queues at that boundary, and every delay must leave at least one transition
  afterward. Each action waits for its applied and committed receipt before the
  next is submitted; a failure stops the study without returning a partial
  comparison. The table shows
  population, mean energy and mean health at the endpoint. Move the tick slider
  to compare earlier observations from the two arms. Both trajectories use the
  same bounded sample schedule, including the source, every treatment boundary
  and the exact endpoint, with up to 33 observations per arm. Before-treatment
  observations must agree. The JSON retains both sampled series. An extinct arm has no
  population mean, and its mean differences are shown as unavailable. The JSON includes the
  source identity, complete ordered schedule, each intervention receipt and both arms' starting and final
  measurements, plus the checkpoint byte count and SHA-256 when Web Crypto is
  available. A worker runs one arm at a time and can be cancelled. The live
  world receives no study commands. The comparison describes one saved world.
  **Download repeatable study with its saved world** exports a `.sbstudy` file
  containing the original owner continuation, exact source identities,
  intervention schedule and horizon. **Open a saved comparison** validates the bounded
  file and shows its saved source without restoring or advancing a world.
  **Repeat saved comparison** explicitly reruns its two independent arms; the
  current canvas, intervention form, draft schedule and tick-count controls are not its inputs.
  To check a repeat against an earlier run, open its `.sbstudy` file and choose
  the exported JSON under **Compare with a previous result JSON**. The page
  verifies the checkpoint fingerprint and ordered plan before enabling the
  comparison. It counts differences across both arms and selects the earliest
  sampled tick where a population, mean energy or mean health value differs.
  A v3 result also records the core scientific digest at each arm's final tick.
  This can reveal changes in brains, food or RNG state even when all sampled
  means agree. Each arm reports its own digest comparison and any partial brain
  coverage. Older v2 reports support the sampled comparison. If the owner
  refuses a digest, the report retains its reason and the completed measurements.
  Repetition is available even when the current world cannot be captured.
  Cancellation and source replacement discard outstanding file/worker results.
  Portable files require Web Crypto on a secure connection; ordinary comparisons
  remain available without it. The 44-byte `SBSTUDY2` header stores a little-endian
  metadata length and SHA-256 of at most 8 KiB of canonical UTF-8 JSON. That
  metadata binds the plan and the length/SHA-256 of up to 64 MiB of unchanged
  checkpoint bytes. Import checks both hashes and exact lengths before owner
  restoration. Earlier single-action `SBSTUDY1` files are refused as an unsupported
  version. The owner codec still enforces compatibility; checksums do not
  certify cross-build scientific equality or durable-journal semantics. Repeated
  commands receive fresh identities, so receipts need not be byte-identical even
  when the scientific measurements match.
- **Saved continuations**: MLP, DWRAON, Assembly and Unbound worlds can be saved.
  Both save controls are visibly disabled for the legacy Wander demo.
  **Save Continuation File** downloads a portable full-owner checkpoint; **Load
  Continuation File** validates and restores it paused with its original family,
  inherited genomes and evaluator state. Unsupported or mismatched family
  identities are refused. **Save in This Browser**
  replaces one IndexedDB slot for this site and browser profile. The save is
  acknowledged only when the transaction completes. A reload displays the saved
  tick and time; **Restore Saved World** is always explicit and starts paused,
  without adding ticks for offline time. Automatic recovery is off until you
  enable it separately. Browser storage clearing or eviction can remove either
  slot, so download a file for a portable
  copy. Quota/abort errors keep the previous save, and invalid or stale restores
  preserve the active world. Both local restore paths work after an invalid
  startup permalink; all local continuation controls are disabled in remote mode.
- **Automatic recovery (local)**: opt in for the current world to attempt an
  immediate save on the next owner timer callback, then save changed owner
  state at most once every 30 seconds. Recovery uses its own IndexedDB
  slot and never replaces **Save in This Browser**. An independent owner timer
  observes completed science, control and configuration revisions; rendering
  never triggers a save or a simulation tick. Hidden pages suspend new captures.
  One capture/write can be pending, with newer changes coalesced into the next
  eligible save. The panel shows the last transaction-confirmed tick and time.
  A storage failure pauses recovery until **Retry Recovery** is selected.
  The recovery slot is shared by tabs on the same site. Each automatic save
  atomically checks that the saved checkpoint has not changed since this tab
  last observed or saved it. If another tab writes first, recovery stops and
  preserves that tab's checkpoint. **Restore Recovery World** opens the saved
  world; **Use this world for recovery** explicitly observes the latest slot
  and permits this world's next save to replace it. A further competing write
  stops that attempt too. An ordinary quota/abort retry does not acquire
  permission to overwrite another tab's newer save.
  The storage upgrade retains existing saved worlds and prevents older loaded
  pages from using their former unconditional recovery writes. Reload an older
  tab before saving again; close it if it blocks the upgrade.
  Reset, restore and local/remote owner changes disable recovery and cancel an
  outstanding write when the browser still permits it. Enabling it for a new
  owner is explicit. After reload, **Restore Recovery World (paused)** validates the saved
  continuation and restores it paused; nothing restores or catches up silently.
- **Saved-world experiments (remote)**: connect to a server and open the
  **Saved-world experiments** panel. Save a server checkpoint or select an
  existing one, then run an unchanged future or a paired treatment/control
  study. Treatments include drought, food shock, temperature stress,
  population injection policy and cooperation. The source is the selected
  saved scientific state, rather than a new tick-zero recipe. The live owner
  is not replaced or advanced by the study. The panel shows observed job
  status, supports cooperative cancellation, and exposes the completed report
  and the actual retained source, plan and verified bundle files.
- Runtime brain presets can be rebuilt programmatically via
  `registerBrain("mlp" | "dwraon" | "assembly" | "wander" | "none")` on the
  `SimHandle`. Invalid choices preserve the current world.

### Cooperation studies from a saved checkpoint

In the connected browser's **Saved-world experiments**, select a checkpoint and choose
**Cooperation versus unchanged control**. Set the future horizon, optional
treatment delay and sharing controls, then run the study. The treatment and
unchanged control start from the same saved cut and run independently of the
live world. After an uncertain submission, **Retry same study request** retains
the original source, settings, timing and retry identity even if the form changes.

The maximum transfer amount requests energy for each eligible giver/recipient
pair. The actual transfer is the smallest of that amount, the **donor reserve
fraction** multiplied by the donor's current energy, and the recipient's remaining
capacity up to 2.0 energy. The donor's current energy is recomputed for each
recipient, so the fraction is not a total per-tick donation cap. Agents' giving
behavior still determines whether they share.

Sharing distance must be positive and is capped by the saved configuration's
sharing radius. Set the maximum transfer amount or donor fraction to zero to
disable transfers. These controls apply only to the treatment; the unchanged
control retains the saved sharing configuration.

Leave the optional crossover partner chance blank to keep the saved value.
Entering zero explicitly overrides it to zero; entered values must be between
zero and one. Completed reports describe one saved trajectory pair, without
claiming independent replication from its recorded ticks.

### Remote matched-seed experiments

Connect to the existing remote host, wait for its canvas frame, then open
**Matched-seed experiments**. The panel creates fresh worlds through the host's
experiment runner. Each arm starts from the runner's defaults plus its own
initial overrides; it does not start from the current canvas or a checkpoint.

1. Compose two to eight arms with distinct IDs and choose their brain families.
   **Add arm** creates another editor; **Duplicate arm** preserves the source
   family's overrides and intervention schedule for editing. Remove or move an
   arm with its own controls. At least two arms remain. Keep the initial
   overrides identical when comparing only families; identical declared arms
   are refused because they do not define a comparison.
2. Enter exact decimal seeds, separated by commas or whitespace. Every arm uses
   the same seed set. The form accepts 1–32 distinct unsigned 64-bit seeds;
   values above JavaScript's safe integer range remain exact.
3. Choose the horizon and concurrency. The initial form uses seeds 11, 42 and
   137, 200 ticks, one simultaneous run, and a population minimum of 20 in
   each arm. These are editable experiment inputs, not changes to world defaults.
4. Expand any arm to edit its initial JSON overrides or ordered numeric
   intervention schedule. For example,
   `[{"tick":100,"set":{"food_growth_rate":0.001}}]` changes that arm's growth
   rate at tick 100. Schedule ticks must be inside the horizon; same-tick
   statements retain their declared order. The host validates supported settings.
5. Select **Create matched-seed experiment**. Follow the observed batch and run
   states, or use **Cancel unfinished runs** and **Resume unfinished runs** for
   an eligible stopped batch. Closing the panel stops browser reads and leaves
   the host's experiment lifecycle under its existing owner.

For a controlled ecological sweep, open **Create a numeric parameter sweep**,
choose a template arm and one coefficient, and enter two to eight values.
**Preview sweep** shows the expanded matrix before **Replace arms with this sweep**
installs it. Each arm keeps the template's family, other overrides and ordered
schedule, and all arms use the same exact seeds. Values that become equal at
the runner's f32 precision and tick-zero schedules that erase the treatment
are refused. The guarded undo restores the prior draft only while the expanded
draft remains unchanged. These actions edit the draft without submitting runs.

**Save or open an experiment plan** downloads the current valid draft as
`scriptbots-experiment-plan.json`. The versioned JSON preserves the expanded
arm matrix, exact unsigned 64-bit seeds, overrides, ordered schedules, horizon,
concurrency, description and proposed experiment ID. Open a saved file or paste
its JSON, inspect the complete review, then explicitly select **Replace draft
with reviewed plan**. Review remains available when the existing draft is
unfinished. Editing either the draft or the reviewed JSON requires a new review
before replacement. File reads are bounded to 66,560 bytes and ten seconds;
**Cancel file read** releases a stalled read without changing the draft.

A plan has no endpoint, owner session, admission key, observed status or results.
Import and export leave running experiments and any retained unconfirmed launch
request intact. A proposed experiment ID is retained; choose a new ID in the
loaded draft when creating a separate experiment. Fresh worlds still depend on
the receiving host's defaults and founder policy. This authored-input artifact
is not a saved world checkpoint or a cross-build replay guarantee.

Before submitting, the tab saves the original seed tokens, configuration,
schedule and idempotency key for the connected endpoint and owner session.
After a reload, reconnect to that endpoint and session and select **Retry exact
request** to resolve an unconfirmed admission. Form edits leave the saved
request intact. A reload or a reconnect alone never submits a request.
Restricted tab storage and endpoints with credentials, query strings or
fragments support in-memory recovery for the current page only.

Page through **Retained experiments** to inspect batches already admitted. A
verified admission or definite first refusal clears its saved request. **Forget
unconfirmed request in this tab** discards the local retry reference. A batch
already admitted keeps running on its host.

The panel shows at most 16 run records at once. A running world's displayed
progress comes from its last observed published or recovered checkpoint and
may lag execution. Terminal ticks are shown only for completed runs. Capacity
rows report the host's configured reservations, including zero-slot admission
shutdown. A server bundle path identifies a retained host file; it is not a
browser download link.

Each arm runs every declared seed, so eight arms and 32 seeds request 256 runs.
The shared concurrency controls how many of those runs can execute at once,
subject to the host's capacity. Reordering arm editors changes their declared
order and preserves their complete settings. Each arm executes in independent
worlds.

When both chosen cohorts have completed every declared seed, select baseline,
challenger and a terminal metric, then choose **Compare completed arms**.
Results report challenger minus baseline across the independent matched seeds,
with the host's interval, effect size, significance and uncertainty fields.
One seed pair is descriptive only. Repeated ticks are not independent
replicates, a larger endpoint is not a fitness verdict, and separate metric
requests do not form one jointly corrected analysis. The comparison must match
the observed plan digest, status generation, endpoint and complete seed set.

**Export browser observation JSON** retains the observed status, comparison
and exact decimal seed identities. It includes canonical request JSON only if
this browser still holds an observed admission for the selected experiment.
Historical selection cannot recover a missing original request. The export
identifies its browser-observation scope and is separate from server run bundles.

Requests and responses have explicit browser bounds (64 KiB creation and
1 MiB response). The backend remains responsible for scientific execution,
configuration validation, durable records and paired inference. Browser module
regressions and JavaScript syntax checks pass through DSR, including the full
eight-arm, 32-seed authoring boundary. These use controlled observations;
real-package browser and native qualification remain open under the existing
acceptance work.

### Remote checkpoint studies

The browser uses the server's existing bounded checkpoint and managed-study
services. Each save and launch retains an immutable request with a unique retry
key. If delivery is uncertain, use **Retry same save** or **Retry same study
request**; editing the form does not change that retained request. The explicit
`X-ScriptBots-Session` header binds Lab operations to the owner negotiated by
the stream. A replaced server session refuses old requests before acting.
Returning to the local browser world or disconnecting stops reads and discards
late responses, while the same endpoint/session can retain an uncertain retry.
Closing the panel does not cancel a running server study; use **Cancel study**
and observe its final status.

For a treatment study, **Wait before treatment (ticks)** sets how many completed
transitions both futures take before the intervention. Zero applies it at the
saved boundary; a delay must be smaller than **Future scientific ticks**, leaving
at least one transition after treatment. For example, a checkpoint at tick 100
with horizon 120 and delay 30 requests treatment at tick 130 and ends at tick 220.
The delay is part of the immutable retry request and retained study plan.
An unchanged-only future has no treatment delay. The live owner is unaffected.

Select a checkpoint and choose **Review saved world** to draw its saved agents
and environment on the main canvas. A persistent banner identifies its checkpoint,
tick and world digest, with **Return to live** available even after closing the Lab
panel. The native server continues independently, and its stream and event timeline
stay connected. Return to live presents the latest received live frame without
pausing, stepping, replacing or restoring the live owner. A refused reconstruction
leaves the current view intact; there is no automatic reconstruction retry.

The saved view is read-only: live playback, creature and brain/genome inspection,
interventions, new experiment/study requests and checkpoint saves are unavailable.
The checkpoint contains a scientific state, not its original presentation history.
Restored publication and environment revisions are newly reconstructed, and saved
births/deaths and tick rate are shown as unavailable. **Save Frame as PNG** works
with either renderer and names the checkpoint, saved tick and world digest. Changing
views invalidates renderer caches and pending exports, so a later callback cannot
label live pixels as a saved-world image.

The preview GET is bound to the negotiated host session in both its query and
`X-ScriptBots-Session` header. The browser verifies returned checkpoint metadata,
checksums, session, exact tick, population and complete environment before admitting
the reconstructed frame. Its 12 MiB response and 8 MiB binary-frame bounds are
separate from checkpoint-file downloads; its 35-second fetch deadline accommodates
the server's 30-second reconstruction deadline. Returning to live, changing source,
disconnecting or hiding the panel aborts an in-flight preview and rejects late
results. An already displayed saved view may remain visible offline, clearly marked
as disconnected; connecting to another host clears it.

Checkpoint and artifact lists are paginated. Only files published for the
selected completed study are offered in its file list; a partial directory
does not establish completion. Downloads are bounded and verified against the
retained metadata. The browser offers each file for saving and does not claim
the operating system has persisted it. To reproduce a downloaded plan offline,
preserve its relative files and update the saved source path when relocating
them, as described by the native `branch-study` command.

Use **Reopen a retained study** to page through the host's saved study receipts
after a browser refresh, reconnect or server restart. Selecting a study fetches
its current status; running work can be observed or cancelled, and completed
work exposes its retained artifacts. Selection does not submit a new study.
An uncertain launch must first be resolved with its unchanged retry request.
Interrupted studies are marked **stopped** and require an explicit new launch
from a retained checkpoint if another future is wanted.

For a completed study, **Read study results** opens its verified report in the
panel. The table shows actual terminal population, ground food, total energy,
average health, and final-tick births, deaths and spike hits. Paired studies
show treatment-minus-control terminal differences separately from the report's
whole-trajectory mean differences and standard deviations. The view includes
first divergence, population minimum, final population as a percentage of its
baseline, exact starting seed, saved source digest and downloaded report hash.
The preview requires the selected study's schema-4 saved-source report and
enforces a 1 MiB limit before downloading it; ordinary file downloads retain
their separate 64 MiB bound.

After reading the report, choose **Explore recorded trajectories** to load its
retained control and treatment timepoints. Select population, ground food, total
energy or average health, then use the tick slider, exact tick input or step
buttons to compare both arms at the same recorded boundary. **Intervention tick**
jumps to the treatment boundary marked on the chart. Every recorded tick remains
available, including short peaks or troughs; an unchanged study shows one curve.
The values table uses the CSV's four decimal places. Source and final digests,
endpoint metrics, delayed population baselines and first divergence must agree
with the report before the curves appear. Each summary is limited to 4 MiB.
Loading or inspecting these observations does not seek or advance the live world.

A saved scientific fork retains its genomes, evaluator state and scientific
source, but does not continue the original host session, journal, schedules or
omitted auxiliary histories. One saved trajectory and its matched control are
descriptive evidence, not independent replication. Historical receipts identify
the saved source and horizon; their original treatment is read from retained
artifacts rather than reconstructed as a new request. Existing resource limits
and backend refusals remain visible.

Snapshots returned to JS follow the selected `snapshot_format` (defaults to JSON). To switch to binary snapshots (Postcard-encoded `Uint8Array`), pass `snapshot_format: "binary"` to `init_sim`.

`SimHandle.inspectAgent(uid)` accepts an exact decimal UID string and returns a
bounded `scriptbots.agent-inspection.v1` observation, or an absent value when the
creature is no longer alive in that owner. `frame()` and the remote Canvas decoder
expose agent `uid`, arena `id`, optional `brainKey`, and `epoch` as decimal strings
so identities above JavaScript's safe integer range remain distinct. This
presentation projection does not change the core JSON/Postcard snapshot codecs.
Remote inspection uses the stream host's protected
`GET /api/agents/inspect?uid=...&session_id=...&epoch=...` endpoint, preserving any
reverse-proxy prefix before `/api/ws/stream`. It shares the existing authority and
Origin policy, a 250 ms owner-read deadline and a 16 KiB browser response cap.
Browser fetches time out after two seconds; errors are shown with an explicit
refresh action. Responses from a replaced owner, old epoch or previous selection
cannot populate the current inspector.

The log pane (bottom of the sidebar) captures bootstrap and performance events so that ad-hoc benchmarking runs can be recorded while iterating on the renderer.

The renderer status exposes `data-snapshot-tick` for the snapshot submitted to
the current backend. Canvas remains the default under the committed browser
renderer decision; WebGPU and automatic preference are explicit choices until
the required browser-matrix measurements justify promotion. WebGPU admits one
outstanding frame and refuses later
snapshots until its queue completion is observed. Refused snapshots are neither
retained nor uploaded; the next admitted paint uses the latest snapshot. The
status tick stays on the last admitted frame while science and live metrics
continue. Queue completion is not a GPU presentation acknowledgement. The active
backend is in `data-renderer`; the selector retains the user's preference when
a device failure causes fallback.

`SimHandle.frame()` returns `scriptbots.browser-frame.v1`: the existing JSON
world projection in `snapshot`, and an `identity` from the same immutable
HostCore publication. Session, publication, scientific, control and config
revisions and tick are decimal strings, preserving all integer bits. This
read does not advance science. The separate `snapshot()` JSON/postcard codec
and its positional world schema are unchanged. Renderer status publishes the
identity only when that frame is admitted; publication/science/control
revisions are distinct and must not be inferred from tick.

**Save Frame as PNG** waits for the next admitted frame and invokes canvas
serialization in that submitting callback. The filename contains its session,
publication/science/control/config revisions, tick and actual renderer. The
ready status describes that captured frame even if live science has since
advanced. Identity is in the filename/status, not embedded PNG metadata, and
is not a canonical `WorldDigest` or a GPU presentation acknowledgement.
The browser controls the final filesystem save; “PNG ready” means the download
was offered, not that a disk write was observed.

Only one request may wait or encode. Its wait times out after ten seconds;
that cannot cancel the browser's encoder. If encoding is still pending, the
save button remains disabled until its callback returns, so retry cannot
accumulate native encoders. Late callbacks cannot trigger a stale download.
A reset before serialization
completes refuses the old-world export. Serialization failure stays visible
and permits retry. At most one generated object URL is retained, released on
replacement or page exit. Capture never submits a science command or changes
playback speed.
Unchanged publications reuse their painted frame rather than repeatedly drawing
a paused world. Renderer replacement, a new world source, canvas resize, world-layer
changes, camera movement or a changed selection invalidate that reuse; a waiting
capture always requests a fresh paint. The bounded cache retains one last admitted
frame observation and its immutable camera, source identity, revisions, dimensions
and generations so picking and capture refer to the accepted pixels. It retains
no simulation handle and cannot advance or mutate the source world.

Inside a pinned DSR profile, the existing stats test can separately exercise
real WebGPU/Canvas geometry, resizing, explicit capability failures and actual
device destruction. It also holds delivery of real queue completions to check
submission/write counts, latest-input admission and the submitted-snapshot stamp
while the actual WASM science timer advances. This is a controlled producer
test, not a measurement of physical GPU latency:

```bash
SCRIPTBOTS_WEB_RENDERER_TESTS=1 \
  SCRIPTBOTS_WASM_PACKAGE_DIR=/absolute/fresh/scriptbots-web-package \
  SCRIPTBOTS_WASM_PROOF_DIR=/absolute/existing/dsr-proof \
  bun crates/scriptbots-web/web/tests/stats_dom.test.js
```

This lane requires WebGPU rather than skipping when it is unavailable. It uses
Chromium's SwiftShader flags, records the actual adapter and retains screenshots.
Known geometry is rendering proof; the same packaged app also checks that
backend changes/device loss preserve its paused exported snapshot. This is
software-adapter coverage, not hardware qualification or a performance result.
The visible-frame guard inspects compositor PNG pixels, with transparent and
opaque empty-frame negatives and a one-pixel positive control. A separate
canvas-copy count is diagnostic; it does not qualify GPU image export.
The ordinary stats mode retains its separate four-case contract.

The ordinary real-package checkpoint journey checks the default MLP owner's
continuation capability, saves a nonempty MLP owner in actual IndexedDB, aborts a
replacement after request success, reloads the page, and explicitly restores the
original snapshot and uninterrupted next tick. It exercises downloaded DWRAON
and Assembly continuations, preserving each selected family and its exact next
tick, and verifies that the explicit Wander demo refuses save without changing
science. It also checks stored-byte corruption and recovery from an ownerless
startup. The permalink lifecycle harness separately checks each preset selection,
stored tick mismatches, bounds, quota refusal, and delayed restore races with
reset/remote mode using its explicit WASM double.
`tests/continuation_store.test.mjs` can run under Node through DSR;
its controlled IndexedDB events test adapter ordering, error handling and bounds,
not real browser persistence or the Rust codec.

Each saved slot contains an opaque full-owner checkpoint Blob, not a database
image or a batch journal. The manual and recovery slots are separate and each
holds one bounded checkpoint. They leave internal `CommittedVolatile` receipts
intact and do not qualify the full SQLite-image/journal `Durable` path in
`bd-ywtv`. Multiple tabs share both slots; the last completed transaction for a
slot wins. An aborted replacement retains its prior save. A tab's cancelled
pending IndexedDB open cannot accumulate opens or start a late write.

Recovery-specific storage/controller regressions and the lifecycle harness cover
these new paths. Their source was reviewed, but execution was blocked when the
working environment became unavailable; no new browser durability or platform
qualification is claimed.

For determinism validation, run the accompanying WASM parity test:

```bash
wasm-pack test --headless --chrome crates/scriptbots-web \
  --locked --features native-parity-fixture
```

The cross-architecture test compares the browser's scalar, single-thread WASM
results at ticks 1, 8, 64, and 150 against a committed fixture generated by the
native production `parallel + simd_wide` core lane. The fixture records those
source features and includes the internal food-state digest, so a scalar native
fixture or an unobserved food-grid divergence fails closed. Exact structural
fields must match, while documented floating-point fields use the fixture's
pinned tolerance policy.
