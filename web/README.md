# ScriptBots on the web

[Open ScriptBots](https://scriptbots.org/) in a WebGPU-capable browser. The
live world opens in the homepage hero, beside the introduction on wide screens
and above it on narrow ones. **Full window** (or E with the world focused)
gives the same running world the whole browser window; Escape, the same button
or the browser's Back returns it to the page. The field is a CSS size
container, so the console, inspector and the Observatory and Lab panels are
laid out for the field's own size, framed or full. The
[standalone workbench](https://scriptbots.org/play/) fills the viewport.

Both pages open **Evolved Meadow · Long run** at tick 31,750,000 with 348
living creatures on the native 6,000 × 3,000 field. The median living
generation is 2,104. The opening camera frames a western feeding area where
hunters and grazers are already moving. **Reset** returns to the same evolved
cut and keeps the current playback setting, including after reopening the
preset in Lab. After opening a checkpoint file or another preset, Reset returns
to the tick saved in that file and keeps the current playback setting. An explicit
world link opens its own world. An unavailable or
incompatible startup cut falls back to Evolution Meadow. If the starting world's
packaged terrain fails to load, the browser draws its terrain grid and keeps
the simulation running.

Below the hero, eight chapters and an FAQ explain the creature (body, the 25
inputs and 9 outputs, diet and death), evolution (the tick, inheritance and
what each brain family computes), the field guide, the rules (the Evolution,
Timed and Food-funded Meadow settings, with the drain, grazing, combat,
breeding and food-field formulas, worked examples and a table of every
setting), results measured in the
browser build, the method (determinism, the eight scenarios, how the page runs
and what is not yet claimed), the desktop edition and the project's origins.
Each fact there is taken from the repository README or the code; change the
page when either changes. A release that changes the Rust simulation changes
the measured runs too: rerun every file in `research/data/` against its serial
Wasm and update the numbers the Results chapter quotes.

The Results chapter's charts come from `research/`. `measure.mjs` runs a
release's serial Wasm simulation in Node exactly as the page's worker
configures it, `determinism.mjs` compares checkpoints of repeated runs, and
their JSON output is committed in `research/data/`. At build time
`research/charts.py` turns that data into inline SVG figures with a table view,
and `build-site.sh` replaces each `<!-- chart: name -->` marker in
`index.html` with its figure, failing if a marker and a figure do not pair up.
The site publishes the scripts and data at `/research/`; `research/README.md`
gives the commands that reproduce each file. Each data file records the
release and Wasm hash it ran against. The rules chapter's table of every
setting is built the same way: `research/defaults.mjs` reads `default_config()`
from the Wasm being packaged and `charts.parameters()` sets it beside the three
browser scenarios' changes. The Desktop chapter's workspace map comes from
`charts.crate_map()`, which reads every crate's `Cargo.toml` and counts its
Rust lines; the build fails if a workspace crate has no entry in that map.

Run, Pause, Step, speed and Reset are available in all three views.

- **World.** Drag to orbit about the grabbed point, right-drag to pan, and
  scroll to zoom at the pointer. Ctrl slows a drag and Alt-drag dollies
  the camera. On touch screens, drag, pan with two fingers, or pinch.
  Click a creature to follow it and read its vitals, nine outputs,
  25 inputs, inherited traits and available recorded brain activity.
  Brain genome pages through its canonical genome (`inspectGenome`, 64 genes
  and 32 parent differences a page, checked by the crate's `genome.js`) and
  compares it with its first brain parent while that parent lives. The World
  panel counts the living in each brain family from each creature's
  `brainKey` and the world's `brainFamilies`.
  **Replay** scrubs up to 96 recent 3D states captured while the field was
  visible, with a shared budget of 18,000 creature rows. Orbit or select a
  creature to inspect its captured vitals. The dock keeps showing the live
  owner's tick while the strip labels the captured tick. **Live** leaves
  the owner's playback as it is. **Run** returns to the live field and
  starts playback. This history is in memory and clears on world replacement.
  **Highlights** locates recorded hits, combat deaths, grazing and carcass
  meals. Drag the gold slider to scan a category, then use the adjacent
  arrows for individual events. The trace spans the observed population range. Mint marks the
  current capture and gold marks intervals with observed events. Counts
  come from capped event queues and can miss activity between captures.
  **Before** shows the last sample strictly before the event. **After**
  shows the first sample at or after it. **Inspect** follows the victim or
  eater when present in that sample. Health changes span the whole interval.
  The largest population change compares adjacent captures, with ties going
  to the most recent pair. A quiet window can still be scrubbed.
- **Observatory.** The browser uses the native cohort and ecosystem reports.
  Compare diet, generation, and age groups against the rest of the roster,
  inspect a histogram bin and follow a living example. In History, choose
  120 or 256 completed ticks (all the history the world keeps) and pin a
  chart interval.
  Visit an atlas region from the crowding, forage, stress or movement
  layer. Follow a living example from the condition map or lineage and
  anomaly reports.
- **Lab.** Start Evolution Meadow, the closed Food-funded Meadow, or the
  historical Timed Meadow, with mixed founders or all on one brain family
  (`registerBrain`, which keeps the settings and seed; Reset and the world's
  link keep the choice). Open an evolved population in Presets or save
  the current world by name. **Diagnostics** samples the live owner and the
  WebGPU renderer on demand. Download the sample as local JSON, including
  the exact owner and last presented tick, canvas size, and thread count.
  Under **Checkpoints**, **Save in browser** retains a full continuation of the
  paused local owner, including its history, in one IndexedDB slot. This differs
  from a scientific world cut or a named preset. **Read saved continuation**
  displays the retained tick, save time and byte count; **Restore saved
  continuation** validates retained identity metadata against its checkpoint bytes
  before replacing the current owner, then opens the restored world paused.
  Older tick-only records are identified as such and validate only that tick.
  After reloading, read the saved continuation explicitly; restoration is never
  automatic.
  A failed or cancelled storage operation remains visible, and changed sources
  cannot use a late read to replace the newer world. Storage is specific to this
  browser and site, may be cleared or refused by the browser, and does not make
  the owner's volatile journal a durable SQLite history. Keep a downloaded
  checkpoint as a separate copy.
  **Automatically save this world** enables a separate full-owner recovery slot.
  Opting in reads that slot before allowing this world to replace it. Recovery
  captures a running or paused owner without issuing a playback command, at most
  once every 30 seconds, and skips encoding when its saved source has not changed.
  It continues while using World, Lab or Observatory in a visible tab; hiding the
  tab or viewing local history suspends new capture. Opening another owner or
  switching to a native source requires a fresh opt-in. **Read recovery point**
  previews the last observed save without granting permission to overwrite it;
  **Restore recovery point** opens those exact bytes paused and turns recovery off.
  Storage or capture errors stop automatic attempts until an explicit retry.
  Another tab's intervening save is preserved by the store's atomic comparison;
  **Use this world for recovery** explicitly reads and takes over that slot after
  a conflict or uncertain write. A normal retry retains its existing observation.
  Worker requests have a deadline and ignore late replies; encoding already
  running in the worker cannot be interrupted. A storage transaction that already
  committed can remain saved after recovery is disabled. Manual continuations
  remain in their own slot throughout these operations.
  Read the scientific
  timeline, stage ecological actions at a paused tick, and compare a
  control and treatment from one saved cut. Bloom, drought, feeding
  embargo and meteor act on the whole map or on a disc around the
  selected creature (a `disc` region from its position in the newest
  frame, up to half the shorter world side). Comparison arms run in a
  separate worker and leave the live owner independent.
  **Add current action** composes an ordered comparison plan of up to 16
  interventions. Added entries retain their exact values, selected region and
  delay. Add in nondecreasing delay order; actions with the same delay can move
  up or down to change their application order. Remove an entry or clear the
  whole plan to edit it. Run comparison uses the added plan when present, or
  the current action and delay when the plan is empty. The complete plan must
  fit within the selected comparison horizon. Replacing the live world clears
  this draft plan; reproducing an imported study always uses its saved plan.
  **Save study** downloads a portable `.sbstudy` file containing the exact
  captured checkpoint and complete ordered intervention schedule.
  **Open study** verifies the bounded file and its checksums without restoring
  an owner. **Reproduce saved study** then runs both arms from that saved
  source; the current action form, selected creature and live world's
  playback do not change its plan. It uses the already prepared serial worker
  and is available offline once that worker is ready. Lab remains reachable
  if the live world fails, including when WebGPU is unavailable; live-world
  controls stay disabled while saved comparisons use the independent worker.
  **Save results** exports the observed series as JSON, with the checkpoint's
  length and SHA-256 when portable export is available. Open that file under
  **Compare with saved results** to compare a reproduction against the same
  checkpoint and plan. The page reports exact sampled measurements separately
  from each arm's terminal simulation digest, including unavailable,
  incomparable and partial brain coverage. A checksum verifies file integrity;
  it does not establish that another build will reproduce the observations.
  A refused reference blocks reproduction until it is replaced or explicitly
  cleared. **Cancel** stops a running comparison between observed samples and
  releases its independent owners; the comparison slot remains occupied until
  the shared worker acknowledges cancellation. Imported studies and their results
  remain independent when the live world is replaced.
  **Native host studies, history and World review** connects explicitly to a running native server.
  Browse its paged checkpoint and study catalogs, reopen a retained study,
  inspect its current status, and read its verified report and recorded
  trajectories. The trajectory viewer compares actual stored timepoints and
  retains the single-source statistical limitations of the shared report.
  Download the selected checkpoint, report, or any listed study artifact;
  every download checks its bounded byte count and SHA-256 before saving.
  The connection uses the canonical telemetry stream to establish the owner
  session and the same bounded HTTP services as the native workbench. It
  creates no local simulation owner, and never replaces or controls the
  browser world. Catalog reads pause when the panel or tab is hidden.
  Disconnecting cancels pending reads and invalidates their source; reconnect
  explicitly to continue. The native panel remains reachable even when both
  local WebGPU startup and the comparison worker are unavailable.
  **Watch live native World** displays the connected owner's current population
  and terrain in World. The read-only observer requests at most 20 canvas
  publications per second and retains the latest accepted state; drawing does
  not advance either simulation. Starting or stopping it preserves the existing
  native control connection, command outcomes and retained step batches.
  In that live World, the dock's **Run**, **Pause**, and **Step** use the same
  verified owner connection as Lab. **Step** is available when advancement is
  stopped. A submitted command waits for the owner's result and a matching
  publication before playback can be changed again. Unconfirmed outcomes are
  available under **Operate the native world** in Lab.
  Opening World follows the batch panel's pause-on-hide behavior: it retains the
  original batch reference but pauses further continuation. Return to Lab and
  explicitly resume that same batch when you want it to continue.
  Source details identify the endpoint, owner session, observed publication and
  playback state. **View in Lab** keeps watching while returning to native
  controls; **Local World** stops watching and returns to the independent browser
  world. Opening a saved native review stops live watching so later publications
  cannot replace the historical state. Disconnects and owner-session changes
  also stop watching. Hiding the browser tab ends the watch; restart it explicitly
  when you return. If World cannot open the source, an inline canvas displays the
  latest accepted state in Lab. **Open live World** retries that cached state.
  Select a creature in the live native World to read its senses, action requests,
  inherited traits, and brain activity from that native owner. On compact screens,
  choose **Details**. Each section identifies its observed tick separately from
  the displayed frame; a read may complete after that frame was published.
  **Brain genome** pages through the actual inherited genes and retained parent
  differences. The pages must keep the same source and genome digest; **Read
  genome again** starts a fresh read after a refusal. Native details never borrow
  the local world's brain-family table or inspection results. Selecting another
  creature, changing sources, or hiding the panel cancels obsolete reads. Saved
  reviews do not inspect the host's current organism as if it were historical.
  **Operate the native world** adds Pause, Run, one Step, and a speed multiplier
  from 0 to 32 for the connected native owner. These commands require both a
  verified publication from the current connection and current owner health
  that permits mutation. The native owner applies the commands; the browser
  does not advance its clock. Changing speed preserves its pause setting;
  zero stops automatic advancement, and Run restores normal speed when the
  native rate is zero. The displayed tick, pause setting and speed remain
  observed state, rather than changing optimistically when a button is clicked.
  **Command outcomes** retains up to 32 original command references with their
  separate application and journal receipts. Choose a command to inspect its
  exact observed outcome. **Recover selected outcome** reads by the original
  request key or known command identity. It never repeats Pause, Run, Step or
  Speed, including after a lost reply or a missing retained outcome. A faulted
  owner can still answer these outcome reads while new mutations stay disabled.
  Unresolved command references are saved in this tab before the socket send
  when session storage is available. Reloading does not reconnect or query
  outcomes automatically. **Reconnect original host** restores the references
  for an explicit connection; recovery requires the same observed owner session.
  In-memory command evidence survives disconnect and reconnect even if storage
  is unavailable. Switching endpoints while references remain unresolved is
  refused, and invalid or conflicting saved data is preserved for review.
  **Read saved references** refreshes that observation; **Retry saving references**
  retries storage. **Forget command references** explicitly disconnects this
  client and discards its lookup keys without cancelling or undoing server work.
  **Run a bounded batch of steps** reserves 1–100,000 native Step commands and
  advances the retained batch through bounded continuation requests. The
  original reservation key is saved before creation, and the returned batch ID
  is retained before any step is requested. A lost creation reply can be
  recovered with **Resume retained batch**, which uses the unchanged original
  reservation even after the count field is edited or the page is reloaded.
  Reload and reconnect do not automatically query or resume a batch.
  Continuation windows are bounded; choose Resume again when a window ends.
  **Pause continuation**, hiding the panel or tab, disconnecting, or losing
  owner authority stops further continuation requests. An already admitted
  step can still apply. A step with an indeterminate outcome blocks later
  steps until the host can establish its outcome; the browser never creates
  a replacement batch to conceal missing evidence.
  The batch view reports requested, attempted, admitted, applied and settled
  counts separately. **Refresh outcome** and receipt paging only read retained
  outcomes, including while the owner is faulted. Every receipt preserves its
  own journal state; a completed batch does not imply disk durability.
  Paste a retained ID into **Open batch ID** to inspect it on its original
  host. **Reconnect batch owner** uses the retained endpoint; lookup and resume
  require the original owner session. Saved-reference conflicts remain visible
  and block continuation until explicitly reviewed. Copy the ID before choosing
  **Forget batch reference**; forgetting does not cancel or undo server work.
  **Live ecological interventions** stages whole-world or regional droughts, food intake
  embargoes, food blooms, meteor effects, and open/closed population injection
  policy changes on the native owner. Drought scales food regrowth; embargo
  prevents creatures from eating for its duration. Bloom adds food per cell;
  meteor removes creature health and destroys a chosen fraction of food.
  Choose **Whole world**, a circular region, or a rectangular region. Coordinates
  wrap across the native world's edges; they are not clamped. The circle uses
  the shortest wrapped distance and includes its radius boundary. A rectangle
  extends forward from its origin on both wrapped axes, including its starting
  edges and excluding its ending edges. Its width and height cannot exceed the
  world dimensions; a circle's radius cannot exceed half the smaller dimension.
  Region values are checked against the native owner's finite `f32` values and
  world bounds before submission. Population injection policy is always global.
  The canvas placement button arms one click on the displayed paused canvas
  to set the circle center or rectangle origin. Numeric entry remains available.
  Changing the painted publication, source, shape or mutation authority cancels
  pending placement. A different connection, owner, evolution epoch or world
  size resets the region draft to Whole world. The wrapped outline is a geometry
  preview; it does not predict exact affected-cell or creature counts from the
  sampled canvas. Those observations still come from native effect history.
  The compact live canvas and boundary description come from an actual native
  canvas publication. Telemetry summaries alone cannot authorize an intervention:
  they do not carry the evolution epoch. Staging requires both an observed paused
  canvas frame and current owner health and playback that permit the action.
  **Pause native world**, **Step native world once**, and **Run native world** use
  the same native command history and recovery as the main playback controls.
  An applied intervention receipt means its action was queued at the observed
  completed boundary. Step or Run lets the native owner apply its ecological
  effect on a subsequent scientific tick. The bounded **Observed ecological
  effects** pages show actual retained effects and expiry records, with explicit
  gaps where earlier records are no longer retained. These global records are
  not linked to a particular command receipt, and queue application does not
  establish journal durability or prove an ecological effect occurred.
  An uncertain intervention keeps its original action, request identity,
  session, epoch and control-revision guard in this page. **Retry unchanged
  original request** sends that exact guarded request, including after form
  edits and same-owner reconnection. Editing the region draft never moves or
  resizes the retained original intervention. A replacement owner cannot inherit it.
  **Inspect the retained original request** exposes the exact payload for review;
  **Refresh command outcome** reads a known receipt without staging another action.
  Keep the tab open: these intervention references are held in memory and do not
  survive a reload. **Forget intervention reference** only releases that local
  reference; it does not cancel an action already queued on the host.
  **Inspect native creatures, brains and inheritance** reads the connected
  owner's live population. Select a creature in its compact canvas, or enter
  its exact stable UID. The inspector shows observed physiology, lineage,
  inherited traits, 25 named senses and nine recorded outputs. Each response
  retains its own source tick and revisions; an older observation is not
  presented as the newest canvas state. Telemetry alone cannot establish the
  evolution epoch needed for these reads, and imported or historical views
  never become their live source.
  Open **Brain activity and output explanations** to inspect bounded activity,
  choose a layer and node, page retained weighted connections, and examine a
  selected actuator's effective output and available input contributions.
  The panel distinguishes retained evaluator activity from verified
  feed-forward reconstruction, and explicitly reports unsupported, unavailable
  or clipped observations. Weight-based contribution estimates do not establish
  causation or reconstruct a complete recurrent history.
  **Inherited genome and parent differences** pages through canonical genes
  and typed parent differences using the owner's genome digest. It distinguishes
  founders, available comparisons and unavailable parents. A comparison with
  one parent does not attribute every difference to mutation. Genome reads occur
  on selection, paging and explicit refresh; they do not poll each new frame.
  Brain and genome panels read only while open. Hiding the inspection panel or
  tab cancels its pending reads; disconnecting, changing owners or changing
  evolution epochs clears the native selection. These read-only observations
  do not require mutation authority and remain separate from the local world's
  selected creature and playback.
  **Save host checkpoint** captures a completed native state through the
  existing owner service. It becomes available only after current owner
  health permits capture. A selected saved source can launch an unchanged
  future or a treatment beside an unchanged control: drought, food shock,
  temperature stress, cooperation, population injection policy, or archived
  genomes. Choose 1–10,000 future ticks and a treatment delay shorter than the
  horizon. Archive resurrection requires a complete owner checkpoint with a
  retained behavioral archive. Cooperation exposes the actual transfer amount
  and positive sharing distance; its legacy fraction is explicitly labelled
  as recorded-only. A blank partner chance preserves the saved value, while
  zero explicitly overrides it.
  The canonical native controller retains an original request before sending
  a save or study. If its response is lost, **Retry same save** or **Retry same
  study request** uses the unchanged source, payload and identity even after
  form edits. References survive a reload in this tab when session storage is
  available; restoring one never automatically sends a request. Only the same
  endpoint and owner session can retry it. **Recover original requests** lets
  you inspect and explicitly forget older references. Forgetting a reference
  does not cancel server work. **Cancel selected study** requests cancellation
  and displays the host's observed status. Independent studies from retained
  checkpoints remain available when the live owner is faulted; capturing a
  new live checkpoint remains disabled.
  **Matched-seed experiments** uses that same explicit native connection to
  run independent worlds across a shared seed cohort. Author 2–8 ordered arms,
  each with a brain family, initial configuration overrides, and an ordered
  schedule of live setting changes. Every arm receives the same 1–32 distinct
  unsigned 64-bit seeds, retained exactly even beyond JavaScript's integer
  precision. Fresh runs use the native runner's defaults and founder policy
  plus the authored overrides; they do not start from the browser world or
  the selected checkpoint. Choose a horizon of up to 10 million ticks and
  up to eight simultaneous runs, subject to the host's resource reservations.
  The shared editor can duplicate and reorder arms, generate bounded parameter
  sweeps, and review imported plans before replacing the draft. Download or
  open a portable plan independently of the connection; importing a plan
  never submits work. Its settings describe inputs, not a saved population
  or an observed result.
  Browse retained batches and page through their runs. An uncertain creation
  response retains the original request for explicit retry against the same
  host and owner session, including after a reload in the same tab. Cancel
  unfinished runs, resume an eligible batch, or retry failed runs from the
  native service's verified saved progress. The controller requires the
  observed generation for failure retry and preserves completed runs and
  previous failure evidence. These controls display the service's observed
  state, rather than treating an uncertain response as success.
  For completed arms, request the native engine's paired endpoint comparison
  or a whole-experiment report across selected endpoints with joint correction.
  The shared report retains matched-seed coverage and the distinction between
  descriptive single-pair results and supported inference. Downloads verify
  original run files against the host's declared sizes and SHA-256 checksums;
  a complete ZIP also validates its manifest, file paths and experiment/run
  identity. Exported browser observation JSON keeps the admitted request when
  this tab retains it, plus observed status and comparison reports. It is
  separate from the native run bundle and makes no replay claim.
  **Investigate recorded populations and events** uses that same observed
  native source. Refresh the stored-run catalog, explicitly apply a run, then
  discover and apply an island. Load 64, 128 or 256 recorded population
  summaries, seek through an exact tick, or navigate Older, Back and Newest.
  Counts and ticks preserve their full integer precision; cadence gaps remain
  gaps. **Events at tick** opens the selected row's narrative context. Search
  retained events with an optional tick range and use **Population at tick**
  to inspect an event's recorded population. These reads leave both simulation
  owners unchanged. Hiding the native panel, leaving Lab, hiding the page, or
  disconnecting cancels and invalidates outstanding history reads. An old
  response cannot populate a reopened panel or a replacement host session.
  History pages describe currently retained evidence; they do not reconstruct
  world frames or establish full recorded-input replay.
  **Review saved tick in World** opens the selected native checkpoint in the
  public 3D field. **Review exact tick in World** asks the connected native owner
  to reconstruct an explicit target with its recorded inputs. Adjust the target
  by one or ten ticks, or enter an exact tick; editing alone sends no seek.
  Both reads use the shared native checkpoint protocol and its source/session
  validation. Reconstruction verifies the complete captured interval against the
  host's captured current digest and refuses missing or unsupported history.
  The World panel shows the host, session, checkpoint, target, source digest,
  and captured verification endpoint. It does not invent a separate target digest.
  The same accepted native state also appears in the Lab's inline canvas, with
  its creatures and environment. Its caption distinguishes the displayed tick,
  checkpoint digest and verified endpoint. **Seek in Lab** returns to those
  controls and the inline canvas while keeping the accepted view.
  If the 3D field is unavailable, the accepted state remains available in the
  inline canvas. **Open accepted state in World** retries 3D presentation from
  that same accepted state, without requesting another reconstruction.
  Native review is read only: the local world's playback continues independently.
  While World displays a native source, local mutation controls stay disabled;
  **Live** restores the current local view.
  Closing the connection or observing a replacement host session ends that review;
  a cancelled or obsolete response cannot reopen it. The field uses the native
  positions and a smoothed elevation overview, with simplified creature glyphs
  and a fixed display radius because the compact protocol omits native body size,
  contact limits and detailed activity.
  **Download replay package** saves the selected native checkpoint and its
  recorded scientific inputs through the captured endpoint in a `.sbreplay`
  file. After disconnecting, run
  `scriptbots-app replay --package meadow.sbreplay --target-tick 125 --out tick-125.json`
  with a tick inside that file's captured interval. Open the resulting JSON
  under **Recorded observation JSON** to view the independently verified frame
  in World. You can repeat the command at another tick using the same package.
  A completed paired comparison can also open either arm in World at its selected
  sample. For an offline review, open the original `.sbstudy` and its matching
  results JSON, then choose **Review saved control in World** or **Review saved
  treatment in World**. Seek anywhere from the saved tick through the recorded
  endpoint. Every seek restores the embedded browser continuation, reapplies
  the chosen arm's scheduled inputs in order, and checks its sampled measurements
  and complete terminal scientific digest before displaying the requested frame.
  The frame at a treatment boundary precedes actions queued for the following step.
  Save and load browser continuations or compatible scientific world cuts using
  local files. The filename extension selects the format when loading or
  reviewing `.sbcheckpoint` and `.sbworld` files. **Review checkpoint** and
  **Review preset** open the saved state in the 3D field while the live world
  keeps its own playback state.
  Seek to an exact tick within 256 steps after the save. The review runs
  a separate continuation from that state and can rewind to the saved tick.
  Seeking yields between batches of at most eight simulation ticks. **Live** closes
  the review, cancels its remaining steps, and restores the live view; it cannot
  interrupt a running batch. The last reviewed frame remains visible until a seek
  succeeds. Failed seeks can retry from the original saved state. Running imports
  are paused once inside their independent review owner, without changing live playback.
  Share and fork copies a `#world=sbb1.…` link that rebuilds
  the open world at tick zero (the Wasm's `permalinkOf` launch recipe), or
  opens a fork with one registry setting changed (`fork`). The page opens a
  link from its address at load and on `hashchange` through
  `init_from_permalink`, and Reset reopens a linked world. To word each
  setting's allowed range for the open world, `lib/share.mjs` repeats the
  cross-setting rules of `ScriptBotsConfig::validate` and the link bounds in
  `scriptbots-web`'s `launch.rs`; change it when they change. A later build
  opens a link only if it re-encodes it byte for byte. The worker then asks
  `check_build_match` whether the link's recorded build inputs match its own,
  and when they differ, or either record is incomplete, the page says the run
  may not match the one the sender saw. The notice stays through Reset, which rebuilds the same
  link, and goes when another world opens. `test-live.mjs` opens
  `test-fixtures/world-link-476c02a0.txt`, a link from an older build, to check
  that notice.

With the workbench focused outside a form, Space toggles playback, O and L
open Observatory and Lab, and F toggles follow for a selected creature.

The browser runs the Rust owner in a dedicated Wasm worker. To start with
founders, choose **Lab › Start scenario**. Evolution Meadow applies
`scenarios/evolution_meadow_v1.scenario.toml` to the Rust defaults and seeds
64 mixed-brain founders with the scenario's first seed. In that scenario and
Closed Meadow, meals earn progress toward reproduction and a parent pays the
new creature's starting reserve.
Fast-forward suspends 3D drawing while the same world continues. New browser worlds use swept solid
body contact, as do default native desktop runs. Saved worlds retain the
locomotion model they were created with so they can be replayed exactly.
On eligible cross-origin-isolated desktops, the live owner uses four Wasm
workers for the same scientific steps. Phones, browsers without reported
memory headroom, and failed pool startups use the serial artifact. Studies
and checkpoint review use the serial artifact in a separate worker. On
threaded desktops, the field can open while the serial download is pending.
Where the browser can transfer a compiled module to the worker, Lab
prepares it for offline use and instantiates it on the first study or review.
The worker has at most one unpublished
frame packet awaiting the viewport's acknowledgement. For the two packaged
scenarios, the Bevy exporter supplies the desktop heightfield, the surrounding
landscape, grass, water, creature meshes and terrain photo layers. The
browser selects a baked field only when its original scientific terrain
matches the live owner's fingerprint. Other imported terrains use the
live height grid. FrankenThreeD draws the meshes and composes the desktop
photo layers with its own PBR material and lighting. Creatures and their
selection marker sample the same triangles used for the field.

Fetching the static files on first launch requires a connection. As soon as
Meadow opens, the loaded tab can simulate, analyze, stage actions, and exchange
files offline. Keep the tab connected while the comparison worker initializes
and Food-funded Meadow downloads. Once those finish, comparisons and both
packaged scenarios are available offline. Reloading offline depends on the
browser cache.
The site has no hosted API, account, or telemetry collection service. The
optional native Lab connects only to the host URL entered by the user. Select
a native checkpoint and request an exact target tick to reconstruct recorded
history. The host checks the interval through its captured endpoint; World and
the Lab's inline canvas present the same accepted native state and distinguish
the target tick, checkpoint digest and verified endpoint.
**Save observation** downloads the original native response for the accepted scene
(`scriptbots.checkpoint-canvas.v1` or `scriptbots.checkpoint-replay.v1`). In a
loaded Lab, **Open a saved observation** reads this JSON without a host connection.
It checks the frame identity, checkpoint and replay bounds, then draws the scene
in a separate file review. The evidence describes the host’s verification at capture
time. Opening the file does not rerun the simulation or authenticate that report.
The public native panel also supports live-owner playback commands and outcome
recovery, recorded population and event investigation, saved-source studies,
checkpoint capture, retained study inspection, matched-seed
experiment authoring, batch control, statistical reports and verified artifact downloads.

### Connect a native study host

In **Lab › Native host studies, history and World review**, enter the native server's WebSocket stream
endpoint, such as `ws://127.0.0.1:8088/api/ws/stream` for a local server, or
`wss://lab.example/api/ws/stream` for a secure remote endpoint. Choose
**Connect**. The browser initializes the shared WASM binary decoder lazily,
requests telemetry and canvas publications with `max_fps: 1`, and reads the
catalogs for that observed session. Merely opening the panel sends no
network request to a native host.

The native control server must explicitly allow the page's exact Origin. For
the public workbench, a local server can be started with:

```bash
SCRIPTBOTS_CONTROL_REST_ENABLED=1 \
SCRIPTBOTS_CONTROL_REST_ADDR=127.0.0.1:8088 \
SCRIPTBOTS_CONTROL_ALLOWED_ORIGINS=https://scriptbots.org \
scriptbots-app --mode server --storage file
```

Use the actual workbench origin when self-hosting, including its port. The
server continues to enforce its authority, Origin and session checks. HTTP
reads omit credentials, endpoint URLs cannot contain credentials, and a saved
endpoint does not establish permission to access a different owner.
For a remote deployment, supply HTTPS/WSS and configure
`SCRIPTBOTS_CONTROL_ALLOWED_AUTHORITIES` for the authority reaching the native
listener. Its targeting policy refuses forwarded headers, so the deployment
must preserve the configured Host without adding `Forwarded` or
`X-Forwarded-*` headers. These allowlists are request-target checks, not user
authentication. Keep access to the host within the intended operator boundary.
The public page's content policy permits HTTPS/WSS and loopback HTTP/WS;
browser mixed-content or local-network restrictions may still require a
secure endpoint. A failed connection leaves the local Lab available.

Retained studies and experiments may survive a server restart. Their catalogs
come from the newly negotiated session; no earlier observation or unresolved
mutation is rebound to a different owner. Opening an experiment's nested
panel enables its own bounded HTTP request slot. Hiding either panel or the
browser tab cancels its pending reads and downloads; opening it again resumes
observation, without resubmitting an unconfirmed mutation. Reports and bundles
describe saved scientific state and artifact integrity, without claiming that
another build can reproduce their digests.

The site icon (`brand/icon.svg`, a ScriptBot with its spike raised) and its
favicon, Apple touch, PWA and maskable rasters are published at the site root
with `site.webmanifest`. The Open Graph (1200 × 630) and X (1200 × 600) share
cards in `media/` crop the real `creatures.webp` capture. The site builder
rewrites their absolute URLs into the release namespace, so a cached social
preview shows the build that served it.

The four `media/workbench-*.webp` captures in the field guide's "Reading the
screen" section are `test-live.mjs` screenshots at 1440 × 1000:
`meadow-live.png` (World), `workbench-deep-creature.png` (creature),
`workbench-observatory.png` and `workbench-lab.png`, encoded with
`cwebp -q 75 -m 6`. Their numbered pins are placed in the captures' own pixel
coordinates, so when the workbench layout changes, retake the captures and
move the pins with them.

## Build and verify

Set up an external scratch directory, the locked Cargo dependencies, the
`wasm32-unknown-unknown` Rust target, the `rust-src` component for the pinned
nightly, the `wasm-bindgen` CLI version from
`Cargo.lock`, Bun, and Python 3.11 or newer. Run commands below as DSR quality
checks with the ScriptBots checkout as the work directory. Use a clean source
revision for the Wasm build and the public site.

1. Fetch the locked browser dependencies with `cargo fetch --locked --target wasm32-unknown-unknown`.
2. Build both browser artifacts with `CARGO_TARGET_DIR=/scratch/target bash web/build-wasm.sh /scratch/wasm`.
3. Archive the exact FrankenThreeD source with Git.
   ```sh
   git -C /path/to/franken_threed -c tar.umask=0002 archive --format=tar \
     --output=/scratch/franken.tar 5f71c67c5a63e78a576e307dabf0418d8fb5ec01 tools/ingest LICENSE
   ```
4. Obtain [Three.js 0.186.0](https://registry.npmjs.org/three/-/three-0.186.0.tgz)
   as `/scratch/three.tgz`. The site builder verifies both archive digests.
5. Create an empty `/scratch/native` directory. Export the native scene
   buffers with the locked desktop toolchain, then record the checkout's
   exact revision in `/scratch/native/source-revision.txt`. The exporter
   is CPU-only and does not start Bevy or open a GPU device.
   ```sh
   cargo run --offline --locked --release -j 1 -p scriptbots-bevy --example export_browser_scene -- \
     /scratch/native 42,6000,3000,50 11,2000,1000,50
   mkdir /scratch/closed-native
   cargo run --offline --locked --release -j 1 -p scriptbots-bevy --example export_browser_scene -- \
     /scratch/closed-native 173,1200,600,50
   for extension in bin txt; do
     cp "/scratch/closed-native/field-173.$extension" "/scratch/native/field-closed-173.$extension"
   done
   git rev-parse HEAD > /scratch/native/source-revision.txt
   ```
6. Assemble fresh output with
   `bash web/build-site.sh /scratch/franken.tar /scratch/three.tgz /scratch/wasm /scratch/native /scratch/site`.
   The published `build.json` identifies the native exporter revision and
   hashes the compressed meshes, textures, and browser assets.
7. Run `node web/test-live.mjs /scratch/site /scratch/local-proof` with
   Playwright available. Set `SCRIPTBOTS_PLAYWRIGHT` to an existing Playwright
   module path and `SCRIPTBOTS_CHROMIUM` to a Chromium executable if needed.
   The test drives the real canvas and lab, blocks network access, checks the
   Observatory against the census, and writes live screenshots to the evidence
   directory. It accepts an HTTPS URL in place of the local directory.

## Host

The deployment is a Cloudflare Workers Static Assets project, and a deployment
serves only its own files. Pages load their styles, scripts, Wasm and presets
from `releases/<revision>/`, so a page that still holds the old HTML loses all of
them at the switch: an open tab until it reloads, and a new visitor whose edge
still serves the old homepage (one did about 30 seconds after a deployment).
Deploy the tested directory together with the live release's own
`releases/<revision>/` directory, taken from that release's tested build after
checking that its `build.json` is byte-identical to
`https://scriptbots.org/build.json` and that every file under the path matches
its recorded size and hash. Keep only that one release; the next deployment
drops it. Run the dry run, deployment and public smoke test through DSR, and
give the edges a minute before the public test.

The `scriptbots.org` zone redirects HTTP to HTTPS so WebGPU has a secure
context. The hostname's [Cloudflare configuration rule](https://developers.cloudflare.com/rules/configuration-rules/settings/#disable-real-user-monitoring-rum)
sets `disable_rum` to `true` to keep default analytics injection out of the
browser runtime.

```sh
live_site_revision=$(jq -er '.site | select(test("^[0-9a-f]{40}$"))' /scratch/live-site/build.json) &&
deploy_dir=$(mktemp -d /scratch/scriptbots-deploy.XXXXXXXX) &&
cp -R /scratch/site/. "$deploy_dir" &&
cp -R "/scratch/live-site/releases/$live_site_revision" "$deploy_dir/releases/" &&
wrangler deploy --dry-run --no-autoconfig --strict --config web/wrangler.jsonc --assets "$deploy_dir"
```

After the dry run succeeds, use the same `deploy_dir` for the publish and
subsequent smoke test through DSR.

```sh
wrangler deploy --no-autoconfig --strict --config web/wrangler.jsonc --assets "$deploy_dir"
node web/test-live.mjs https://scriptbots.org/ /scratch/public-proof
```
