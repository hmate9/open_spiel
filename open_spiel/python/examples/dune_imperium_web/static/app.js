const state = {
  catalog: null,
  session: null,
  selectedHandIndex: null,
  choiceActions: [],
  loading: false,
};

const elements = {
  setupForm: document.querySelector("#setup-form"),
  humanSeat: document.querySelector("#human-seat"),
  seed: document.querySelector("#seed"),
  setupPanel: document.querySelector("#setup-panel"),
  gameShell: document.querySelector("#game-shell"),
  statusMessage: document.querySelector("#status-message"),
  playStatusMessage: document.querySelector("#play-status-message"),
  resetButton: document.querySelector("#reset-button"),
  matchResetButton: document.querySelector("#match-reset-button"),
  roundLabel: document.querySelector("#round-label"),
  phaseLabel: document.querySelector("#phase-label"),
  currentPlayerLabel: document.querySelector("#current-player-label"),
  promptLabel: document.querySelector("#prompt-label"),
  conflictCard: document.querySelector("#conflict-card"),
  imperiumRow: document.querySelector("#imperium-row"),
  reserveStrip: document.querySelector("#reserve-strip"),
  boardGroups: document.querySelector("#board-groups"),
  simpleActions: document.querySelector("#simple-actions"),
  pendingActions: document.querySelector("#pending-actions"),
  fallbackActions: document.querySelector("#fallback-actions"),
  playerPanels: document.querySelector("#player-panels"),
  handCards: document.querySelector("#hand-cards"),
  intrigueCards: document.querySelector("#intrigue-cards"),
  moveLog: document.querySelector("#move-log"),
  handHelp: document.querySelector("#hand-help"),
  choiceOverlay: document.querySelector("#choice-overlay"),
  choiceActions: document.querySelector("#choice-actions"),
  choiceTitle: document.querySelector("#choice-title"),
  closeChoice: document.querySelector("#close-choice"),
};

const seatSelectors = [
  document.querySelector("#seat-0-bot"),
  document.querySelector("#seat-1-bot"),
  document.querySelector("#seat-2-bot"),
];

const PLAYER_COLORS = ["var(--seat-0)", "var(--seat-1)", "var(--seat-2)"];
const MAX_INFLUENCE = 6;
const MAX_SCORE = 12;
const MAX_COMBAT = 20;

const FACTION_LAYOUT = [
  { name: "Emperor", slug: "emperor", spaces: ["Conspire", "Wealth"] },
  { name: "Spacing Guild", slug: "spacing-guild", spaces: ["Heighliner", "Foldspace"] },
  { name: "Bene Gesserit", slug: "bene-gesserit", spaces: ["Selective Breeding", "Secrets"] },
  { name: "Fremen", slug: "fremen", spaces: ["Hardy Warriors", "Stillsuits"] },
];

const LANDSRAAD_SPACES = [
  "High Council",
  "Mentat",
  "Rally Troops",
  "Hall of Oratory",
  "Swordmaster",
];

const CHOAM_SPACES = ["Sell Melange", "Secure Contract"];
const CENTRAL_SPACES = [
  "Carthag",
  "Arrakeen",
  "Research Station",
  "Sietch Tabr",
  "Imperial Basin",
  "Hagga Basin",
  "The Great Flat",
];

const SPICE_BONUS_SPACES = ["The Great Flat", "Hagga Basin", "Imperial Basin"];

const PHASE_TRACK = [
  { id: "setup", label: "Round Start" },
  { id: "turns", label: "Player Turns" },
  { id: "combat", label: "Combat" },
  { id: "makers", label: "Makers" },
  { id: "recall", label: "Recall" },
];

function slugifyName(value) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
}

function seatColor(seat) {
  return PLAYER_COLORS[seat % PLAYER_COLORS.length];
}

function seatTokenLabel(seat) {
  return `P${seat}`;
}

function clamp(value, minValue, maxValue) {
  return Math.min(maxValue, Math.max(minValue, value));
}

function setStatus(message, isError = false) {
  const color = isError ? "#992c20" : "";
  [elements.statusMessage, elements.playStatusMessage].forEach((node) => {
    if (!node) return;
    node.textContent = message;
    node.style.color = color;
  });
}

function syncPlayingChrome() {
  document.body.classList.toggle("is-playing", Boolean(state.session));
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(payload.detail || response.statusText);
  }
  return response.json();
}

function createCard(card, extra = {}) {
  const cardElement = document.createElement("button");
  cardElement.type = "button";
  cardElement.className = "card-button card";
  const clickable = extra.onClick;
  if (clickable) {
    cardElement.classList.add("is-clickable");
    cardElement.addEventListener("click", extra.onClick);
  } else {
    cardElement.disabled = true;
  }
  if (extra.selected) {
    cardElement.classList.add("is-selected");
  }
  if (extra.legal) {
    cardElement.classList.add("is-legal");
  }

  const header = document.createElement("div");
  header.className = "card-header";
  const title = document.createElement("h3");
  title.className = "feature-card-title";
  title.textContent = card?.name || "Unknown Card";
  header.appendChild(title);

  const meta = document.createElement("div");
  meta.className = "card-meta";
  const typePill = document.createElement("span");
  typePill.className = "pill";
  typePill.textContent = card?.type ? card.type.replaceAll("_", " ") : "unknown";
  meta.appendChild(typePill);
  if (extra.tag) {
    const tag = document.createElement("span");
    tag.className = "pill";
    tag.textContent = extra.tag;
    meta.appendChild(tag);
  }

  const copy = document.createElement("p");
  copy.className = "card-copy";
  copy.textContent = card?.description || "No visible rules text.";

  cardElement.append(header, meta, copy);
  return cardElement;
}

function playerLabel(player) {
  const leaderName = player.leader?.name || `Seat ${player.seat}`;
  return `Seat ${player.seat} · ${leaderName}`;
}

function legalActionFor(predicate) {
  return (state.session?.legal_actions || []).filter(predicate);
}

function legalPlayAgentActions() {
  return legalActionFor((action) => action.kind === "play_agent");
}

function pluralize(value, singular, plural = `${singular}s`) {
  return `${value} ${value === 1 ? singular : plural}`;
}

function titleCaseWords(value) {
  return value.replace(/([a-z])([A-Z])/g, "$1 $2");
}

function actionDisplayLabel(action) {
  switch (action.kind) {
    case "combat_deploy":
      return `Deploy ${pluralize(action.count, "troop")}`;
    case "sell_melange":
      return `Sell ${pluralize(action.count, "spice", "spice")}`;
    case "count_choice":
      return `${titleCaseWords(action.choice_group)} · ${action.count}`;
    case "simple_button":
      return action.label.replace(/([a-z])([A-Z])/g, "$1 $2");
    case "choose_faction":
      return `Choose ${action.faction}`;
    case "choose_space":
      return `Choose ${action.space}`;
    case "trash_card":
      return action.skip ? "Skip trashing a card" : action.label;
    default:
      return action.label;
  }
}

function setChoiceOverlay(title, actions) {
  state.choiceActions = actions;
  if (!actions.length) {
    elements.choiceOverlay.classList.add("is-hidden");
    return;
  }
  elements.choiceTitle.textContent = title;
  elements.choiceOverlay.classList.remove("is-hidden");
  elements.choiceActions.replaceChildren();
  for (const action of actions) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "action-button";
    button.textContent = actionDisplayLabel(action);
    button.addEventListener("click", async () => {
      await submitAction(action.id);
      setChoiceOverlay("", []);
    });
    elements.choiceActions.appendChild(button);
  }
}

function closeChoiceOverlay() {
  setChoiceOverlay("", []);
}

function renderSetup() {
  const seatOptions = [
    { value: "0", label: "Seat 0 · Paul Atreides" },
    { value: "1", label: "Seat 1 · Glossu \"The Beast\" Rabban" },
    { value: "2", label: "Seat 2 · Earl Memnon Thorvald" },
  ];
  elements.humanSeat.replaceChildren();
  for (const option of seatOptions) {
    const node = document.createElement("option");
    node.value = option.value;
    node.textContent = option.label;
    elements.humanSeat.appendChild(node);
  }

  for (const select of seatSelectors) {
    select.replaceChildren();
    const humanOption = document.createElement("option");
    humanOption.value = "human";
    humanOption.textContent = "Human";
    select.appendChild(humanOption);
    for (const bot of state.catalog.bots) {
      const option = document.createElement("option");
      option.value = bot.key;
      option.textContent = `${bot.label} · ${bot.description}`;
      select.appendChild(option);
    }
  }

  seatSelectors[0].value = "human";
  seatSelectors[1].value = state.catalog.bots.find((bot) => bot.key === "ismcts-128")?.key || "random";
  seatSelectors[2].value = state.catalog.bots.find((bot) => bot.key === "ismcts-512")?.key || "random";
  updateSeatSelectors();
}

function updateSeatSelectors() {
  const humanSeat = Number(elements.humanSeat.value || 0);
  seatSelectors.forEach((select, index) => {
    select.value = index === humanSeat ? "human" : (select.value === "human" ? "random" : select.value);
    select.disabled = index === humanSeat;
  });
}

function isHumanTurn() {
  return Boolean(
      state.session &&
      !state.session.status.terminal &&
      state.session.status.current_player === state.session.session.human_seat,
  );
}

async function startMatch(event) {
  event.preventDefault();
  const humanSeat = Number(elements.humanSeat.value);
  const aiSpecs = seatSelectors.map((select, index) => (
    index === humanSeat ? "human" : select.value
  ));
  try {
    setStatus("Starting match…");
    state.session = await fetchJson("/api/sessions", {
      method: "POST",
      body: JSON.stringify({
        human_seat: humanSeat,
        ai_specs: aiSpecs,
        seed: elements.seed.value ? Number(elements.seed.value) : null,
      }),
    });
    state.selectedHandIndex = null;
    closeChoiceOverlay();
    elements.gameShell.classList.remove("is-hidden");
    elements.resetButton.disabled = false;
    syncPlayingChrome();
    renderSession();
    setStatus("Match ready.");
  } catch (error) {
    setStatus(error.message, true);
  }
}

async function resetMatch() {
  if (!state.session) return;
  try {
    setStatus("Resetting match…");
    state.session = await fetchJson(`/api/sessions/${state.session.session.id}/reset`, {
      method: "POST",
    });
    state.selectedHandIndex = null;
    closeChoiceOverlay();
    syncPlayingChrome();
    renderSession();
    setStatus("Match reset.");
  } catch (error) {
    setStatus(error.message, true);
  }
}

async function submitAction(actionId) {
  if (!state.session || state.loading) return;
  state.loading = true;
  try {
    state.session = await fetchJson(
        `/api/sessions/${state.session.session.id}/actions`,
        {
          method: "POST",
          body: JSON.stringify({ action_id: actionId }),
        },
    );
    state.selectedHandIndex = null;
    syncPlayingChrome();
    renderSession();
    setStatus("");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    state.loading = false;
  }
}

function renderStatus() {
  elements.roundLabel.textContent = state.session.status.round;
  elements.phaseLabel.textContent = state.session.status.phase_label;
  if (state.session.status.current_player >= 0) {
    const player = state.session.players.find(
        (item) => item.seat === state.session.status.current_player,
    );
    elements.currentPlayerLabel.textContent = player ? playerLabel(player) : "Unknown";
  } else {
    elements.currentPlayerLabel.textContent = state.session.status.terminal ? "Game Over" : "Chance";
  }
  elements.promptLabel.textContent = state.session.status.pending_decision_label;
}

function renderConflict() {
  elements.conflictCard.replaceChildren();
  const card = state.session.board.conflict;
  if (!card) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "No active conflict.";
    elements.conflictCard.appendChild(empty);
    return;
  }
  elements.conflictCard.appendChild(createCard(card));
}

function renderImperiumRow() {
  elements.imperiumRow.replaceChildren();
  elements.reserveStrip.replaceChildren();

  const buyRowActions = legalActionFor((action) => action.kind === "buy_row");
  const buyReserveActions = legalActionFor((action) => action.kind === "buy_reserve");

  state.session.board.imperium_row.forEach((card, index) => {
    const action = buyRowActions.find((item) => item.row_slot === index);
    const cardElement = createCard(card, {
      legal: Boolean(action),
      tag: action ? "Buy" : null,
      onClick: action ? () => submitAction(action.id) : null,
    });
    elements.imperiumRow.appendChild(cardElement);
  });

  for (const action of buyReserveActions) {
    const wrapper = document.createElement("button");
    wrapper.type = "button";
    wrapper.className = "seat-chip";
    wrapper.textContent = action.label;
    wrapper.addEventListener("click", () => submitAction(action.id));
    elements.reserveStrip.appendChild(wrapper);
  }
}

function actionsForSpace(spaceName) {
  return legalActionFor((action) =>
    (action.kind === "play_agent" || action.kind === "choose_space") &&
    action.space === spaceName,
  );
}

function handleSpaceClick(spaceName) {
  const actions = actionsForSpace(spaceName);
  if (!actions.length) return;
  if (state.selectedHandIndex !== null) {
    const filtered = actions.filter((action) => action.hand_index === state.selectedHandIndex);
    if (filtered.length === 1) {
      submitAction(filtered[0].id);
      return;
    }
    if (filtered.length > 1) {
      setChoiceOverlay(`Choose a ${spaceName} action`, filtered);
      return;
    }
  }
  if (actions.length === 1) {
    submitAction(actions[0].id);
    return;
  }
  setChoiceOverlay(`Choose a ${spaceName} action`, actions);
}

function influenceFor(player, factionName) {
  return player.influence.find((entry) => entry.faction === factionName)?.value || 0;
}

function allianceOwner(factionName) {
  return state.session.board.alliances.find((entry) => entry.faction === factionName)?.owner ?? -1;
}

function spiceBonusFor(spaceName) {
  const index = SPICE_BONUS_SPACES.indexOf(spaceName);
  if (index < 0) return 0;
  const bonus = state.session.board.maker_bonus_spice?.[index] || 0;
  return Number(bonus);
}

function createTrackMarker(label, seat, styleMap) {
  const marker = document.createElement("div");
  marker.className = "track-marker";
  marker.textContent = label;
  marker.style.background = seatColor(seat);
  Object.assign(marker.style, styleMap);
  return marker;
}

function appendInfluenceMarkers(scale, factionName) {
  const grouped = new Map();
  for (const player of state.session.players) {
    const value = clamp(influenceFor(player, factionName), 0, MAX_INFLUENCE);
    const bucket = grouped.get(value) || [];
    bucket.push(player);
    grouped.set(value, bucket);
  }

  grouped.forEach((players, value) => {
    players.forEach((player, index) => {
      const horizontalOffset = (index - (players.length - 1) / 2) * 15;
      const marker = createTrackMarker(seatTokenLabel(player.seat), player.seat, {
        left: `calc(50% + ${horizontalOffset}px - 12px)`,
        bottom: `calc(${(value / MAX_INFLUENCE) * 100}% - 12px)`,
      });
      scale.appendChild(marker);
    });
  });
}

function createFactionZone(layout, spaceStateByName) {
  const zone = document.createElement("section");
  zone.className = `faction-zone faction-zone--${layout.slug}`;

  const track = document.createElement("div");
  track.className = "faction-zone__track";
  track.dataset.faction = layout.slug;

  const crest = document.createElement("div");
  crest.className = "faction-zone__crest";

  const title = document.createElement("h3");
  title.className = "track-title";
  title.textContent = layout.name;

  const owner = document.createElement("span");
  owner.className = "track-owner";
  const ownerSeat = allianceOwner(layout.name);
  owner.textContent = ownerSeat >= 0 ? `Alliance · P${ownerSeat}` : "Alliance Open";

  const scale = document.createElement("div");
  scale.className = "influence-scale";
  [0, 2, 4, 6].forEach((value) => {
    const label = document.createElement("span");
    label.className = "influence-scale__label";
    label.textContent = String(value);
    label.style.bottom = `calc(${(value / MAX_INFLUENCE) * 100}% - 8px)`;
    scale.appendChild(label);
  });
  appendInfluenceMarkers(scale, layout.name);

  track.append(crest, title, owner, scale);

  const spaces = document.createElement("div");
  spaces.className = "faction-zone__spaces";
  layout.spaces.forEach((spaceName) => {
    spaces.appendChild(createBoardSpace(spaceStateByName.get(spaceName)));
  });

  zone.append(track, spaces);
  return zone;
}

function createRegion(labelText, className, spaceNames, spaceStateByName) {
  const region = document.createElement("section");
  region.className = `board-region ${className}`;

  const label = document.createElement("h3");
  label.className = "region-label";
  label.textContent = labelText;
  region.appendChild(label);

  spaceNames.forEach((spaceName) => {
    region.appendChild(createBoardSpace(spaceStateByName.get(spaceName)));
  });
  return region;
}

function createSpaceTag(label) {
  const tag = document.createElement("span");
  tag.className = "space-tag";
  tag.textContent = label;
  return tag;
}

function createBoardSpace(space) {
  const slug = slugifyName(space.name);
  const button = document.createElement("button");
  button.type = "button";
  button.className = `board-space space--${slug}`;
  button.dataset.group = space.group;

  const availableActions = actionsForSpace(space.name);
  const matchingSelected = legalPlayAgentActions().filter(
      (action) => action.space === space.name && action.hand_index === state.selectedHandIndex,
  );

  if (availableActions.length) {
    button.classList.add("is-legal");
  }
  if (matchingSelected.length) {
    button.classList.add("is-selected");
  }

  button.addEventListener("click", () => handleSpaceClick(space.name));

  const header = document.createElement("div");
  header.className = "space-header";

  const title = document.createElement("h4");
  title.className = "space-title";
  title.textContent = space.name;
  header.appendChild(title);

  if (space.combat) {
    const combatFlag = document.createElement("span");
    combatFlag.className = "space-flag";
    combatFlag.textContent = "⚔";
    header.appendChild(combatFlag);
  }

  const tagRow = document.createElement("div");
  tagRow.className = "space-tags";
  if (space.spice_cost) {
    tagRow.appendChild(createSpaceTag(`${space.spice_cost} spice`));
  }
  if (space.water_cost) {
    tagRow.appendChild(createSpaceTag(`${space.water_cost} water`));
  }
  if (space.solari_cost) {
    tagRow.appendChild(createSpaceTag(`${space.solari_cost} solari`));
  }
  if (space.once_per_game) {
    tagRow.appendChild(createSpaceTag("once"));
  }
  const bonus = spiceBonusFor(space.name);
  if (bonus > 0) {
    tagRow.appendChild(createSpaceTag(`+${bonus} spice`));
  }

  const footer = document.createElement("div");
  footer.className = "space-footer";

  const occupantRow = document.createElement("div");
  occupantRow.className = "occupant-row";
  const occupiedSeats = space.occupants
    .map((count, seat) => ({ count, seat }))
    .filter((entry) => entry.count > 0);
  if (!occupiedSeats.length) {
    occupantRow.appendChild(createSpaceTag("open"));
  } else {
    occupiedSeats.forEach((entry) => {
      const chip = document.createElement("span");
      chip.className = "occupant-chip";
      chip.textContent = `P${entry.seat}:${entry.count}`;
      occupantRow.appendChild(chip);
    });
  }
  footer.appendChild(occupantRow);

  if (space.control_space) {
    const control = document.createElement("div");
    const chip = document.createElement("span");
    chip.className = "control-chip";
    chip.textContent = space.control_owner >= 0 ? `Control · P${space.control_owner}` : "Control Open";
    control.appendChild(chip);
    footer.appendChild(control);
  }

  button.append(header);
  if (tagRow.childElementCount) {
    button.appendChild(tagRow);
  }
  button.appendChild(footer);
  return button;
}

function createScoreTrack() {
  const track = document.createElement("section");
  track.className = "board-track score-track";

  const label = document.createElement("h3");
  label.className = "score-track__label";
  label.textContent = "Score";

  const lane = document.createElement("div");
  lane.className = "score-track__lane";

  for (let value = 0; value <= MAX_SCORE; value += 1) {
    const tick = document.createElement("div");
    tick.className = "score-track__tick";
    tick.style.bottom = `${(value / MAX_SCORE) * 100}%`;
    lane.appendChild(tick);

    const valueLabel = document.createElement("span");
    valueLabel.className = "score-track__value";
    valueLabel.textContent = String(value);
    valueLabel.style.bottom = `${(value / MAX_SCORE) * 100}%`;
    lane.appendChild(valueLabel);
  }

  const grouped = new Map();
  for (const player of state.session.players) {
    const score = clamp(player.score, 0, MAX_SCORE);
    const bucket = grouped.get(score) || [];
    bucket.push(player);
    grouped.set(score, bucket);
  }

  grouped.forEach((players, score) => {
    players.forEach((player, index) => {
      const marker = document.createElement("div");
      marker.className = "score-marker";
      marker.textContent = seatTokenLabel(player.seat);
      marker.style.background = seatColor(player.seat);
      marker.style.left = `calc(50% + ${(index - (players.length - 1) / 2) * 18}px)`;
      marker.style.bottom = `calc(${(score / MAX_SCORE) * 100}% - 11px)`;
      lane.appendChild(marker);
    });
  });

  track.append(label, lane);
  return track;
}

function combatStrength(player) {
  return player.combat_swords + player.troops.conflict * 2;
}

function createCombatTrack() {
  const track = document.createElement("section");
  track.className = "board-track combat-track";

  const label = document.createElement("h3");
  label.className = "combat-track__label";
  label.textContent = "Combat";

  const grid = document.createElement("div");
  grid.className = "combat-grid";

  for (let value = 1; value <= MAX_COMBAT; value += 1) {
    const cell = document.createElement("div");
    cell.className = "combat-cell";
    const number = document.createElement("span");
    number.className = "combat-cell__value";
    number.textContent = String(value);
    cell.appendChild(number);
    grid.appendChild(cell);
  }

  const grouped = new Map();
  for (const player of state.session.players) {
    const strength = clamp(combatStrength(player), 0, MAX_COMBAT);
    const bucket = grouped.get(strength) || [];
    bucket.push(player);
    grouped.set(strength, bucket);
  }

  grouped.forEach((players, strength) => {
    players.forEach((player, index) => {
      const marker = document.createElement("div");
      marker.className = "combat-marker";
      marker.textContent = seatTokenLabel(player.seat);
      marker.style.background = seatColor(player.seat);

      if (strength === 0) {
        marker.style.left = `${5 + index * 2}%`;
        marker.style.top = "50%";
      } else {
        const row = strength > 10 ? 1 : 0;
        const column = (strength - 1) % 10;
        marker.style.left = `${3 + ((column + 0.5) / 10) * 94}%`;
        marker.style.top = row === 0 ? `${36 - index * 6}%` : `${76 - index * 6}%`;
      }
      track.appendChild(marker);
    });
  });

  track.append(label, grid);
  return track;
}

function activePhaseStep() {
  switch (state.session.status.phase_label) {
    case "Setup":
      return "setup";
    case "Player Turns":
      return "turns";
    case "Combat Intrigue":
      return "combat";
    case "Reveal Turn":
      return "makers";
    case "Terminal":
      return "recall";
    default:
      return null;
  }
}

function createPhaseLegend() {
  const legend = document.createElement("section");
  legend.className = "board-legend";
  const active = activePhaseStep();

  PHASE_TRACK.forEach((step) => {
    const row = document.createElement("div");
    row.className = "legend-row";
    if (step.id === active) {
      row.classList.add("is-active");
    }

    const icon = document.createElement("span");
    icon.className = "legend-icon";

    const label = document.createElement("span");
    label.textContent = step.label;

    row.append(icon, label);
    legend.appendChild(row);
  });

  return legend;
}

function renderBoard() {
  elements.boardGroups.replaceChildren();
  const spaceStateByName = new Map(
      state.session.board.spaces.map((space) => [space.name, space]),
  );

  FACTION_LAYOUT.forEach((layout) => {
    elements.boardGroups.appendChild(createFactionZone(layout, spaceStateByName));
  });

  elements.boardGroups.appendChild(
      createRegion("Landsraad Council", "board-region--landsraad", LANDSRAAD_SPACES, spaceStateByName),
  );
  elements.boardGroups.appendChild(
      createRegion("CHOAM", "board-region--choam", CHOAM_SPACES, spaceStateByName),
  );

  CENTRAL_SPACES.forEach((spaceName) => {
    elements.boardGroups.appendChild(createBoardSpace(spaceStateByName.get(spaceName)));
  });

  elements.boardGroups.appendChild(createScoreTrack());
  elements.boardGroups.appendChild(createCombatTrack());
  elements.boardGroups.appendChild(createPhaseLegend());
}

function renderPlayers() {
  elements.playerPanels.replaceChildren();
  for (const player of state.session.players) {
    const panel = document.createElement("article");
    panel.className = "player-panel";
    if (player.seat === state.session.session.human_seat) {
      panel.classList.add("is-human");
    }

    const header = document.createElement("div");
    header.className = "player-header";
    const titleWrap = document.createElement("div");
    const title = document.createElement("h3");
    title.className = "player-title";
    title.textContent = playerLabel(player);
    const controller = document.createElement("p");
    controller.className = "surface-copy";
    controller.textContent = player.controller;
    titleWrap.append(title, controller);
    const score = document.createElement("span");
    score.className = "pill";
    score.textContent = `Score ${player.score}`;
    header.append(titleWrap, score);

    const resources = document.createElement("div");
    resources.className = "resource-row";
    ["solari", "spice", "water"].forEach((resource) => {
      const chip = document.createElement("span");
      chip.className = "resource-chip";
      chip.textContent = `${resource[0].toUpperCase()}${resource.slice(1)} ${player[resource]}`;
      resources.appendChild(chip);
    });

    const troops = document.createElement("div");
    troops.className = "resource-row";
    [
      `Agents ${player.agents_used}/${player.agents_total}`,
      `Garrison ${player.troops.garrison}`,
      `Conflict ${player.troops.conflict}`,
      `Swords ${player.combat_swords}`,
    ].forEach((label) => {
      const chip = document.createElement("span");
      chip.className = "resource-chip";
      chip.textContent = label;
      troops.appendChild(chip);
    });

    const influence = document.createElement("div");
    influence.className = "tag-row";
    player.influence.forEach((entry) => {
      const chip = document.createElement("span");
      chip.className = "tag";
      chip.textContent = `${entry.faction}: ${entry.value}`;
      influence.appendChild(chip);
    });

    const controls = document.createElement("p");
    controls.className = "surface-copy";
    controls.textContent = `Controls: ${player.controls.length ? player.controls.join(", ") : "None"}`;

    const cards = document.createElement("p");
    cards.className = "surface-copy";
    cards.textContent = `Hand ${player.hand_count} · Intrigue ${player.intrigue_count} · Deck ${player.deck_count} · Discard ${player.discard_count}`;

    panel.append(header, resources, troops, influence, controls, cards);
    elements.playerPanels.appendChild(panel);
  }
}

function renderHand() {
  elements.handCards.replaceChildren();
  elements.intrigueCards.replaceChildren();

  const human = state.session.players.find(
      (player) => player.seat === state.session.session.human_seat,
  );
  const privateZones = human?.private || { hand: [], intrigue: [] };
  const playAgentActions = legalPlayAgentActions();
  elements.handHelp.textContent = isHumanTurn()
    ? "Select a card, then click a highlighted board space. If a space supports multiple legal uses, a chooser will appear."
    : "AI turns resolve automatically until the game returns to you.";

  privateZones.hand.forEach((card, handIndex) => {
    const legal = playAgentActions.some((action) => action.hand_index === handIndex);
    const element = createCard(card, {
      legal,
      selected: state.selectedHandIndex === handIndex,
      onClick: legal
        ? () => {
            state.selectedHandIndex = state.selectedHandIndex === handIndex ? null : handIndex;
            renderSession();
          }
        : null,
    });
    elements.handCards.appendChild(element);
  });

  privateZones.intrigue.forEach((card, intrigueIndex) => {
    const action = legalActionFor(
        (candidate) => candidate.kind === "play_intrigue" && candidate.intrigue_index === intrigueIndex,
    )[0];
    const element = createCard(card, {
      legal: Boolean(action),
      tag: action ? "Playable" : null,
      onClick: action ? () => submitAction(action.id) : null,
    });
    elements.intrigueCards.appendChild(element);
  });
}

function groupActions(actions) {
  const grouped = new Map();
  for (const action of actions) {
    const group = grouped.get(action.choice_group) || [];
    group.push(action);
    grouped.set(action.choice_group, group);
  }
  return grouped;
}

function renderActionRail() {
  elements.simpleActions.replaceChildren();
  elements.pendingActions.replaceChildren();
  elements.fallbackActions.replaceChildren();

  const simple = legalActionFor((action) =>
    action.kind === "simple_button" ||
    action.kind === "combat_deploy" ||
    action.kind === "sell_melange",
  );
  const primaryKinds = new Set([
    "play_agent",
    "buy_row",
    "buy_reserve",
    "play_intrigue",
    "simple_button",
    "combat_deploy",
    "sell_melange",
  ]);
  const pending = legalActionFor((action) => !primaryKinds.has(action.kind));

  const simpleTitle = document.createElement("h3");
  simpleTitle.textContent = "Direct Actions";
  elements.simpleActions.appendChild(simpleTitle);
  if (!simple.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "No direct actions available.";
    elements.simpleActions.appendChild(empty);
  } else {
    for (const action of simple) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "action-button";
      button.textContent = actionDisplayLabel(action);
      button.addEventListener("click", () => submitAction(action.id));
      elements.simpleActions.appendChild(button);
    }
  }

  const pendingTitle = document.createElement("h3");
  pendingTitle.textContent = "Pending Choices";
  elements.pendingActions.appendChild(pendingTitle);
  const groupedPending = groupActions(pending);
  if (!groupedPending.size) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "No pending modal choices.";
    elements.pendingActions.appendChild(empty);
  } else {
    groupedPending.forEach((actions, label) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "action-button";
      button.textContent = `${label} · ${actions.length} option${actions.length > 1 ? "s" : ""}`;
      button.addEventListener("click", () => setChoiceOverlay(label, actions));
      elements.pendingActions.appendChild(button);
    });
  }

  const fallbackTitle = document.createElement("h3");
  fallbackTitle.textContent = "Fallback Legal Actions";
  elements.fallbackActions.appendChild(fallbackTitle);
  const fallbackList = state.session.legal_actions || [];
  if (!fallbackList.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = state.session.status.terminal
      ? "Game is complete."
      : "Waiting for AI or setup resolution.";
    elements.fallbackActions.appendChild(empty);
  } else {
    for (const action of fallbackList) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "action-button";
      button.textContent = actionDisplayLabel(action);
      button.addEventListener("click", () => submitAction(action.id));
      elements.fallbackActions.appendChild(button);
    }
  }

  const combatDeploy = simple.filter((action) => action.kind === "combat_deploy");
  if (
    combatDeploy.length &&
    state.session.status.pending_decision_label === "Combat Deploy" &&
    elements.choiceOverlay.classList.contains("is-hidden")
  ) {
    setChoiceOverlay("Deploy troops to the conflict", combatDeploy);
  }
}

function renderMoveLog() {
  elements.moveLog.replaceChildren();
  const log = state.session.move_log || [];
  if (!log.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "No actions yet.";
    elements.moveLog.appendChild(empty);
    return;
  }

  [...log].reverse().forEach((entry) => {
    const node = document.createElement("article");
    node.className = "log-entry";

    const actor = document.createElement("strong");
    actor.textContent = entry.actor;
    const action = document.createElement("div");
    action.textContent = entry.action_label;
    const meta = document.createElement("div");
    meta.className = "surface-copy";
    meta.textContent = `Round ${entry.round} · Phase ${entry.phase}`;

    node.append(actor, action, meta);
    elements.moveLog.appendChild(node);
  });
}

function renderSession() {
  if (!state.session) return;
  syncPlayingChrome();
  renderStatus();
  renderConflict();
  renderImperiumRow();
  renderBoard();
  renderPlayers();
  renderHand();
  renderActionRail();
  renderMoveLog();

  if (state.session.status.terminal) {
    const returns = state.session.status.returns.map((value, index) => `P${index}: ${value}`).join(" · ");
    setStatus(`Game complete. Returns ${returns}`);
  }
}

async function initialize() {
  try {
    state.catalog = await fetchJson("/api/catalog");
    renderSetup();
    syncPlayingChrome();

    elements.setupForm.addEventListener("submit", startMatch);
    elements.humanSeat.addEventListener("change", updateSeatSelectors);
    elements.resetButton.addEventListener("click", resetMatch);
    elements.matchResetButton.addEventListener("click", resetMatch);
    elements.closeChoice.addEventListener("click", closeChoiceOverlay);
    elements.choiceOverlay.addEventListener("click", (event) => {
      if (event.target === elements.choiceOverlay) {
        closeChoiceOverlay();
      }
    });
  } catch (error) {
    setStatus(error.message, true);
  }
}

initialize();
