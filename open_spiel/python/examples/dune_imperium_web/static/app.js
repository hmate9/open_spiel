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
  resetButton: document.querySelector("#reset-button"),
  roundLabel: document.querySelector("#round-label"),
  phaseLabel: document.querySelector("#phase-label"),
  currentPlayerLabel: document.querySelector("#current-player-label"),
  promptLabel: document.querySelector("#prompt-label"),
  conflictCard: document.querySelector("#conflict-card"),
  imperiumRow: document.querySelector("#imperium-row"),
  reserveStrip: document.querySelector("#reserve-strip"),
  allianceStrip: document.querySelector("#alliance-strip"),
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

function setStatus(message, isError = false) {
  elements.statusMessage.textContent = message;
  elements.statusMessage.style.color = isError ? "#992c20" : "";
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
  const typeLabel = card?.type ? card.type.replaceAll("_", " ") : "unknown";
  cardElement.innerHTML = `
    <div class="card-header">
      <h3 class="feature-card-title">${card?.name || "Unknown Card"}</h3>
    </div>
    <div class="card-meta">
      <span class="pill">${typeLabel}</span>
      ${extra.tag ? `<span class="pill">${extra.tag}</span>` : ""}
    </div>
    <p class="card-copy">${card?.description || "No visible rules text."}</p>
  `;
  return cardElement;
}

function playerLabel(player) {
  const leaderName = player.leader?.name || `Seat ${player.seat}`;
  return `Seat ${player.seat} · ${leaderName}`;
}

function currentPlayerRecord() {
  if (!state.session) return null;
  return state.session.players.find(
      (player) => player.seat === state.session.status.current_player,
  ) || null;
}

function legalActionsByKind() {
  const groups = new Map();
  for (const action of state.session?.legal_actions || []) {
    const bucket = groups.get(action.kind) || [];
    bucket.push(action);
    groups.set(action.kind, bucket);
  }
  return groups;
}

function legalPlayAgentActions() {
  return (state.session?.legal_actions || []).filter((action) => action.kind === "play_agent");
}

function legalActionFor(predicate) {
  return (state.session?.legal_actions || []).filter(predicate);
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
    button.textContent = action.label;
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
    elements.gameShell.classList.remove("is-hidden");
    elements.resetButton.disabled = false;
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
    elements.conflictCard.innerHTML = "<p class='empty-state'>No active conflict.</p>";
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

function renderAlliances() {
  elements.allianceStrip.replaceChildren();
  for (const alliance of state.session.board.alliances) {
    const chip = document.createElement("span");
    chip.className = "seat-chip";
    const owner = alliance.owner >= 0 ? `Seat ${alliance.owner}` : "Open";
    chip.textContent = `${alliance.faction}: ${owner}`;
    elements.allianceStrip.appendChild(chip);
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

function renderBoard() {
  elements.boardGroups.replaceChildren();
  const spaceStateByName = new Map(
      state.session.board.spaces.map((space) => [space.name, space]),
  );
  const playAgentActions = legalPlayAgentActions();

  for (const group of state.catalog.board.groups) {
    const groupElement = document.createElement("section");
    groupElement.className = "board-group";
    groupElement.innerHTML = `
      <div class="board-group-header">
        <h3 class="group-title">${group.name}</h3>
        <span class="pill">${group.spaces.length} spaces</span>
      </div>
    `;
    const list = document.createElement("div");
    list.className = "space-list";

    group.spaces.forEach((spaceName) => {
      const space = spaceStateByName.get(spaceName);
      const button = document.createElement("button");
      button.type = "button";
      button.className = "space-button";
      const availableActions = actionsForSpace(spaceName);
      const matchingSelected = playAgentActions.filter(
          (action) => action.space === spaceName && action.hand_index === state.selectedHandIndex,
      );
      if (availableActions.length) button.classList.add("is-clickable", "is-legal");
      if (matchingSelected.length) button.classList.add("is-selected");
      button.addEventListener("click", () => handleSpaceClick(spaceName));
      const costs = [
        space.spice_cost ? `${space.spice_cost} spice` : null,
        space.water_cost ? `${space.water_cost} water` : null,
        space.solari_cost ? `${space.solari_cost} solari` : null,
        space.combat ? "combat" : null,
        space.control_space ? `control: ${space.control_space}` : null,
      ].filter(Boolean);
      const occupants = space.occupants.map((count, seat) => (
        `<span class="occupant-chip">P${seat}: ${count}</span>`
      )).join("");
      button.innerHTML = `
        <div class="space-header">
          <h4 class="space-name">${space.name}</h4>
          ${space.once_per_game ? "<span class='pill'>unique</span>" : ""}
        </div>
        <div class="tag-row">${costs.map((item) => `<span class="tag">${item}</span>`).join("")}</div>
        <div class="occupants">${occupants}</div>
      `;
      list.appendChild(button);
    });

    groupElement.appendChild(list);
    elements.boardGroups.appendChild(groupElement);
  }
}

function renderPlayers() {
  elements.playerPanels.replaceChildren();
  for (const player of state.session.players) {
    const panel = document.createElement("article");
    panel.className = "player-panel";
    if (player.seat === state.session.session.human_seat) {
      panel.classList.add("is-human");
    }
    const influence = player.influence
      .map((entry) => `<span class="tag">${entry.faction}: ${entry.value}</span>`)
      .join("");
    const controls = player.controls.length ? player.controls.join(", ") : "None";
    panel.innerHTML = `
      <div class="player-header">
        <div>
          <h3 class="player-title">${playerLabel(player)}</h3>
          <p class="surface-copy">${player.controller}</p>
        </div>
        <span class="pill">Score ${player.score}</span>
      </div>
      <div class="resource-row">
        <span class="resource-chip">Solari ${player.solari}</span>
        <span class="resource-chip">Spice ${player.spice}</span>
        <span class="resource-chip">Water ${player.water}</span>
      </div>
      <div class="resource-row">
        <span class="resource-chip">Agents ${player.agents_used}/${player.agents_total}</span>
        <span class="resource-chip">Troops ${player.troops.garrison} garrison</span>
        <span class="resource-chip">Conflict ${player.troops.conflict}</span>
      </div>
      <div class="tag-row">${influence}</div>
      <p class="surface-copy">Controls: ${controls}</p>
      <p class="surface-copy">Hand ${player.hand_count} · Intrigue ${player.intrigue_count} · Deck ${player.deck_count} · Discard ${player.discard_count}</p>
    `;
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

  const simple = legalActionFor((action) => action.kind === "simple_button" || action.kind === "combat_deploy" || action.kind === "sell_melange");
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
      button.textContent = action.label;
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
      button.textContent = action.label;
      button.addEventListener("click", () => submitAction(action.id));
      elements.fallbackActions.appendChild(button);
    }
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
    node.innerHTML = `
      <strong>${entry.actor}</strong>
      <div>${entry.action_label}</div>
      <div class="surface-copy">Round ${entry.round} · Phase ${entry.phase}</div>
    `;
    elements.moveLog.appendChild(node);
  });
}

function renderSession() {
  if (!state.session) return;
  renderStatus();
  renderConflict();
  renderImperiumRow();
  renderAlliances();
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
    elements.setupForm.addEventListener("submit", startMatch);
    elements.humanSeat.addEventListener("change", updateSeatSelectors);
    elements.resetButton.addEventListener("click", resetMatch);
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
