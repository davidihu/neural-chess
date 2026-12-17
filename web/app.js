// Neural Chess browser UI.
// The server decides everything about the rules; this file only draws the
// state it returns and sends your clicks back as moves.

const $ = (id) => document.getElementById(id);
const FILES = "abcdefgh";

let state = null;      // last state from the server
let selected = null;   // square name of the piece you picked up, e.g. "e2"
let busy = false;      // true while waiting for the server (board locked)
let drag = null;       // {from, ghost, startX, startY, moved}

// ---------------------------------------------------------------- server calls

async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Server error ${res.status}`);
  return data;
}

function showError(err) {
  const t = $("toast");
  t.textContent = err.message || String(err);
  t.hidden = false;
  clearTimeout(showError.timer);
  showError.timer = setTimeout(() => (t.hidden = true), 4000);
}

async function act(promise) {
  try {
    state = await promise;
  } catch (err) {
    showError(err);
  }
  selected = null;
  render();
  if (state && state.ai_to_move) await aiMove();
}

async function aiMove() {
  busy = true;
  render();
  try {
    state = await api("/api/ai-move", {});
  } catch (err) {
    showError(err);
  }
  busy = false;
  render();
}

// ---------------------------------------------------------------- the board

function piecesFromFen(fen) {
  const map = {};
  const rows = fen.split(" ")[0].split("/");
  rows.forEach((row, i) => {
    let file = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) { file += Number(ch); continue; }
      map[FILES[file] + (8 - i)] = ch;
      file += 1;
    }
  });
  return map;
}

function pieceImage(ch) {
  const color = ch === ch.toUpperCase() ? "w" : "b";
  return `/static/pieces/${color}${ch.toUpperCase()}.svg`;
}

function isHumanPiece(ch) {
  if (!ch || !state) return false;
  const white = ch === ch.toUpperCase();
  return (state.human_color === "white") === white;
}

function humanCanMove() {
  return state && !busy && !state.game_over && !state.ai_to_move;
}

function buildBoard() {
  const board = $("board");
  board.innerHTML = "";
  const flipped = state && state.human_color === "black";
  for (let r = 0; r < 8; r++) {
    for (let f = 0; f < 8; f++) {
      const file = flipped ? 7 - f : f;
      const rank = flipped ? r + 1 : 8 - r;
      const name = FILES[file] + rank;
      const sq = document.createElement("div");
      sq.className = "sq " + ((file + rank) % 2 === 0 ? "light" : "dark");
      sq.dataset.square = name;
      if (r === 7) sq.insertAdjacentHTML("beforeend", `<span class="coord file">${FILES[file]}</span>`);
      if (f === 0) sq.insertAdjacentHTML("beforeend", `<span class="coord rank">${rank}</span>`);
      board.appendChild(sq);
    }
  }
  board.dataset.flipped = flipped ? "1" : "0";
}

function targetsOf(from) {
  if (!state || !from) return new Set();
  return new Set(state.legal_moves.filter((m) => m.startsWith(from)).map((m) => m.slice(2, 4)));
}

function render() {
  if (!state) return;
  const flipped = state.human_color === "black";
  if ($("board").dataset.flipped !== (flipped ? "1" : "0")) buildBoard();

  const pieces = piecesFromFen(state.fen);
  const targets = targetsOf(selected);
  const last = state.last_move;
  for (const sq of $("board").children) {
    const name = sq.dataset.square;
    const ch = pieces[name];
    const img = sq.querySelector("img");
    if (ch) {
      const src = pieceImage(ch);
      if (img) { if (!img.src.endsWith(src)) img.src = src; }
      else sq.insertAdjacentHTML("afterbegin", `<img src="${src}" alt="${ch}" draggable="false">`);
    } else if (img) {
      img.remove();
    }
    sq.classList.toggle("last", !!last && (last.slice(0, 2) === name || last.slice(2, 4) === name));
    sq.classList.toggle("sel", name === selected);
    sq.classList.toggle("check", name === state.check_square);
    sq.classList.toggle("target", targets.has(name));
    sq.classList.toggle("capture", targets.has(name) && !!ch);
    sq.classList.toggle("dragging", !!drag && drag.moved && drag.from === name);
  }

  $("thinking").hidden = !busy;
  renderStatus();
  renderStrength();
  renderCaptured();
  renderMoves();

  $("btn-undo").disabled = busy || !state.can_undo;
  $("btn-resign").disabled = busy || state.game_over;
  $("btn-new").disabled = busy;
  $("btn-save").disabled = busy;
  $("btn-load").disabled = busy;
  $("opponent").textContent =
    `vs ${state.model_label} · ${state.difficulty === "full" ? "Full" : "Casual"} · you play ${state.human_color}`;
}

function renderStatus() {
  const el = $("status");
  el.classList.toggle("over", state.game_over);
  if (state.game_over) {
    const youWon = (state.result === "1-0" && state.human_color === "white") ||
                   (state.result === "0-1" && state.human_color === "black");
    const headline = state.result === "1/2-1/2" ? "Draw" : youWon ? "You won!" : "The AI won";
    el.innerHTML = `${headline} <span class="reason">${state.reason} · ${state.result}</span>`;
  } else if (busy || state.ai_to_move) {
    el.textContent = "AI to move";
  } else {
    el.innerHTML = `Your move${state.check_square ? ' <span class="reason">You are in check</span>' : ""}`;
  }
}

function renderStrength() {
  const s = state.strength;
  $("p-white").textContent = `${Math.round(s.white)}%`;
  $("p-draw").textContent = `${Math.round(s.draw)}%`;
  $("p-black").textContent = `${Math.round(s.black)}%`;
  // Bar: white's share = white wins + half the draws.
  const whiteShare = s.white + s.draw / 2;
  $("evalbar-white").style.flexGrow = Math.max(whiteShare, 0.5);
  $("evalbar-black").style.flexGrow = Math.max(100 - whiteShare, 0.5);
  $("evalbar").classList.toggle("flipped", state.human_color === "black");
  const m = s.material;
  $("material").textContent = m === 0 ? "Material: even" : `Material: ${m > 0 ? "White" : "Black"} +${Math.abs(m)}`;
  const a = state.ai_search;
  $("search-info").textContent = a ? `AI's last move: ${a.simulations} simulations in ${a.seconds}s` : "";
}

const CAPTURE_ORDER = "pnbrq";

function renderCapturedRow(el, symbols, advantage) {
  // symbols: pieces this side has taken, e.g. ["p", "n", "p"]; sorted pawns first.
  const sorted = [...symbols].sort(
    (a, b) => CAPTURE_ORDER.indexOf(a.toLowerCase()) - CAPTURE_ORDER.indexOf(b.toLowerCase()));
  let html = "";
  sorted.forEach((ch, i) => {
    const classes = [];
    if (i > 0 && ch !== sorted[i - 1]) classes.push("gap");
    if (ch === ch.toLowerCase()) classes.push("dark");
    html += `<img class="${classes.join(" ")}" src="${pieceImage(ch)}" alt="${ch}">`;
  });
  if (advantage > 0) html += `<span class="diff">+${advantage}</span>`;
  el.innerHTML = html;
}

function renderCaptured() {
  // Bottom row: what you have taken; top row: what the AI has taken.
  const you = state.human_color;
  const ai = you === "white" ? "black" : "white";
  const whiteAhead = state.strength.material;          // material, from white's side
  const yourAdvantage = you === "white" ? whiteAhead : -whiteAhead;
  renderCapturedRow($("captured-bottom"), state.captured[you], yourAdvantage);
  renderCapturedRow($("captured-top"), state.captured[ai], -yourAdvantage);
}

function renderMoves() {
  const list = $("moves");
  const san = state.moves_san;
  let html = "";
  for (let i = 0; i < san.length; i += 2) {
    const w = `<span class="${i === san.length - 1 ? "latest" : ""}">${san[i]}</span>`;
    const b = san[i + 1] ? `<span class="${i + 1 === san.length - 1 ? "latest" : ""}">${san[i + 1]}</span>` : "";
    html += `<li>${w}${b}</li>`;
  }
  list.innerHTML = html;
  const card = list.parentElement;
  card.scrollTop = card.scrollHeight;
}

// ---------------------------------------------------------------- moving pieces

function squareAt(x, y) {
  const el = document.elementFromPoint(x, y);
  const sq = el && el.closest(".sq");
  return sq ? sq.dataset.square : null;
}

async function tryMove(from, to) {
  const candidates = state.legal_moves.filter((m) => m.startsWith(from + to));
  if (candidates.length === 0) return false;
  let uci = candidates[0];
  if (candidates.length > 1) {              // a promotion: ask which piece
    const piece = await askPromotion();
    if (!piece) { selected = null; render(); return true; }
    uci = from + to + piece;
  }
  selected = null;
  busy = true;
  render();
  let ok = true;
  try {
    state = await api("/api/move", { uci });
  } catch (err) {
    showError(err);
    ok = false;
  }
  busy = false;
  render();
  if (ok && state.ai_to_move) await aiMove();
  return true;
}

function askPromotion() {
  return new Promise((resolve) => {
    const dlg = $("dlg-promo");
    const color = state.human_color === "white" ? "w" : "b";
    const box = $("promo-choices");
    box.innerHTML = "";
    for (const p of ["q", "r", "b", "n"]) {
      const btn = document.createElement("button");
      btn.innerHTML = `<img src="/static/pieces/${color}${p.toUpperCase()}.svg" alt="${p}">`;
      btn.onclick = () => { dlg.close(); resolve(p); };
      box.appendChild(btn);
    }
    dlg.oncancel = () => resolve(null);
    dlg.showModal();
  });
}

function onPointerDown(e) {
  if (!humanCanMove() || e.button !== 0) return;
  const name = squareAt(e.clientX, e.clientY);
  if (!name) return;
  const pieces = piecesFromFen(state.fen);

  if (selected && targetsOf(selected).has(name)) {   // second click: move there
    tryMove(selected, name);
    return;
  }
  if (isHumanPiece(pieces[name])) {
    selected = name;
    const ghost = document.createElement("img");
    ghost.id = "ghost";
    ghost.src = pieceImage(pieces[name]);
    const size = $("board").clientWidth / 8;
    ghost.style.width = ghost.style.height = `${size}px`;
    ghost.style.left = `${e.clientX}px`;
    ghost.style.top = `${e.clientY}px`;
    ghost.hidden = true;
    document.body.appendChild(ghost);
    drag = { from: name, ghost, startX: e.clientX, startY: e.clientY, moved: false };
    $("board").setPointerCapture(e.pointerId);
  } else {
    selected = null;
  }
  render();
}

function onPointerMove(e) {
  if (!drag) return;
  if (!drag.moved && Math.hypot(e.clientX - drag.startX, e.clientY - drag.startY) > 4) {
    drag.moved = true;
    drag.ghost.hidden = false;
    render();
  }
  drag.ghost.style.left = `${e.clientX}px`;
  drag.ghost.style.top = `${e.clientY}px`;
}

function onPointerUp(e) {
  if (!drag) return;
  const d = drag;
  drag = null;
  d.ghost.remove();
  if (d.moved) {
    const to = squareAt(e.clientX, e.clientY);
    if (to && to !== d.from && targetsOf(d.from).has(to)) {
      tryMove(d.from, to);
      return;
    }
  }
  render();   // a click (no drag) leaves the piece selected for click-click moving
}

// ---------------------------------------------------------------- buttons & dialogs

async function openNewGame() {
  try {
    const models = await api("/api/models");
    $("sel-model").innerHTML = models
      .map((m) => `<option value="${m.file}" ${m.file === state.model ? "selected" : ""}>${m.label}</option>`)
      .join("");
  } catch (err) { showError(err); return; }
  const form = $("dlg-new").querySelector("form");
  form.difficulty.value = state.difficulty;
  $("dlg-new").showModal();
}

$("dlg-new").addEventListener("close", () => {
  if ($("dlg-new").returnValue !== "ok") return;
  const form = $("dlg-new").querySelector("form");
  act(api("/api/new", {
    color: form.color.value, difficulty: form.difficulty.value, model: form.model.value,
  }));
});

$("dlg-resign").addEventListener("close", () => {
  if ($("dlg-resign").returnValue === "ok") act(api("/api/resign", {}));
});

$("dlg-save").addEventListener("close", async () => {
  if ($("dlg-save").returnValue !== "ok") return;
  try {
    const r = await api("/api/save", { name: $("save-name").value });
    const t = $("toast");
    t.textContent = `Saved as “${r.saved}”`;
    t.style.background = "#4f7a45";
    t.hidden = false;
    setTimeout(() => { t.hidden = true; t.style.background = ""; }, 2500);
  } catch (err) { showError(err); }
});

async function openLoad() {
  let saves;
  try { saves = await api("/api/saves"); } catch (err) { showError(err); return; }
  const list = $("save-list");
  list.innerHTML = saves.length ? "" : '<li class="muted">No saved games yet.</li>';
  for (const s of saves) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.innerHTML = `<span>${s.name === "autosave" ? "Autosave (latest game)" : s.name}</span><span class="muted small">${s.saved_at}</span>`;
    btn.onclick = () => { $("dlg-load").close(); act(api("/api/load", { name: s.name })); };
    li.appendChild(btn);
    list.appendChild(li);
  }
  $("dlg-load").showModal();
}

$("btn-new").onclick = openNewGame;
$("btn-undo").onclick = () => act(api("/api/undo", {}));
$("btn-resign").onclick = () => $("dlg-resign").showModal();
$("btn-save").onclick = () => {
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  $("save-name").value = `game ${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())} ${pad(now.getHours())}-${pad(now.getMinutes())}`;
  $("dlg-save").showModal();
};
$("btn-load").onclick = openLoad;
$("load-cancel").onclick = () => $("dlg-load").close();

const boardEl = $("board");
boardEl.addEventListener("pointerdown", onPointerDown);
boardEl.addEventListener("pointermove", onPointerMove);
boardEl.addEventListener("pointerup", onPointerUp);
boardEl.addEventListener("pointercancel", onPointerUp);

// ---------------------------------------------------------------- start

(async () => {
  try {
    state = await api("/api/state");
  } catch (err) {
    showError(err);
    return;
  }
  buildBoard();
  render();
  if (state.ai_to_move) await aiMove();
})();
