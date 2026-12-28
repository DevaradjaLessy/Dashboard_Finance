/* Onglet « Investir » : simuler une somme placée sur un actif du catalogue.
 *
 * Ce que fait cette page : pour une somme et un actif choisis, elle montre où cette somme s'est retrouvée
 * quatre fois sur cinq par le passé, à chaque échéance, frais déduits, et dit si la somme est cohérente avec
 * le capital indiqué. Tout est calculé ici, dans le navigateur, à partir des fiches du catalogue : aucun
 * modèle ne calcule quoi que ce soit, et aucun chiffre unique de gain n'est avancé (l'outil n'a aucun signal
 * validé sur le sens du cours). Le capital saisi reste dans ce navigateur ; il n'est jamais publié.
 *
 * Réutilise les fonctions de la page (graphiques, mise en forme). Les règles de taille viennent des réglages
 * de l'outil, publiés avec les données (data.rules), pour qu'il n'y ait qu'une seule règle partout.
 */
(() => {
  "use strict";
  const DEFAULT_RULES = { max_position_pct: 20, risk_per_trade_pct: 1, round_trip_cost_pct: 0.2 };
  const MAX_LINES = 5, KEY = "tb.investir";
  const saved = (() => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; } })();
  const state = { lines: Array.isArray(saved.lines) ? saved.lines.filter(l => l && typeof l.ticker === "string").slice(0, MAX_LINES) : [],
                  capital: typeof saved.capital === "number" ? saved.capital : null, fee: typeof saved.fee === "number" ? saved.fee : 1 };
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch { /* sans mémoire, la page fonctionne quand même */ } };
  const sheets = new Map();   // fiches du catalogue déjà chargées, par symbole
  const euros = (value, digits = 0) => (typeof value === "number" && isFinite(value) ? value.toLocaleString("fr-FR", { minimumFractionDigits: digits, maximumFractionDigits: digits }) + " €" : "—");
  const share = value => (typeof value === "number" && isFinite(value) ? value.toLocaleString("fr-FR", { maximumFractionDigits: value < 10 ? 1 : 0 }) + " %" : "—");
  const rules = () => ({ ...DEFAULT_RULES, ...((typeof data !== "undefined" && data && data.rules) || {}) });
  const baseCurrency = () => (typeof data !== "undefined" && data && data.base_currency) || "EUR";

  /* Le calcul, sans affichage : c'est lui qui est contrôlé par les essais.
     Renvoie les frais, la fourchette de la somme à chaque échéance (frais déduits), et le jugement de la somme. */
  function compute(sheet, amount, capital, fee, r) {
    r = { ...DEFAULT_RULES, ...(r || {}) };
    const costs = 2 * (fee || 0) + amount * r.round_trip_cost_pct / 100, feeShare = amount > 0 ? costs / amount * 100 : 0;
    const horizons = (sheet.ranges || []).filter(x => typeof x.low_pct === "number" && typeof x.high_pct === "number").map(x => ({
      horizon: x.horizon, days: x.calendar_days, low: amount * (1 + x.low_pct / 100) - costs, high: amount * (1 + x.high_pct / 100) - costs,
      low_pct: x.low_pct, high_pct: x.high_pct, loss10: x.prob_loss_10_pct, up: x.base_rate_up_pct, calibrated: x.calibrated !== false, floored: !!x.floored }));
    const month = horizons.find(h => h.horizon === "1 mois") || null;
    const badMonth = month ? amount * Math.max(-month.low_pct, 0) / 100 : null;   // perte d'un mauvais mois (une fois sur dix, c'est pire)
    const reasons = []; let level = 0;                                             // 0 : cohérente, 1 : élevée, 2 : excessive
    const judge = (rank, text) => { level = Math.max(level, rank); reasons.push({ rank, text }); };
    if (amount > 0) {
      if (feeShare > 2) judge(2, `Les frais (${euros(costs, 2)}) représentent ${share(feeShare)} de la somme : elle est trop petite pour cet aller-retour.`);
      else if (feeShare > 1) judge(1, `Les frais (${euros(costs, 2)}) représentent ${share(feeShare)} de la somme : c'est beaucoup.`);
      else judge(0, `Les frais (${euros(costs, 2)}) représentent ${share(feeShare)} de la somme.`);
    }
    let maxAmount = null, capitalShare = null, badMonthShare = null;
    if (capital > 0 && amount > 0) {
      capitalShare = amount / capital * 100;
      if (capitalShare > r.max_position_pct) judge(2, `Cette somme pèse ${share(capitalShare)} de votre capital, au-delà du plafond de ${share(r.max_position_pct)} par actif.`);
      else if (capitalShare > r.max_position_pct / 2) judge(1, `Cette somme pèse ${share(capitalShare)} de votre capital : c'est une position importante (plafond : ${share(r.max_position_pct)}).`);
      else judge(0, `Cette somme pèse ${share(capitalShare)} de votre capital (plafond : ${share(r.max_position_pct)} par actif).`);
      maxAmount = capital * r.max_position_pct / 100;
      if (badMonth !== null) {
        badMonthShare = badMonth / capital * 100;
        if (badMonthShare > 2 * r.risk_per_trade_pct) judge(2, `Un mauvais mois coûterait environ ${euros(badMonth)}, soit ${share(badMonthShare)} de votre capital : plus du double de la règle (${share(r.risk_per_trade_pct)}).`);
        else if (badMonthShare > r.risk_per_trade_pct) judge(1, `Un mauvais mois coûterait environ ${euros(badMonth)}, soit ${share(badMonthShare)} de votre capital, au-dessus de la règle de ${share(r.risk_per_trade_pct)}.`);
        else judge(0, `Un mauvais mois coûterait environ ${euros(badMonth)}, soit ${share(badMonthShare)} de votre capital (règle : ${share(r.risk_per_trade_pct)} au plus).`);
        if (month.low_pct < 0) maxAmount = Math.min(maxAmount, capital * r.risk_per_trade_pct / 100 / (-month.low_pct / 100));
      }
      maxAmount = Math.floor(maxAmount / 10) * 10;
    }
    return { amount, costs, feeShare, horizons, month, badMonth, capitalShare, badMonthShare, maxAmount, level, reasons, judged: capital > 0 && amount > 0 };
  }

  async function sheetOf(ticker) {
    if (sheets.has(ticker)) return sheets.get(ticker);
    const response = await fetch("assets/" + safeName(ticker) + ".json?ts=" + Date.now(), { cache: "no-store" });
    if (!response.ok) throw new Error("HTTP " + response.status);
    const sheet = await response.json(); sheets.set(ticker, sheet); return sheet;
  }
  // Le cours le plus récent connu de la page pour cet actif : celui des actifs suivis s'il est plus frais, sinon celui du catalogue.
  function latest(sheet) {
    const q = typeof quotes !== "undefined" && quotes.get(sheet.ticker);
    if (q && typeof q.price === "number" && String(q.time || "").slice(0, 10) >= String(sheet.date || "")) return { price: q.price, when: "cours de " + hour(q.time) };
    return { price: sheet.price, when: "cours du " + dayLabel(sheet.date) };
  }

  const VERDICTS = [["good", "✓", "Somme cohérente"], ["warning", "▲", "Somme élevée"], ["critical", "✕", "Somme excessive"]];
  function lineCard(line, sheet) {
    const card = el("article", "card invest-line"), now = latest(sheet), r = rules();
    const head = el("div", "card-head"), left = el("div"), right = el("div", "invest-amount");
    left.append(el("h3", "", sheet.name || sheet.ticker), el("span", "chip", sheet.ticker), el("div", "note", num(now.price) + " " + (sheet.currency || "") + " · " + now.when));
    const amount = el("input"); amount.type = "number"; amount.min = "0"; amount.step = "any"; amount.value = String(line.amount); amount.setAttribute("aria-label", "Somme à investir sur " + sheet.ticker + ", en euros"); amount.dataset.ticker = sheet.ticker;
    const remove = el("button", "btn ghost", "Retirer"); remove.type = "button";
    remove.addEventListener("click", () => { state.lines = state.lines.filter(l => l !== line); save(); render(); });
    amount.addEventListener("change", () => { const v = parseFloat(amount.value); if (isFinite(v) && v > 0) { line.amount = Math.round(v * 100) / 100; save(); render(); } else amount.value = String(line.amount); });
    right.append(amount, el("span", "", "€"), remove); head.append(left, right); card.append(head);

    const result = compute(sheet, line.amount, state.capital, state.fee, r);
    // Jugement de la somme : des règles fixes, appliquées par le code.
    const verdict = el("div", "invest-verdict");
    if (result.judged) {
      const v = VERDICTS[result.level];
      verdict.append(badge(v[0], v[1], v[2]));
      if (result.maxAmount !== null && result.maxAmount > 0 && result.level > 0 && line.amount > result.maxAmount)
        verdict.append(el("span", "note", "D'après ces règles, la somme maximale serait d'environ " + euros(result.maxAmount) + "."));
    } else verdict.append(badge("", "●", "Somme non jugée"), el("span", "note", "Indiquez votre capital ci-dessus pour savoir si cette somme est cohérente."));
    card.append(verdict);
    const why = el("ul", "plain invest-why");
    result.reasons.forEach(reason => { const li = el("li"), mark = el("span", "check " + (reason.rank === 0 ? "ok" : reason.rank === 1 ? "half" : "ko"), reason.rank === 0 ? "✓" : reason.rank === 1 ? "▲" : "✕");
      mark.setAttribute("aria-hidden", "true"); li.append(mark, el("span", "", reason.text)); why.append(li); });
    card.append(why);

    // Où la somme s'est retrouvée, quatre fois sur cinq, à chaque échéance.
    if (result.horizons.length) {
      const wrap = el("div", "scroll"), table = el("table", "mini"), top = el("tr");
      ["Échéance", "Votre somme, 4 fois sur 5", "Soit", "Perte de plus de 10 %", "En hausse par le passé"].forEach((t, i) => top.append(el("th", i ? "n" : "", t)));
      table.append(top);
      result.horizons.forEach(h => { const tr = el("tr");
        tr.append(el("td", "", h.horizon + (h.calibrated ? "" : " *")), el("td", "n", "de " + euros(h.low) + " à " + euros(h.high)),
                  el("td", "n", signed((h.low / line.amount - 1) * 100, 1) + " % / " + signed((h.high / line.amount - 1) * 100, 1) + " %"),
                  el("td", "n", typeof h.loss10 !== "number" ? "—" : h.loss10 < 1 ? "moins d'1 fois sur 100" : "≈ " + num(h.loss10, 0) + " fois sur 100"), el("td", "n", typeof h.up === "number" ? num(h.up, 0) + " fois sur 100" : "—"));
        table.append(tr); });
      wrap.append(table); card.append(el("div", "chart-title"), wrap);
      card.querySelector(".chart-title").append(el("b", "", "Ce que la somme est devenue par le passé"), el("span", "", "frais de " + euros(result.costs, 2) + " déduits"));
      if (result.horizons.some(h => !h.calibrated)) card.append(el("p", "note", "* Peu d'historique à cette échéance : bornes surtout tirées d'une référence multi-actifs."));
    } else card.append(callout("Pas de fourchette pour cet actif", "Son historique est trop court pour calculer où une somme se retrouverait. Aucun chiffre n'est avancé.", "warn"));

    // Graphiques : le cours de l'actif, et l'éventail de la somme en euros.
    const grid = el("div", "asset-grid"), chartBox = el("div"), coneBox = el("div");
    let history = sheet.history || [], dates = sheet.dates || [];
    if (sheet.date && dates.length && sheet.date > dates[dates.length - 1] && typeof sheet.price === "number") { history = history.concat([sheet.price]); dates = dates.concat([sheet.date]); }
    chartBox.append(el("div", "chart-title"), priceChart({ ticker: sheet.ticker, history, history_dates: dates, currency: sheet.currency, ranges: sheet.ranges || [], price: now.price }));
    chartBox.firstChild.append(el("b", "", "Cours de l'actif"), el("span", "", sheet.currency || ""));
    grid.append(chartBox);
    if (result.horizons.length && sheet.price > 0) {
      const k = line.amount / sheet.price;
      const scaled = { ticker: sheet.ticker + ":somme", currency: "€", price: line.amount, history: (sheet.history || []).map(v => (typeof v === "number" ? v * k : v)),
                       ranges: result.horizons.map(h => ({ horizon: h.horizon, calendar_days: h.days, low: h.low, high: h.high, low_pct: (h.low / line.amount - 1) * 100, high_pct: (h.high / line.amount - 1) * 100, calibrated: h.calibrated })) };
      coneBox.append(el("div", "chart-title"), responsive((width, moving) => coneChart(scaled, width, moving), false));
      coneBox.firstChild.append(el("b", "", "Votre somme, en euros"), el("span", "", "4 fois sur 5, d'ici 12 mois"));
      grid.append(coneBox);
    }
    card.append(grid);

    const notes = [];
    if (sheet.currency && sheet.currency !== baseCurrency())
      notes.push("Actif coté en " + sheet.currency + " : pour un investisseur en " + baseCurrency() + ", le résultat dépendra aussi du taux de change, qui n'est pas compté ici.");
    if (sheet.regime === "crise" || sheet.regime === "tendu") notes.push("L'actif est " + (sheet.regime === "crise" ? "très agité" : "plus agité que d'habitude") + " en ce moment : les fourchettes en tiennent compte.");
    notes.push("Ces fourchettes décrivent le passé de l'actif, rapporté à son agitation du moment. Elles ne disent pas dans quel sens le cours ira, et une fois sur cinq le résultat en sort.");
    card.append(el("p", "note", notes.join(" ")));

    const actions = el("div", "invest-actions"), open = el("button", "btn ghost", "Voir la fiche complète"), explain = el("button", "btn ghost", "Expliquer avec l'assistant");
    open.type = explain.type = "button";
    open.addEventListener("click", () => openAsset(sheet.ticker));
    explain.addEventListener("click", () => {
      if (!(window.assistantTableau && window.assistantTableau.poser)) return;
      const facts = { actif: sheet.name, symbole: sheet.ticker, devise: sheet.currency, cours: now.price, date_du_cours: sheet.date, somme_en_euros: line.amount, capital_en_euros: state.capital,
        frais_en_euros: Math.round(result.costs * 100) / 100, jugement: result.judged ? VERDICTS[result.level][2] : "non jugée (capital non indiqué)", raisons: result.reasons.map(x => x.text),
        somme_maximale_selon_les_regles: result.maxAmount, agitation: sheet.regime, volatilite_annuelle_pct: sheet.volatility_pct,
        fourchettes_frais_deduits: result.horizons.map(h => ({ echeance: h.horizon, de: Math.round(h.low), a: Math.round(h.high), perte_de_plus_de_10_pct_sur_100: h.loss10, en_hausse_par_le_passe_sur_100: h.up })) };
      window.assistantTableau.poser("Explique-moi simplement cette simulation d'investissement : ce que disent les fourchettes, le jugement de la somme, et les risques à avoir en tête.",
        "<donnees origine=\"simulation de l'onglet Investir, calculée par le code\">\n" + JSON.stringify(facts) + "\n</donnees>", "simulation " + sheet.ticker);
    });
    actions.append(open, explain); card.append(actions);
    return { card, result };
  }

  let rendering = 0;
  async function render() {
    const box = document.getElementById("invest-lines"), total = document.getElementById("invest-total"), token = ++rendering;
    if (!box) return;
    document.getElementById("invest-capital").value = state.capital === null ? "" : String(state.capital);
    document.getElementById("invest-fee").value = String(state.fee);
    if (!state.lines.length) { box.replaceChildren(el("div", "card empty", "Choisissez un actif et une somme ci-dessus : la simulation s'affichera ici.")); total.hidden = true; return; }
    const nodes = [], results = [];
    for (const line of state.lines) {
      try { const built = lineCard(line, await sheetOf(line.ticker)); nodes.push(built.card); results.push(built.result); }
      catch (error) { console.error("simulateur :", error);
        const card = el("div", "card empty", "La fiche de " + line.ticker + " n'est pas disponible pour le moment : aucune simulation n'est affichée pour cet actif.");
        const remove = el("button", "btn ghost", "Retirer"); remove.type = "button"; remove.addEventListener("click", () => { state.lines = state.lines.filter(l => l !== line); save(); render(); });
        card.append(el("div"), remove); nodes.push(card); }
    }
    if (token !== rendering) return;   // un affichage plus récent a été demandé entre-temps
    // Le champ de somme en cours de saisie garde la main : sans cela, modifier le capital puis cliquer dans une
    // somme faisait perdre le curseur, la carte étant redessinée entre-temps.
    const focused = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.ticker : null;
    box.replaceChildren(...nodes);
    if (focused) { const again = [...box.querySelectorAll(".invest-amount input")].find(i => i.dataset.ticker === focused); if (again) { again.focus(); again.select(); } }
    total.hidden = results.length < 2;
    if (results.length >= 2) {
      const sum = results.reduce((s, x) => s + x.amount, 0), month = results.every(x => x.month) ? results.reduce((s, x) => s + x.month.low, 0) : null;
      total.replaceChildren(el("b", "", "Ensemble : " + euros(sum) + " sur " + results.length + " actifs"),
        document.createTextNode(state.capital > 0 ? " — soit " + share(sum / state.capital * 100) + " de votre capital. " : ". ")
        , document.createTextNode(month !== null ? "Si tous touchaient en même temps le bas de leur fourchette à un mois, il resterait environ " + euros(month) + ". C'est un cas extrême : les actifs ne bougent pas tous ensemble, et ce calcul ne tient pas compte de ce qui les relie." : ""));
    }
  }

  function add(ticker, amount) {
    ticker = String(ticker || "").trim().toUpperCase();
    if (!ticker) return false;
    const existing = state.lines.find(l => l.ticker === ticker);
    if (existing) { if (amount > 0) existing.amount = amount; }
    else { if (state.lines.length >= MAX_LINES) return false; state.lines.push({ ticker, amount: amount > 0 ? amount : 1000 }); }
    save(); return true;
  }

  async function open(ticker) {
    const list = document.getElementById("invest-list"), pick = document.getElementById("invest-pick"), amount = document.getElementById("invest-sum"), form = document.getElementById("invest-form"), warn = document.getElementById("invest-warn");
    if (!form.dataset.ready) {
      form.dataset.ready = "1";
      form.addEventListener("submit", event => {
        event.preventDefault();
        const typed = pick.value.trim(), symbol = (typed.split(" — ")[0] || "").trim().toUpperCase(), known = catalogue && catalogue.assets.find(a => a.ticker.toUpperCase() === symbol);
        const value = parseFloat(amount.value);
        if (!known) { warn.textContent = "Choisissez un actif dans la liste proposée (tapez son nom ou son symbole)."; return; }
        if (!(value > 0)) { warn.textContent = "Indiquez la somme à investir, en euros."; return; }
        if (!add(known.ticker, Math.round(value * 100) / 100)) { warn.textContent = "Cinq actifs au plus : retirez-en un pour en ajouter un autre."; return; }
        warn.textContent = ""; pick.value = ""; render();
      });
      document.getElementById("invest-capital").addEventListener("change", event => { const v = parseFloat(event.target.value); state.capital = isFinite(v) && v > 0 ? v : null; save(); render(); });
      document.getElementById("invest-fee").addEventListener("change", event => { const v = parseFloat(event.target.value); state.fee = isFinite(v) && v >= 0 ? v : 1; save(); render(); });
    }
    if (!catalogue) await loadCatalogue();
    if (catalogue && !list.children.length) catalogue.assets.forEach(a => { const o = document.createElement("option"); o.value = a.ticker + " — " + a.name; list.append(o); });
    if (catalogue) document.getElementById("invest-sub").textContent = catalogue.assets.length + " actifs · catalogue relevé à " + hour(catalogue.generated_at);
    if (ticker) { add(ticker, 0); }
    render();
  }

  window.investir = { ouvrir: open, calculer: compute };
  // Lien direct (#investir ou #investir/SYMBOLE) : la page a affiché l'onglet avant que ce fichier soit chargé.
  const panel = document.getElementById("panel-investir");
  if (panel && !panel.hidden) { const hash = decodeURIComponent(location.hash.slice(1)); open(hash.startsWith("investir/") ? hash.slice(9) : undefined); }
})();
