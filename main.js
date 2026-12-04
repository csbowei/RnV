/* RnV project page · v2 interactions */
(function () {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const pad = (n) => String(n).padStart(2, "0");
  const IMG = "static/images/";
  const T = (n) => `${IMG}teaser/i-${String(n).padStart(3, "0")}.jpg`;
  const G = (row, key) => `${IMG}gallery/row${row}_${key}.jpg`;
  const css = (v) => getComputedStyle(document.body).getPropertyValue(v).trim();

  /* ---------- theme toggle (default dark) ---------- */
  const themeBtn = $("#themeToggle");
  themeBtn.addEventListener("click", () => {
    const toLight = document.documentElement.dataset.theme !== "light";
    if (toLight) document.documentElement.dataset.theme = "light";
    else delete document.documentElement.dataset.theme;
    const tip = toLight ? "Switch to dark theme" : "Switch to light theme";
    themeBtn.setAttribute("aria-label", tip);
    themeBtn.title = tip;
    if (window.__renderScatter) window.__renderScatter();
  });

  /* ---------- KaTeX ---------- */
  if (window.renderMathInElement) renderMathInElement(document.body, { delimiters: [{ left: "$$", right: "$$", display: true }], throwOnError: false });

  /* ---------- nav ---------- */
  const nav = $("#nav");
  const onScroll = () => nav.classList.toggle("solid", scrollY > 40);
  addEventListener("scroll", onScroll, { passive: true }); onScroll();
  const navLinks = $$(".links a");
  const spyMap = { "showcase-2k": "#showcase-2k", teaser: "#showcase-2k", abstract: "#abstract", method: "#method", results: "#results", quantitative: "#quantitative", bibtex: "#bibtex" };
  const spy = new IntersectionObserver((es) => es.forEach((e) => {
    if (e.isIntersecting) navLinks.forEach((a) => a.classList.toggle("on", a.getAttribute("href") === spyMap[e.target.id]));
  }), { rootMargin: "-45% 0px -50% 0px" });
  Object.keys(spyMap).forEach((id) => { const el = document.getElementById(id); if (el) spy.observe(el); });

  /* ---------- hero mosaic: drifting columns of RnV results behind the dark veil ---------- */
  (function () {
    const pool = [1, 3, 5, 8, 10, 12, 14, 15, 16, 17].map(T).concat([0, 1, 2, 3, 4, 5, 6, 7].map((i) => G(i, "ours")));
    const root = $("#mosaic");
    for (let c = 0; c < 7; c++) {
      const col = document.createElement("div");
      col.className = "col" + (c % 2 ? " down" : "");
      col.style.animationDuration = 80 + (c % 3) * 18 + "s";
      const imgs = Array.from({ length: 6 }, (_, k) => pool[(c * 5 + k * 3) % pool.length]);
      col.innerHTML = imgs.concat(imgs).map((src) => `<img src="${src}" alt="" loading="lazy">`).join("");
      root.appendChild(col);
    }
  })();

  /* ---------- pills helper ---------- */
  const pills = (root, cb) => $$("button", root).forEach((b) => b.addEventListener("click", () => {
    $$("button", root).forEach((x) => x.classList.toggle("on", x === b)); cb(b.dataset);
  }));

  /* ---------- comparison sliders (source on the left, result on the right) ---------- */
  $$("[data-cmp]").forEach((el) => {
    const top = $(".cmp-top", el), handle = $(".cmp-handle", el);
    let drag = false;
    el._split = 0.5;
    const set = (x) => {
      const r = el.getBoundingClientRect();
      const p = Math.max(0, Math.min(100, (x - r.left) / r.width * 100));
      el._split = p / 100;
      top.style.clipPath = `inset(0 0 0 ${p}%)`;
      handle.style.left = p + "%";
      if (el._onSplit) el._onSplit();
    };
    el.addEventListener("pointerdown", (e) => { drag = true; el.setPointerCapture(e.pointerId); set(e.clientX); });
    el.addEventListener("pointermove", (e) => drag && set(e.clientX));
    ["pointerup", "pointercancel"].forEach((t) => el.addEventListener(t, () => (drag = false)));
  });

  /* ---------- shared floating glass loupe ---------- */
  const loupe = document.createElement("div");
  loupe.className = "loupe";
  loupe.innerHTML = `<div class="loupe-layer loupe-base"></div><div class="loupe-layer loupe-top"></div><div class="loupe-split"></div><span class="loupe-tag"></span>`;
  document.body.appendChild(loupe);
  const lBase = $(".loupe-base", loupe), lTop = $(".loupe-top", loupe), lSplit = $(".loupe-split", loupe), lTag = $(".loupe-tag", loupe);
  let activeLoupe = null, lastPtr = null;
  const hideLoupe = () => { activeLoupe = null; loupe.style.display = "none"; };

  function renderLoupe() {
    if (!activeLoupe || !lastPtr) { loupe.style.display = "none"; return; }
    const { el, zoom, label, splitBase, splitOut } = activeLoupe;
    const rect = el.getBoundingClientRect();
    const { x, y } = lastPtr;
    if (x < rect.left || x > rect.right || y < rect.top || y > rect.bottom) { loupe.style.display = "none"; return; }
    const D = 208, R = D / 2;
    const rx = (x - rect.left) / rect.width, ry = (y - rect.top) / rect.height;
    const bgW = rect.width * zoom, bgH = rect.height * zoom;
    const bgPos = `${R - rx * bgW}px ${R - ry * bgH}px`;
    const bgSize = `${bgW}px ${bgH}px`;

    loupe.style.display = "block";
    loupe.style.left = x + "px";
    loupe.style.top = y + "px";

    if (splitBase && splitOut) {
      lBase.style.backgroundImage = `url("${splitBase.src}")`;
      lBase.style.backgroundSize = bgSize;
      lBase.style.backgroundPosition = bgPos;
      lTop.style.display = "block";
      lTop.style.backgroundImage = `url("${splitOut.src}")`;
      lTop.style.backgroundSize = bgSize;
      lTop.style.backgroundPosition = bgPos;
      const clipX = Math.max(0, Math.min(D, R + ((el._split ?? 0.5) - rx) * bgW));
      lTop.style.clipPath = `inset(0 0 0 ${clipX}px)`;
      const showSplit = clipX > 2 && clipX < D - 2;
      lSplit.style.display = showSplit ? "block" : "none";
      lSplit.style.left = clipX + "px";
      lTag.textContent = showSplit ? "Source | RnV · 2K" : (clipX >= D - 2 ? "Source · 2048²" : "RnV · 2048²");
    } else {
      const im = $("img", el);
      if (!im || !im.src) { loupe.style.display = "none"; return; }
      lBase.style.backgroundImage = `url("${im.src}")`;
      lBase.style.backgroundSize = bgSize;
      lBase.style.backgroundPosition = bgPos;
      lTop.style.display = "none";
      lSplit.style.display = "none";
      lTag.textContent = typeof label === "function" ? label() : label;
    }
  }

  function attachLoupe(el, opts) {
    let suppressUntilLeave = false;
    const canZoom = () => !opts.guard || opts.guard();
    el.addEventListener("pointerenter", (e) => {
      if (e.pointerType === "touch") return;
      suppressUntilLeave = false;
      if (!canZoom()) return;
      activeLoupe = { el, ...opts }; lastPtr = { x: e.clientX, y: e.clientY }; renderLoupe();
    });
    el.addEventListener("pointermove", (e) => {
      if (e.pointerType === "touch" || suppressUntilLeave) return;
      lastPtr = { x: e.clientX, y: e.clientY };
      if (!canZoom()) { if (activeLoupe && activeLoupe.el === el) hideLoupe(); return; }
      activeLoupe = { el, ...opts }; renderLoupe();
    });
    el.addEventListener("pointerdown", () => {
      if (opts.suppressOnSelect && !canZoom()) { suppressUntilLeave = true; hideLoupe(); }
    });
    el.addEventListener("pointerleave", () => {
      suppressUntilLeave = false;
      if (activeLoupe && activeLoupe.el === el) hideLoupe();
    });
  }
  addEventListener("scroll", hideLoupe, { passive: true });

  /* ---------- 2K showcase: 7 native 2048x2048 cases + dual-layer loupe ---------- */
  let openLightbox = () => {};
  (function () {
    const N = 7;
    const S2K = (i, k) => `${IMG}selected/${pad(i + 1)}/${k}.jpg`;
    const stage = $("#hdStage"), cmp = $("#hdCmp"), thumbs = $("#hdThumbs"), count = $("#hdCount");
    const srcImg = $("#hdSrc"), refImg = $("#hdRef"), baseImg = $("#hdBase"), outImg = $("#hdOut");
    const loupeBtn = $("#hdLoupeBtn"), fullBtn = $("#hdFullBtn");
    let loupeMode = false;

    attachLoupe($("#hdSrcWrap"), { zoom: 2.6, label: "Source · 2048²" });
    attachLoupe($("#hdRefWrap"), { zoom: 2.6, label: "Reference · 2048²" });
    attachLoupe(cmp, { zoom: 2.6, guard: () => loupeMode, splitBase: baseImg, splitOut: outImg });
    cmp._onSplit = () => { if (activeLoupe && activeLoupe.el === cmp && loupeMode) renderLoupe(); };

    loupeBtn.addEventListener("click", () => {
      loupeMode = !loupeMode;
      loupeBtn.classList.toggle("on", loupeMode);
      loupeBtn.setAttribute("aria-pressed", String(loupeMode));
      cmp.classList.toggle("loupe-on", loupeMode);
      if (!loupeMode && activeLoupe && activeLoupe.el === cmp) hideLoupe();
    });
    fullBtn.addEventListener("click", () => openLightbox(outImg.src, true));

    const btns = Array.from({ length: N }, (_, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.title = `2K case ${pad(i + 1)}`;
      b.setAttribute("aria-label", `2K case ${i + 1}`);
      b.innerHTML = `<img src="${S2K(i, "thumb")}" alt="2K case ${i + 1}">`;
      b.addEventListener("click", () => go(i));
      thumbs.appendChild(b);
      return b;
    });

    const loadImg = (url) => new Promise((res) => {
      const im = new Image();
      im.onload = () => (im.decode ? im.decode().catch(() => {}).finally(res) : res());
      im.onerror = res;
      im.src = url;
    });

    let cur = 0, reqId = 0;
    function preloadNeighbor(i) {
      const n = (i + 1) % N;
      ["source", "reference", "ours"].forEach((k) => { const im = new Image(); im.src = S2K(n, k); });
    }

    async function go(i, initial) {
      cur = (i + N) % N;
      btns.forEach((b, k) => b.classList.toggle("on", k === cur));
      count.innerHTML = `<b>${pad(cur + 1)}</b> / ${pad(N)} · Native 2048² · 1 NFE`;
      if (initial) { preloadNeighbor(0); return; }
      const id = ++reqId;
      const urls = [S2K(cur, "source"), S2K(cur, "reference"), S2K(cur, "ours")];
      const timer = setTimeout(() => { if (id === reqId) stage.classList.add("loading"); }, 70);
      await Promise.all(urls.map(loadImg));
      clearTimeout(timer);
      if (id !== reqId) return;
      srcImg.src = urls[0]; refImg.src = urls[1]; baseImg.src = urls[0]; outImg.src = urls[2];
      stage.classList.remove("loading");
      if (activeLoupe) renderLoupe();
      preloadNeighbor(cur);
    }

    $("#hdPrev").addEventListener("click", () => go(cur - 1));
    $("#hdNext").addEventListener("click", () => go(cur + 1));
    const sec2k = $("#showcase-2k");
    addEventListener("keydown", (e) => {
      if (e.key === "Escape" && loupeMode) { loupeBtn.click(); return; }
      if (document.activeElement === $("#tauTrack") || $("#lightbox").classList.contains("open")) return;
      const r = sec2k.getBoundingClientRect();
      if (r.bottom < 120 || r.top > innerHeight - 120) return;
      if (e.key === "ArrowLeft") go(cur - 1);
      else if (e.key === "ArrowRight") go(cur + 1);
    });
    go(0, true);
  })();

  /* ---------- style explorer: 8 sources x 8 references (64 real 1-NFE outputs) ---------- */
  (function () {
    const NS = 8, NR = 8;
    const MSRC = (i) => `${IMG}more/sources/s${pad(i + 1)}.jpg`;
    const MREF = (i) => `${IMG}more/references/r${pad(i + 1)}.jpg`;
    const MOUT = (si, ri) => `${IMG}more/results/s${pad(si + 1)}_r${pad(ri + 1)}.jpg`;
    let fi = 0, li = 0, exReq = 0;
    const facePick = $("#facePick"), lookPick = $("#lookPick");
    const base = $("#exBase"), out = $("#exOut");

    const build = (root, n, srcFn, kind, setIdx) => Array.from({ length: n }, (_, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("aria-label", `${kind} ${i + 1}`);
      b.innerHTML = `<img src="${srcFn(i)}" alt="${kind} ${i + 1}">`;
      attachLoupe(b, { zoom: 2.6, label: `${kind} ${pad(i + 1)}`, guard: () => b.classList.contains("on"), suppressOnSelect: true });
      b.addEventListener("click", () => { setIdx(i); render(); });
      root.appendChild(b);
      return b;
    });
    const sBtns = build(facePick, NS, MSRC, "Source", (i) => (fi = i));
    const rBtns = build(lookPick, NR, MREF, "Reference", (i) => (li = i));

    function render(initial) {
      sBtns.forEach((b, i) => b.classList.toggle("on", i === fi));
      rBtns.forEach((b, i) => b.classList.toggle("on", i === li));
      const sUrl = MSRC(fi), oUrl = MOUT(fi, li);
      if (initial) { base.src = sUrl; out.src = oUrl; return; }
      const id = ++exReq;
      out.style.opacity = .42;
      Promise.all([sUrl, oUrl].map((u) => new Promise((res) => { const im = new Image(); im.onload = im.onerror = res; im.src = u; }))).then(() => {
        if (id !== exReq) return;
        base.src = sUrl; out.src = oUrl; out.style.opacity = 1;
      });
    }
    render(true);
  })();

  /* ---------- tau explorer: buttons and a draggable dot, kept in sync ---------- */
  (function () {
    const STEPS = [
      ["0.9", "tau_09", "τ = 0.9 · overly strict", "Approaches the ceiling of same-person bare-faced similarity, pulling outputs back toward the source and attenuating lip and eye makeup."],
      ["0.7", "tau_07", "τ = 0.7 · default", "Balances identity anchoring and cosmetic freedom; makeup fidelity stays stably high across τ ∈ [0.5, 0.8]."],
      ["0.4", "tau_04", "τ = 0.4 · overly loose", "Lets facial geometry and expression, such as eye openness, drift toward the reference."],
    ];
    const pos = (i) => [20, 50, 80][i];
    const track = $("#tauTrack"), dot = $("#tauDot"), ticks = $("#tauTicks"), img = $("#tauImg"), pillRoot = $("#tauPills");
    STEPS.forEach(([t], i) => { const sp = document.createElement("span"); sp.textContent = t; sp.style.left = pos(i) + "%"; sp.addEventListener("click", (e) => { e.stopPropagation(); set(i); }); ticks.appendChild(sp); });
    let cur = 1;
    function set(i) {
      cur = Math.max(0, Math.min(2, i));
      const [t, file, title, desc] = STEPS[cur];
      dot.style.left = pos(cur) + "%";
      $$("span", ticks).forEach((sp, k) => sp.classList.toggle("on", k === cur));
      $$("button", pillRoot).forEach((b) => b.classList.toggle("on", +b.dataset.i === cur));
      track.setAttribute("aria-valuetext", "τ = " + t); track.setAttribute("aria-valuenow", t); track.setAttribute("aria-valuemin", "0.4"); track.setAttribute("aria-valuemax", "0.9");
      img.style.opacity = 0; setTimeout(() => { img.src = `${IMG}method/${file}.jpg`; img.style.opacity = 1; }, 120);
      $("#tauTitle").textContent = title; $("#tauDesc").textContent = desc;
    }
    $$("button", pillRoot).forEach((b) => b.addEventListener("click", () => set(+b.dataset.i)));
    const pct = (x) => { const r = track.getBoundingClientRect(); return (x - r.left) / r.width * 100; };
    const nearest = (x) => { const p = pct(x); return [0, 1, 2].reduce((b, i) => (Math.abs(pos(i) - p) < Math.abs(pos(b) - p) ? i : b), 0); };
    let drag = false;
    track.addEventListener("pointerdown", (e) => { drag = true; track.classList.add("drag"); track.setPointerCapture(e.pointerId); set(nearest(e.clientX)); });
    track.addEventListener("pointermove", (e) => { if (!drag) return; const n = nearest(e.clientX); if (n !== cur) set(n); dot.style.left = Math.max(pos(0), Math.min(pos(2), pct(e.clientX))) + "%"; });
    const end = () => { if (!drag) return; drag = false; track.classList.remove("drag"); set(cur); };
    track.addEventListener("pointerup", end); track.addEventListener("pointercancel", end);
    track.addEventListener("keydown", (e) => { if (e.key === "ArrowRight") set(cur + 1); if (e.key === "ArrowLeft") set(cur - 1); });
    set(1);
  })();

  /* ---------- benchmark comparison (all 12 baselines + RnV from supplementary_html) ---------- */
  (function () {
    const DATASETS = [["mt", "MT"], ["mtwild", "MT-Wild"], ["ladn", "LADN"], ["mf2k", "MF2K"]];
    const GROUPS = [
      ["GAN", [["elegant", "EleGANt"], ["psgan", "PSGAN"], ["csdmt", "CSD-MT"]]],
      ["Diffusion", [["shmt", "SHMT"], ["mad", "MAD"], ["stablemakeup", "StableMakeup"], ["fluxmakeup", "FLUX-Makeup"], ["fram", "FRAM"], ["magicmakeup", "MagicMakeup"], ["art", "ART"]]],
      ["Commercial", [["nanobanana", "Nano Banana Pro"], ["gptimage", "GPT-Image-2.6"]]],
      ["", [["ours", "RnV (Ours)", "1 NFE"]]],
    ];
    attachLoupe($("#bSrcWrap"), { zoom: 2.3, label: "Source" });
    attachLoupe($("#bRefWrap"), { zoom: 2.3, label: "Reference" });

    const tabs = $("#cmpTabs"), list = $("#methods"), bLabel = $("#bLabel");
    const pairs = [], mbtns = [];
    DATASETS.forEach(([id, name]) => {
      const g = document.createElement("div"); g.className = "bt-group";
      g.innerHTML = `<span>${name}</span><div></div>`;
      for (let k = 1; k <= 2; k++) {
        const base = `${IMG}sota/${id}/${pad(k)}/`, idx = pairs.length;
        const b = document.createElement("button");
        b.type = "button";
        b.title = `${name} · pair ${k}`;
        b.setAttribute("aria-label", `${name} pair ${k}`);
        b.innerHTML = `<img src="${base}source.jpg" alt="${name} pair ${k}">`;
        b.addEventListener("click", () => { row = idx; renderBench(); });
        $("div", g).appendChild(b);
        pairs.push({ base, btn: b });
      }
      tabs.appendChild(g);
    });

    GROUPS.forEach(([grp, items]) => {
      if (grp) { const h = document.createElement("div"); h.className = "m-grp"; h.textContent = grp; list.appendChild(h); }
      items.forEach(([key, name, badge]) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "m-row" + (key === "ours" ? " ours" : "");
        b.innerHTML = `<img alt="${name}"><span>${name}</span>${badge ? `<small>${badge}</small>` : ""}`;
        b.addEventListener("click", () => { method = key; renderBench(); });
        list.appendChild(b);
        mbtns.push({ btn: b, img: $("img", b), key, name });
      });
    });

    let row = 0, method = "ours", loadedRow = -1;
    function renderBench() {
      const p = pairs[row];
      pairs.forEach((x, i) => x.btn.classList.toggle("on", i === row));
      if (loadedRow !== row) {
        $("#bSrc").src = p.base + "source.jpg";
        $("#bRef").src = p.base + "reference.jpg";
        $("#bBase").src = p.base + "source.jpg";
        mbtns.forEach((m) => { m.img.src = p.base + m.key + ".jpg"; });
        loadedRow = row;
        if (activeLoupe) renderLoupe();
      }
      mbtns.forEach((m) => m.btn.classList.toggle("on", m.key === method));
      const cur = mbtns.find((m) => m.key === method);
      $("#bTop").src = p.base + method + ".jpg";
      bLabel.textContent = cur.name;
      bLabel.classList.toggle("base-method", method !== "ours");
    }
    renderBench();
  })();

  /* ---------- main table (Table 1) ---------- */
  const TABLE = [
    ["GAN", "EleGANt", 6.12, 4.44, 0.9466, 0.6469, 9.40, 9.36, 37.10, 71.27, 256, 0.56],
    ["GAN", "PSGAN", 4.72, 3.41, 0.9445, 0.6381, 9.39, 9.40, 34.04, 82.20, 256, 0.16],
    ["GAN", "CSD-MT", 6.24, 5.50, 0.9498, 0.6655, 9.34, 9.09, 3.88, 65.86, 256, 0.09],
    ["Diffusion", "SHMT", 4.99, 4.11, 0.9439, 0.6360, 9.20, 9.24, 6.78, 70.75, 256, 2.84],
    ["Diffusion", "MAD", 5.20, 3.93, 0.9483, 0.6513, 8.21, 8.46, 1.53, 75.65, 256, 95.55],
    ["Diffusion", "StableMakeup", 8.08, 7.99, 0.9663, 0.7455, 7.27, 8.70, 9.45, 50.20, 512, 6.02],
    ["Diffusion", "FLUX-Makeup", 4.90, 4.91, 0.9515, 0.6576, 9.58, 9.31, 5.48, 54.26, 1024, 32.01],
    ["Diffusion", "FRAM", 7.58, 7.29, 0.9596, 0.7037, 8.81, 9.05, 5.18, 50.26, 512, 5.41],
    ["Diffusion", "MagicMakeup", 7.70, 7.17, 0.9539, 0.6754, 9.17, 9.24, 4.23, 58.08, 1024, 80.55],
    ["Diffusion", "ART", 8.71, 8.16, 0.9573, 0.6927, 9.56, 9.26, 4.05, 52.47, 512, 11.45],
    ["Commercial", "Nano Banana Pro", 8.52, 7.93, 0.9609, 0.7112, 9.04, 9.15, 18.01, 51.46, null, null],
    ["Commercial", "GPT-Image-2.6", 9.22, 8.20, 0.9625, 0.7090, 9.49, 9.30, 17.62, 53.75, null, null],
    ["Ours", "RnV (Ours)", 9.28, 8.51, 0.9620, 0.7175, 9.32, 9.14, 3.72, 47.52, 512, 0.63],
  ];

  /* ---------- scatter ---------- */
  (function () {
    const pts = TABLE.filter((r) => r[11] !== null).map((r) => ({ type: r[0], name: r[1] === "RnV (Ours)" ? "RnV" : r[1], msg: r[2], msq: r[3], fid: r[9], res: r[10], t: r[11] }));
    const W = 920, H = 400, m = { l: 56, r: 30, t: 16, b: 48 }, x0 = Math.log10(0.05), x1 = Math.log10(200);
    const X = (t) => m.l + (Math.log10(t) - x0) / (x1 - x0) * (W - m.l - m.r);
    const CFG = { msg: [4, 10, [4, 5, 6, 7, 8, 9, 10], "MSim (Gemini) ↑", false], msq: [3, 9, [3, 4, 5, 6, 7, 8, 9], "MSim (Qwen) ↑", false], fid: [45, 85, [45, 55, 65, 75, 85], "FID ↓ (axis reversed)", true] };
    const PLACE = { fid: { FRAM: "left", SHMT: "left", StableMakeup: "above" }, msq: { StableMakeup: "left" }, msg: {} };
    const R = { 256: 5.5, 512: 8, 1024: 10.5 };
    let metric = "msg";
    const el = $("#scatter");
    function render() {
      const acc = css("--acc"), grid = css("--sc-grid"), txt = css("--mute"), tx2 = css("--tx2"), bg = css("--bg");
      const ganDot = css("--gan-dot"), diffDot = css("--diff-dot");
      const [lo, hi, ticks, title, rev] = CFG[metric];
      const Y = (v) => { const f = (v - lo) / (hi - lo); return rev ? m.t + f * (H - m.t - m.b) : H - m.b - f * (H - m.t - m.b); };
      let s = `<svg viewBox="0 0 ${W} ${H}">`;
      [0.1, 1, 10, 100].forEach((t) => { s += `<line x1="${X(t)}" x2="${X(t)}" y1="${m.t}" y2="${H - m.b}" stroke="${grid}"/><text x="${X(t)}" y="${H - m.b + 20}" fill="${txt}" font-size="12" text-anchor="middle">${t} s</text>`; });
      ticks.forEach((v) => { s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="${grid}"/><text x="${m.l - 10}" y="${Y(v) + 4}" fill="${txt}" font-size="12" text-anchor="end">${v}</text>`; });
      s += `<text x="${(W + m.l - m.r) / 2}" y="${H - 6}" fill="${tx2}" font-size="12.5" text-anchor="middle">Latency per image (log scale)</text>`;
      s += `<text x="14" y="${(H - m.b + m.t) / 2}" fill="${tx2}" font-size="12.5" text-anchor="middle" transform="rotate(-90 14 ${(H - m.b + m.t) / 2})">${title}</text>`;
      pts.forEach((p) => {
        const ours = p.type === "Ours", c = ours ? acc : p.type === "GAN" ? ganDot : diffDot;
        const x = X(p.t), y = Y(p[metric]), rr = R[p.res];
        const place = PLACE[metric][p.name] || "right", off = rr + 7 + (ours ? 6 : 0);
        const lx = place === "left" ? x - off : place === "above" ? x : x + off, ly = place === "above" ? y - rr - 7 : y + 4;
        const anchor = place === "left" ? "end" : place === "above" ? "middle" : "start";
        if (ours) s += `<circle cx="${x}" cy="${y}" r="${rr + 7}" fill="none" stroke="${acc}" stroke-opacity=".4"/>`;
        s += `<circle cx="${x}" cy="${y}" r="${rr}" fill="${c}" stroke="${bg}" stroke-width="1.5"/>`;
        s += `<text x="${lx}" y="${ly}" fill="${ours ? acc : tx2}" font-size="${ours ? 14 : 12.5}" font-weight="${ours ? 600 : 400}" text-anchor="${anchor}">${p.name}</text>`;
      });
      el.innerHTML = s + "</svg>";
    }
    window.__renderScatter = render;
    pills($("#scPills"), (d) => { metric = d.m; render(); });
    render();
  })();

  /* ---------- bars ---------- */
  function bars(root, items, max, fmt) {
    if (!root.children.length) items.forEach((it) => { const d = document.createElement("div"); d.className = "hb " + (it.c || ""); d.innerHTML = `<span class="n">${it.n}</span><div class="t"><div class="f"></div></div><span class="v"></span>`; root.appendChild(d); });
    const rows = $$(".hb", root);
    requestAnimationFrame(() => items.forEach((it, i) => { $(".f", rows[i]).style.width = (it.v / max * 100) + "%"; $(".v", rows[i]).textContent = fmt(it.v); }));
  }
  const US = [["StableMakeup", [2.453, 2.109, 2.266]], ["FLUX-Makeup", [2.000, 3.594, 2.969]], ["FRAM", [2.234, 3.156, 2.563]], ["MagicMakeup", [2.859, 3.672, 3.063]], ["ART", [3.109, 3.844, 3.516]], ["Nano Banana Pro", [3.031, 3.016, 3.609], "com"], ["GPT-Image-2.6", [3.609, 3.516, 4.094], "com"], ["RnV (Ours)", [3.906, 3.547, 3.531], "ours"]];
  const us = $("#userStudy");
  const renderUS = (k) => bars(us, US.map(([n, v, c]) => ({ n, v: v[k], c })), 5, (v) => v.toFixed(3));
  if ($("#usPills")) pills($("#usPills"), (d) => renderUS(+d.k));

  /* ---------- reveal ---------- */
  const pending = new Map();
  if (us) pending.set(us.closest(".panel"), () => renderUS(0));
  const io = new IntersectionObserver((es) => es.forEach((e) => {
    if (!e.isIntersecting) return;
    e.target.classList.add("in");
    if (pending.has(e.target)) { pending.get(e.target)(); pending.delete(e.target); }
    io.unobserve(e.target);
  }), { threshold: 0.12 });
  $$(".rv").forEach((el) => io.observe(el));

  /* ---------- lightbox ---------- */
  const lb = $("#lightbox");
  const open = (src, isPhoto = false) => { lb.classList.toggle("photo", isPhoto); $("img", lb).src = src; lb.classList.add("open"); };
  openLightbox = open;
  $$(".zoom").forEach((img) => img.addEventListener("click", () => open(img.src, false)));
  lb.addEventListener("click", () => lb.classList.remove("open"));
  addEventListener("keydown", (e) => { if (e.key === "Escape") lb.classList.remove("open"); });

  /* ---------- bibtex ---------- */
  $("#copyBib").addEventListener("click", async (e) => {
    try { await navigator.clipboard.writeText($("#bibText").textContent); e.target.textContent = "Copied"; } catch (_) { e.target.textContent = "Select to copy"; }
    setTimeout(() => (e.target.textContent = "Copy"), 1600);
  });
})();
