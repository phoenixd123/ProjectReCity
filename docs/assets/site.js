/* ==========================================================================
   Vice Recomp — site.js
   No dependencies. Handles theme, animated reveal, pipeline tabs, the recorded
   demo terminal, the built-in trophy system, trophy drawer, toasts, confetti
   and the star field. All game-free: every fixture is a hand-built byte string.
   ========================================================================== */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const store = {
    get(key) {
      try { return localStorage.getItem(key); } catch (e) { return null; }
    },
    set(key, value) {
      try { localStorage.setItem(key, value); } catch (e) { /* private mode */ }
    },
  };

  /* Motion preference: Auto follows the system, On/Off is an explicit user choice. */
  const MOTION_KEY = "vice-recomp-motion";
  const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  const motionBtn = $("#motion-btn");
  let motionPref = (() => {
    const saved = store.get(MOTION_KEY);
    return saved === "on" || saved === "off" ? saved : "auto";
  })();

  function prefersReduced() {
    return document.documentElement.classList.contains("reduce-motion");
  }

  function syncMotionClass() {
    const reduced = motionPref === "on" ? false : motionPref === "off" ? true : motionQuery.matches;
    document.documentElement.classList.toggle("reduce-motion", reduced);
    if (motionBtn) {
      motionBtn.setAttribute("aria-label", reduced ? "Turn animations on" : "Turn animations off");
      motionBtn.setAttribute("aria-pressed", String(!reduced));
      motionBtn.title = reduced ? "Animations are paused — click to turn them on" : "Animations are on — click to turn them off";
    }
  }

  syncMotionClass();

  if (motionQuery.addEventListener) {
    motionQuery.addEventListener("change", () => {
      if (motionPref !== "auto") return;
      syncMotionClass();
      document.dispatchEvent(new CustomEvent("motionchange"));
    });
  }

  if (motionBtn) {
    motionBtn.addEventListener("click", () => {
      const turningOn = prefersReduced();
      motionPref = turningOn ? "on" : "off";
      store.set(MOTION_KEY, motionPref);
      syncMotionClass();
      document.dispatchEvent(new CustomEvent("motionchange"));
      infoToast(turningOn ? "Animations on" : "Animations off", turningOn ? "wave" : "spark");
    });
  }

  const icon = (name, cls = "icon") =>
    `<svg class="${cls}" aria-hidden="true"><use href="#i-${name}"/></svg>`;

  /* ------------------------------------------------------------------------
     Achievements data
     ------------------------------------------------------------------------ */

  const ACHIEVEMENTS = [
    { id: "boot", name: "Boot Sequence", icon: "spark", xp: 50,
      desc: "Power up Vice Recomp for the first time.", hint: "Just arrive." },
    { id: "explorer", name: "Coast Explorer", icon: "compass", xp: 100,
      desc: "Scroll through every district of the page.", hint: "Visit every section." },
    { id: "architect", name: "Pipeline Architect", icon: "layers", xp: 100,
      desc: "Inspect all four stages of the recompiler pipeline.", hint: "Open each stage under “From Xbox bytes to arm64”." },
    { id: "runner", name: "Terminal Runner", icon: "terminal", xp: 100,
      desc: "Run a recorded recompilation sample in the demo.", hint: "Press “Run sample”." },
    { id: "sunset", name: "Sunset Chaser", icon: "sun", xp: 75,
      desc: "Switch the page between Night Drive and Dayglow.", hint: "Use the sun/moon button in the header." },
    { id: "courier", name: "Code Courier", icon: "copy", xp: 75,
      desc: "Copy the CLI commands to your clipboard.", hint: "Press “Copy commands”." },
    { id: "collector", name: "Trophy Collector", icon: "trophy", xp: 50,
      desc: "Open the trophy drawer for the first time.", hint: "Click the trophy counter in the header." },
    { id: "faq", name: "Lore Keeper", icon: "book", xp: 75,
      desc: "Open every question in the FAQ.", hint: "Expand all six answers." },
    { id: "star", name: "Open Source", icon: "star", xp: 50,
      desc: "Follow a link to the Project ReCity repository.", hint: "Click a GitHub link." },
    { id: "legend", name: "Vice Legend", icon: "crown", xp: 200,
      desc: "Unlock every other trophy on the page.", hint: "Complete the whole set." },
  ];

  const RANKS = [
    { min: 0, name: "Coast Cadet", desc: "Fresh off the highway. The grid is warming up." },
    { min: 150, name: "Sunset Driver", desc: "You know your way around the coast." },
    { min: 400, name: "Neon Navigator", desc: "Reading the pipeline like a local." },
    { min: 700, name: "Vice Legend", desc: "Every trophy claimed. The city glows for you." },
  ];

  const TOTAL_XP = ACHIEVEMENTS.reduce((sum, a) => sum + a.xp, 0);
  const STORE_KEY = "vice-recomp-achievements-v1";
  const THEME_KEY = "vice-recomp-theme";

  let unlocked = new Set();
  try {
    const saved = JSON.parse(store.get(STORE_KEY) || "[]");
    if (Array.isArray(saved)) {
      const ids = new Set(ACHIEVEMENTS.map((a) => a.id));
      saved.forEach((id) => { if (ids.has(id)) unlocked.add(id); });
    }
  } catch (e) { unlocked = new Set(); }

  const persist = () => store.set(STORE_KEY, JSON.stringify(Array.from(unlocked)));

  function xpTotal() {
    return ACHIEVEMENTS.reduce((sum, a) => sum + (unlocked.has(a.id) ? a.xp : 0), 0);
  }

  function rankFor(xp) {
    let index = 0;
    RANKS.forEach((rank, i) => { if (xp >= rank.min) index = i; });
    return { rank: RANKS[index], next: RANKS[index + 1] || null };
  }

  /* ------------------------------------------------------------------------
     Confetti
     ------------------------------------------------------------------------ */

  const confettiCanvas = $("#confetti");
  const confettiCtx = confettiCanvas ? confettiCanvas.getContext("2d") : null;
  const CONFETTI_COLORS = ["#ff2f8e", "#ff7a59", "#ffd36e", "#35e7ff", "#8b5cf6", "#4ade80"];
  let confettiParts = [];
  let confettiRaf = 0;
  let confettiDpr = 1;

  function sizeConfetti() {
    confettiDpr = Math.min(window.devicePixelRatio || 1, 2);
    confettiCanvas.width = Math.round(window.innerWidth * confettiDpr);
    confettiCanvas.height = Math.round(window.innerHeight * confettiDpr);
  }

  function drawConfetti() {
    if (!confettiCtx) return;
    confettiCtx.setTransform(confettiDpr, 0, 0, confettiDpr, 0, 0);
    confettiCtx.clearRect(0, 0, window.innerWidth, window.innerHeight);
    confettiParts = confettiParts.filter((p) => p.life > 0);
    for (const p of confettiParts) {
      p.x += p.vx;
      p.y += p.vy;
      p.vy += 0.16;
      p.vx *= 0.992;
      p.rot += p.vr;
      p.life -= 1;
      confettiCtx.save();
      confettiCtx.translate(p.x, p.y);
      confettiCtx.rotate(p.rot);
      confettiCtx.globalAlpha = Math.max(0, Math.min(1, p.life / 34));
      confettiCtx.fillStyle = p.color;
      confettiCtx.fillRect(-p.w / 2, -p.h / 2, p.w, p.h);
      confettiCtx.restore();
    }
    if (confettiParts.length) {
      confettiRaf = requestAnimationFrame(drawConfetti);
    } else {
      confettiRaf = 0;
    }
  }

  function burstConfetti(x = window.innerWidth / 2, y = window.innerHeight * 0.28) {
    if (!confettiCtx || prefersReduced()) return;
    if (!confettiCanvas.width || !confettiCanvas.height) sizeConfetti();
    const count = 64;
    for (let i = 0; i < count; i++) {
      const angle = (-Math.PI / 2) + (Math.random() - 0.5) * 2.2;
      const speed = 5 + Math.random() * 8.5;
      confettiParts.push({
        x, y,
        vx: Math.cos(angle) * speed + (Math.random() - 0.5) * 3.5,
        vy: Math.sin(angle) * speed,
        w: 5 + Math.random() * 6,
        h: 3 + Math.random() * 5,
        rot: Math.random() * Math.PI,
        vr: (Math.random() - 0.5) * 0.32,
        color: CONFETTI_COLORS[i % CONFETTI_COLORS.length],
        life: 58 + Math.floor(Math.random() * 34),
      });
    }
    if (!confettiRaf) confettiRaf = requestAnimationFrame(drawConfetti);
  }

  /* ------------------------------------------------------------------------
     Toasts
     ------------------------------------------------------------------------ */

  const toastHost = $("#toasts");

  function showToast({ kicker, title, sub, iconName, variant = "unlock", duration = 4600 }) {
    if (!toastHost) return;
    while (toastHost.children.length >= 3) toastHost.firstElementChild.remove();
    const el = document.createElement("div");
    el.className = "toast" + (variant === "info" ? " toast--info" : "");
    el.setAttribute("role", "status");
    el.innerHTML =
      `<span class="toast-icon">${icon(variant === "info" ? "spark" : (iconName || "trophy"))}</span>` +
      `<span class="toast-text">` +
        `<span class="toast-kicker">${escapeHtml(kicker)}</span>` +
        `<span class="toast-title">${escapeHtml(title)}</span>` +
        (sub ? `<span class="toast-xp">${escapeHtml(sub)}</span>` : "") +
      `</span>`;
    toastHost.appendChild(el);
    const remove = () => {
      if (!el.isConnected) return;
      el.classList.add("is-out");
      setTimeout(() => el.remove(), prefersReduced() ? 0 : 340);
    };
    setTimeout(remove, duration);
  }

  function infoToast(title, iconName = "spark") {
    showToast({ kicker: "Vice Recomp", title, iconName, variant: "info", duration: 3200 });
  }

  function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[ch]));
  }

  /* ------------------------------------------------------------------------
     Achievement UI
     ------------------------------------------------------------------------ */

  const grid = $("#achievement-grid");
  const drawerList = $("#drawer-list");
  const trophyBtn = $("#trophy-btn");
  const trophyCount = $("#trophy-count");
  const cardEls = {};
  const rowEls = {};

  const RING_RADIUS = 58;
  const RING_CIRC = 2 * Math.PI * RING_RADIUS;
  const ringFill = $("#ring-fill");
  if (ringFill) {
    ringFill.style.strokeDasharray = RING_CIRC.toFixed(2);
    ringFill.style.strokeDashoffset = RING_CIRC.toFixed(2);
  }

  function buildAchievementUI() {
    if (grid) {
      grid.innerHTML = ACHIEVEMENTS.map((a, i) =>
        `<article class="ach-card" data-id="${a.id}" style="--i:${i}">` +
          `<span class="ach-icon">${icon(a.icon)}</span>` +
          `<div class="ach-body">` +
            `<h3 class="ach-name">${escapeHtml(a.name)}</h3>` +
            `<p class="ach-desc">${escapeHtml(a.desc)}</p>` +
            `<div class="ach-meta"><span class="ach-xp">+${a.xp} XP</span><span class="ach-state">Locked</span></div>` +
          `</div>` +
          `<span class="ach-lock" title="Locked">${icon("lock")}</span>` +
        `</article>`
      ).join("");
      ACHIEVEMENTS.forEach((a) => { cardEls[a.id] = grid.querySelector(`[data-id="${a.id}"]`); });
    }
    if (drawerList) {
      drawerList.innerHTML = ACHIEVEMENTS.map((a) =>
        `<div class="drawer-row" data-id="${a.id}">` +
          `<span class="ach-icon">${icon(a.icon)}</span>` +
          `<div class="drawer-info">` +
            `<div class="drawer-name">${escapeHtml(a.name)}<span class="drawer-xp">+${a.xp} XP</span></div>` +
            `<p class="drawer-desc">${escapeHtml(a.desc)} <span class="drawer-hint">${escapeHtml(a.hint)}</span></p>` +
          `</div>` +
          `<span class="drawer-status">${icon("lock")}</span>` +
        `</div>`
      ).join("");
      ACHIEVEMENTS.forEach((a) => { rowEls[a.id] = drawerList.querySelector(`[data-id="${a.id}"]`); });
    }
  }

  function updateAchievementUI() {
    const count = unlocked.size;
    const total = ACHIEVEMENTS.length;
    const xp = xpTotal();
    const { rank, next } = rankFor(xp);
    const countText = `${count}/${total}`;

    if (trophyCount) trophyCount.textContent = countText;
    const setText = (sel, value) => { const el = $(sel); if (el) el.textContent = value; };

    setText("#rank-count", countText);
    setText("#rank-name", rank.name);
    setText("#rank-desc", rank.desc);
    setText("#xp-text", `${xp} XP`);
    setText("#xp-next", next ? `${next.min - xp} XP to ${next.name}` : "Top rank reached");
    setText("#d-rank-name", rank.name);
    setText("#d-count", countText);
    setText("#d-xp-text", `${xp} XP`);
    setText("#d-xp-next", next ? `${next.min - xp} XP to ${next.name}` : "Top rank reached");

    const ringOffset = RING_CIRC * (1 - count / total);
    if (ringFill) ringFill.style.strokeDashoffset = ringOffset.toFixed(2);
    const pct = Math.round((xp / TOTAL_XP) * 100);
    const xpFill = $("#xp-fill");
    const dXpFill = $("#d-xp-fill");
    if (xpFill) xpFill.style.width = `${Math.min(100, pct)}%`;
    if (dXpFill) dXpFill.style.width = `${Math.min(100, pct)}%`;

    for (const a of ACHIEVEMENTS) {
      const on = unlocked.has(a.id);
      const card = cardEls[a.id];
      if (card) {
        card.classList.toggle("is-unlocked", on);
        const state = card.querySelector(".ach-state");
        if (state) state.textContent = on ? "Unlocked" : "Locked";
        const lock = card.querySelector(".ach-lock");
        if (lock) lock.setAttribute("title", on ? "Unlocked" : "Locked");
      }
      const row = rowEls[a.id];
      if (row) {
        row.classList.toggle("is-unlocked", on);
        const status = row.querySelector(".drawer-status");
        if (status) status.innerHTML = icon(on ? "check" : "lock");
      }
    }
  }

  function bumpTrophyButton() {
    if (!trophyBtn || prefersReduced()) return;
    trophyBtn.classList.remove("is-bump");
    void trophyBtn.offsetWidth;
    trophyBtn.classList.add("is-bump");
    setTimeout(() => trophyBtn.classList.remove("is-bump"), 650);
  }

  let legendTimer = 0;

  function unlock(id) {
    const a = ACHIEVEMENTS.find((item) => item.id === id);
    if (!a || unlocked.has(id)) return false;
    unlocked.add(id);
    persist();
    updateAchievementUI();

    showToast({
      kicker: "Achievement unlocked",
      title: a.name,
      sub: `+${a.xp} XP · ${a.desc}`,
      iconName: a.icon,
      variant: "unlock",
    });
    burstConfetti(window.innerWidth / 2, window.innerHeight * 0.3);
    bumpTrophyButton();

    // Completionist: once the other nine are in, award the crown. Re-check at fire time
    // so a reset during the pause cannot hand out the trophy.
    if (id !== "legend") {
      const others = ACHIEVEMENTS.filter((item) => item.id !== "legend");
      if (others.every((item) => unlocked.has(item.id))) {
        if (legendTimer) clearTimeout(legendTimer);
        legendTimer = setTimeout(() => {
          legendTimer = 0;
          if (others.every((item) => unlocked.has(item.id))) unlock("legend");
        }, prefersReduced() ? 200 : 850);
      }
    }
    return true;
  }

  /* ------------------------------------------------------------------------
     Theme toggle
     ------------------------------------------------------------------------ */

  const themeBtn = $("#theme-btn");
  const themeMeta = document.querySelector('meta[name="theme-color"]');

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    if (themeBtn) {
      const toDay = theme === "night";
      themeBtn.setAttribute("aria-label", toDay ? "Switch to Dayglow theme" : "Switch to Night Drive theme");
      themeBtn.setAttribute("aria-pressed", String(theme === "day"));
      themeBtn.setAttribute("title", toDay ? "Dayglow theme" : "Night Drive theme");
    }
    if (themeMeta) themeMeta.setAttribute("content", theme === "day" ? "#fff3f8" : "#070817");
  }

  let currentTheme = document.documentElement.dataset.theme === "day" ? "day" : "night";
  applyTheme(currentTheme);

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      currentTheme = currentTheme === "night" ? "day" : "night";
      document.documentElement.classList.add("theme-switching");
      applyTheme(currentTheme);
      store.set(THEME_KEY, currentTheme);
      setTimeout(() => document.documentElement.classList.remove("theme-switching"), 450);
      unlock("sunset");
      infoToast(currentTheme === "day" ? "Dayglow theme on" : "Night Drive theme on", currentTheme === "day" ? "sun" : "moon");
    });
  }

  /* ------------------------------------------------------------------------
     Mobile navigation
     ------------------------------------------------------------------------ */

  const menuBtn = $("#menu-btn");
  const mobileNav = $("#mobile-nav");

  function closeMobileNav() {
    if (!mobileNav || !menuBtn) return;
    mobileNav.hidden = true;
    menuBtn.setAttribute("aria-expanded", "false");
    menuBtn.setAttribute("aria-label", "Open menu");
  }

  if (menuBtn && mobileNav) {
    menuBtn.addEventListener("click", () => {
      const open = mobileNav.hidden;
      mobileNav.hidden = !open;
      menuBtn.setAttribute("aria-expanded", String(open));
      menuBtn.setAttribute("aria-label", open ? "Close menu" : "Open menu");
    });
    $$("a", mobileNav).forEach((a) => a.addEventListener("click", closeMobileNav));
    document.addEventListener("click", (e) => {
      if (mobileNav.hidden) return;
      if (!mobileNav.contains(e.target) && !menuBtn.contains(e.target)) closeMobileNav();
    });
  }

  /* ------------------------------------------------------------------------
     Boot overlay
     ------------------------------------------------------------------------ */

  const boot = $("#boot");
  let bootDone = false;
  const bootStart = performance.now();

  function finishBoot() {
    if (bootDone) return;
    bootDone = true;
    const delay = prefersReduced() ? 0 : Math.max(0, 780 - (performance.now() - bootStart));
    setTimeout(() => {
      if (boot) {
        boot.classList.add("is-done");
        setTimeout(() => boot.remove(), prefersReduced() ? 0 : 700);
      }
      setTimeout(() => {
        unlock("boot");
        if (prefersReduced() && motionPref === "auto") {
          setTimeout(() => showToast({
            kicker: "Motion is paused",
            title: "Animations follow your system setting",
            sub: "Use the spark button in the header to turn them on.",
            iconName: "spark",
            variant: "info",
            duration: 6500,
          }), 900);
        }
      }, prefersReduced() ? 50 : 420);
    }, delay);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", finishBoot);
  } else {
    finishBoot();
  }
  if (boot) boot.addEventListener("click", finishBoot);

  /* ------------------------------------------------------------------------
     Scroll progress, header state, back-to-top
     ------------------------------------------------------------------------ */

  const header = $("#site-header");
  const progressEl = $("#scroll-progress");
  const toTop = $("#to-top");
  let scrollTick = false;

  function updateScrollUI() {
    const doc = document.documentElement;
    const max = doc.scrollHeight - window.innerHeight;
    const p = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
    if (progressEl) progressEl.style.transform = `scaleX(${p})`;
    if (header) header.classList.toggle("is-scrolled", window.scrollY > 14);
    if (toTop) toTop.classList.toggle("is-visible", window.scrollY > 620);
    // Reaching the end of the page counts as visiting every district, even via the End key.
    if (p >= 0.985) unlock("explorer");
  }

  function onScroll() {
    // Check the page bottom here, not only in the rAF callback, so the End key or a
    // programmatic jump still counts as visiting every district.
    const doc = document.documentElement;
    const max = doc.scrollHeight - window.innerHeight;
    if (max > 0 && window.scrollY >= max * 0.985) unlock("explorer");
    if (scrollTick) return;
    scrollTick = true;
    requestAnimationFrame(() => { updateScrollUI(); scrollTick = false; });
  }

  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", onScroll);
  updateScrollUI();

  if (toTop) {
    toTop.addEventListener("click", () => {
      window.scrollTo({ top: 0, behavior: prefersReduced() ? "auto" : "smooth" });
    });
  }

  /* ------------------------------------------------------------------------
     Reveal on scroll + section visits (Coast Explorer)
     ------------------------------------------------------------------------ */

  const revealEls = $$(".reveal");
  $$(".feature-grid, .roadmap-grid, .pipeline, .start-grid").forEach((parent) => {
    $$(".reveal", parent).forEach((el, i) => el.style.setProperty("--d", `${i * 70}ms`));
  });

  if ("IntersectionObserver" in window && !prefersReduced()) {
    const revealObs = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("in");
          revealObs.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12, rootMargin: "0px 0px -6% 0px" });
    revealEls.forEach((el) => revealObs.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add("in"));
  }

  const visited = new Set();
  const sections = $$("[data-visit]");
  if ("IntersectionObserver" in window && sections.length) {
    const visitObs = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        visited.add(entry.target.dataset.visit);
        if (visited.size === sections.length) unlock("explorer");
      });
    }, { rootMargin: "-35% 0px -35% 0px", threshold: 0 });
    sections.forEach((s) => visitObs.observe(s));
  }

  /* ------------------------------------------------------------------------
     Animated stat counters
     ------------------------------------------------------------------------ */

  const statsEl = $("#stats");
  if (statsEl) {
    const animateStat = (el) => {
      const target = Number(el.dataset.count || 0);
      if (!Number.isFinite(target) || prefersReduced() || target === 0) {
        el.textContent = String(target);
        return;
      }
      const duration = 1300;
      const t0 = performance.now();
      const step = (now) => {
        const p = Math.min(1, (now - t0) / duration);
        const eased = 1 - Math.pow(1 - p, 3);
        el.textContent = String(Math.round(target * eased));
        if (p < 1) requestAnimationFrame(step);
      };
      el.textContent = "0";
      requestAnimationFrame(step);
    };
    const runStats = () => $$(".stat-num", statsEl).forEach(animateStat);
    if ("IntersectionObserver" in window && !prefersReduced()) {
      const statObs = new IntersectionObserver((entries, obs) => {
        if (entries.some((e) => e.isIntersecting)) { runStats(); obs.disconnect(); }
      }, { threshold: 0.35 });
      statObs.observe(statsEl);
    } else {
      $$(".stat-num", statsEl).forEach((el) => { el.textContent = el.dataset.count || el.textContent; });
    }
  }

  /* ------------------------------------------------------------------------
     Feature card spotlight
     ------------------------------------------------------------------------ */

  if (window.matchMedia("(hover: hover) and (pointer: fine)").matches) {
    $$(".feature-card").forEach((card) => {
      card.addEventListener("pointermove", (e) => {
        const r = card.getBoundingClientRect();
        card.style.setProperty("--mx", `${e.clientX - r.left}px`);
        card.style.setProperty("--my", `${e.clientY - r.top}px`);
      });
    });
  }

  /* ------------------------------------------------------------------------
     Hero scene: star field + pointer parallax
     ------------------------------------------------------------------------ */

  const scene = $("#scene");
  const starCanvas = $("#stars");

  if (starCanvas && starCanvas.getContext) {
    const sctx = starCanvas.getContext("2d");
    const starColors = ["#ffffff", "#9df3ff", "#ffb3dc", "#ffe9a8"];
    let stars = [];
    let starW = 0;
    let starH = 0;
    let starDpr = 1;
    let starRaf = 0;
    let starVisible = true;

    function initStars() {
      const rect = scene ? scene.getBoundingClientRect() : { width: 0, height: 0 };
      starW = Math.max(1, rect.width);
      starH = Math.max(1, rect.height);
      starDpr = Math.min(window.devicePixelRatio || 1, 2);
      starCanvas.width = Math.round(starW * starDpr);
      starCanvas.height = Math.round(starH * starDpr);
      const count = Math.max(36, Math.min(130, Math.round((starW * starH) / 8200)));
      stars = Array.from({ length: count }, (_, i) => ({
        x: Math.random() * starW,
        y: Math.random() * starH * 0.66,
        r: 0.4 + Math.random() * 1.35,
        base: 0.25 + Math.random() * 0.55,
        speed: 0.0006 + Math.random() * 0.0016,
        phase: Math.random() * Math.PI * 2,
        color: starColors[i % starColors.length],
      }));
      if (prefersReduced()) drawStars(0);
    }

    function drawStars(now) {
      sctx.setTransform(starDpr, 0, 0, starDpr, 0, 0);
      sctx.clearRect(0, 0, starW, starH);
      for (const s of stars) {
        const twinkle = 0.55 + 0.45 * Math.sin(s.phase + now * s.speed);
        sctx.globalAlpha = Math.min(1, s.base * twinkle + 0.1);
        sctx.fillStyle = s.color;
        sctx.beginPath();
        sctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
        sctx.fill();
      }
      sctx.globalAlpha = 1;
    }

    function starLoop(now) {
      drawStars(now);
      starRaf = requestAnimationFrame(starLoop);
    }

    initStars();
    if (!prefersReduced()) starRaf = requestAnimationFrame(starLoop);
    if ("ResizeObserver" in window && scene) {
      new ResizeObserver(() => { initStars(); }).observe(scene);
    } else {
      window.addEventListener("resize", initStars);
    }
    // Stop the extra animation work while the star field is off screen or motion is paused.
    if ("IntersectionObserver" in window) {
      new IntersectionObserver((entries) => {
        starVisible = entries.some((e) => e.isIntersecting);
        if (prefersReduced()) return;
        if (starVisible && !starRaf) starRaf = requestAnimationFrame(starLoop);
        if (!starVisible && starRaf) { cancelAnimationFrame(starRaf); starRaf = 0; }
      }, { threshold: 0 }).observe(starCanvas);
    }
    document.addEventListener("motionchange", () => {
      if (prefersReduced()) {
        if (starRaf) { cancelAnimationFrame(starRaf); starRaf = 0; }
        drawStars(0);
      } else if (starVisible && !starRaf) {
        starRaf = requestAnimationFrame(starLoop);
      }
    });
  }

  if (scene && window.matchMedia("(hover: hover) and (pointer: fine)").matches && !prefersReduced()) {
    scene.addEventListener("pointermove", (e) => {
      const r = scene.getBoundingClientRect();
      const px = (e.clientX - r.left) / r.width - 0.5;
      const py = (e.clientY - r.top) / r.height - 0.5;
      scene.style.setProperty("--px", px.toFixed(3));
      scene.style.setProperty("--py", py.toFixed(3));
    });
    scene.addEventListener("pointerleave", () => {
      scene.style.setProperty("--px", "0");
      scene.style.setProperty("--py", "0");
    });
  }

  /* ------------------------------------------------------------------------
     Pipeline tabs
     ------------------------------------------------------------------------ */

  const stageTabs = $$(".stage-tab");
  const stagePanels = $$(".stage-panel");
  const seenStages = new Set();

  function selectStage(id, moveFocus = false) {
    stageTabs.forEach((tab) => {
      const on = tab.dataset.stage === id;
      tab.setAttribute("aria-selected", String(on));
      tab.tabIndex = on ? 0 : -1;
      if (on && moveFocus) tab.focus();
    });
    stagePanels.forEach((panel) => { panel.hidden = panel.dataset.stage !== id; });
    const active = stageTabs.find((tab) => tab.dataset.stage === id);
    if (active) active.classList.add("is-visited");
    seenStages.add(id);
    if (stageTabs.length && seenStages.size === stageTabs.length) unlock("architect");
  }

  stageTabs.forEach((tab, index) => {
    tab.addEventListener("click", () => selectStage(tab.dataset.stage));
    tab.addEventListener("keydown", (e) => {
      const keys = ["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp", "Home", "End"];
      if (!keys.includes(e.key)) return;
      e.preventDefault();
      let next = index;
      if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (index + 1) % stageTabs.length;
      if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (index - 1 + stageTabs.length) % stageTabs.length;
      if (e.key === "Home") next = 0;
      if (e.key === "End") next = stageTabs.length - 1;
      selectStage(stageTabs[next].dataset.stage, true);
    });
  });
  if (stageTabs.length) selectStage(stageTabs[0].dataset.stage);

  /* ------------------------------------------------------------------------
     Demo terminal (recorded output from hand-built fixtures)
     ------------------------------------------------------------------------ */

  const SAMPLES = {
    movd: {
      name: "movd roundtrip",
      bytes: "b8 78 56 34 12 · 66 0f 6e c0 · 66 0f 7e c7 · c3",
      insns: 4,
      words: 9,
      result: "12345678",
      decoded: [
        "0x46000000  mov eax,0x12345678",
        "0x46000005  movd xmm0,eax",
        "0x46000009  movd edi,xmm0",
        "0x4600000d  ret",
      ],
    },
    pxor: {
      name: "zero a vector",
      bytes: "66 0f ef c0 · 66 0f 7e c7 · c3",
      insns: 3,
      words: 5,
      result: "00000000",
      decoded: [
        "0x46000000  pxor xmm0,xmm0",
        "0x46000004  movd edi,xmm0",
        "0x46000008  ret",
      ],
    },
    add: {
      name: "add & return",
      bytes: "b8 28 00 00 00 · 83 c0 02 · 89 c7 · c3",
      insns: 4,
      words: 10,
      result: "0000002A",
      decoded: [
        "0x46000000  mov eax,40",
        "0x46000005  add eax,2",
        "0x46000008  mov edi,eax",
        "0x4600000a  ret",
      ],
    },
    sum: {
      name: "countdown loop",
      bytes: "bf 00 00 00 00 · b9 05 00 00 00 · 01 cf · ff c9 · 75 fa · c3",
      insns: 6,
      words: 14,
      result: "0000000F",
      decoded: [
        "0x46000000  mov edi,0",
        "0x46000005  mov ecx,5",
        "0x4600000a  add edi,ecx",
        "0x4600000c  dec ecx",
        "0x4600000e  jnz 0x4600000a",
        "0x46000010  ret",
      ],
    },
  };

  const sampleBtns = $$(".sample-btn");
  const runBtn = $("#run-demo");
  const runLabel = $("#run-demo-label");
  const termBody = $("#terminal-body");
  let currentSample = sampleBtns.length ? sampleBtns[0].dataset.sample : "movd";
  let runToken = 0;
  let runTimer = 0;

  function sampleLines(key) {
    const s = SAMPLES[key];
    const lines = [
      ["cmd", `$ python -I tools/x64_recomp.py --run ${key}.bin`],
      ["dim", "[decode]"],
    ];
    s.decoded.forEach((line) => lines.push(["dim", `  ${line}`]));
    lines.push(["key", `[translate] ${s.insns} x86-64 insns → ${s.words} arm64 words (${s.words * 4} bytes), 0 unhandled`]);
    lines.push(["key", "[run] flat arm64 kernel for qemu-system-aarch64; result checked by the test suite"]);
    lines.push(["res", `R=${s.result}  (${s.insns} translated, 0 unhandled)`]);
    lines.push(["ok", "✓ expected result from tests/test_x64_recomp.py — hand-built bytes, no game code"]);
    return lines;
  }

  function clearTerminal() {
    if (termBody) termBody.textContent = "";
  }

  function appendLine(cls, text) {
    if (!termBody) return;
    const span = document.createElement("span");
    span.className = `t-line t-${cls}`;
    span.textContent = text;
    termBody.appendChild(span);
    termBody.scrollTop = termBody.scrollHeight;
  }

  function showPlaceholder(key) {
    const s = SAMPLES[key];
    if (!termBody || !s) return;
    clearTerminal();
    appendLine("cmd", `$ # sample: ${s.name}`);
    appendLine("dim", `  ${s.bytes}`);
    appendLine("dim", `  ${s.insns} x86-64 insns · ${s.words} arm64 words · expected R=${s.result}`);
    appendLine("dim", "  press Run sample to replay the recorded output");
  }

  function stopRun() {
    runToken += 1;
    if (runTimer) { clearTimeout(runTimer); runTimer = 0; }
    if (runBtn) runBtn.disabled = false;
    if (runLabel) runLabel.textContent = "Run sample";
  }

  function setActiveSample(key) {
    if (!SAMPLES[key]) return;
    stopRun();
    currentSample = key;
    sampleBtns.forEach((btn) => {
      const on = btn.dataset.sample === key;
      btn.classList.toggle("is-active", on);
      btn.setAttribute("aria-pressed", String(on));
    });
    showPlaceholder(key);
  }

  function runSample() {
    if (!termBody || !SAMPLES[currentSample] || (runBtn && runBtn.disabled)) return;
    stopRun();
    const token = ++runToken;
    if (runBtn) runBtn.disabled = true;
    if (runLabel) runLabel.textContent = "Running…";
    clearTerminal();
    const lines = sampleLines(currentSample);
    let index = 0;

    const finish = () => {
      if (token !== runToken) return;
      if (runBtn) runBtn.disabled = false;
      if (runLabel) runLabel.textContent = "Run again";
      unlock("runner");
    };

    if (prefersReduced()) {
      lines.forEach(([cls, text]) => appendLine(cls, text));
      finish();
      return;
    }

    const caret = document.createElement("span");
    caret.className = "caret";
    caret.setAttribute("aria-hidden", "true");

    const step = () => {
      if (token !== runToken) return;
      if (caret.isConnected) caret.remove();
      if (index >= lines.length) { finish(); return; }
      const [cls, text] = lines[index++];
      appendLine(cls, text);
      if (index < lines.length) {
        termBody.appendChild(caret);
        termBody.scrollTop = termBody.scrollHeight;
      }
      runTimer = setTimeout(step, cls === "res" ? 420 : 240);
    };
    step();
  }

  sampleBtns.forEach((btn) => {
    btn.addEventListener("click", () => setActiveSample(btn.dataset.sample));
  });
  if (runBtn) runBtn.addEventListener("click", runSample);
  if (termBody) showPlaceholder(currentSample);

  /* ------------------------------------------------------------------------
     FAQ accordion (Lore Keeper)
     ------------------------------------------------------------------------ */

  const faqItems = $$(".faq-item");
  const faqOpened = new Set();

  faqItems.forEach((item) => {
    const btn = $(".faq-q", item);
    const panel = $(".faq-a", item);
    if (!btn || !panel) return;
    btn.addEventListener("click", () => {
      const open = !item.classList.contains("is-open");
      item.classList.toggle("is-open", open);
      btn.setAttribute("aria-expanded", String(open));
      panel.hidden = !open;
      if (open) {
        faqOpened.add(item.id);
        if (faqOpened.size === faqItems.length) unlock("faq");
      }
    });
  });

  /* ------------------------------------------------------------------------
     Copy CLI commands (Code Courier)
     ------------------------------------------------------------------------ */

  const copyBtn = $("#copy-cmds");
  const copyLabel = $("#copy-label");
  const cliCode = $("#cli-commands");
  let copyResetTimer = 0;

  async function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      try { await navigator.clipboard.writeText(text); return true; } catch (e) { /* fall through */ }
    }
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "0";
      ta.style.left = "0";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      ta.remove();
      return ok;
    } catch (e) {
      return false;
    }
  }

  if (copyBtn && cliCode) {
    copyBtn.addEventListener("click", async () => {
      const ok = await copyText(cliCode.textContent.trim());
      if (!ok) {
        infoToast("Copy was blocked — select the commands and copy them by hand", "copy");
        return;
      }
      copyBtn.classList.add("is-copied");
      if (copyLabel) copyLabel.textContent = "Copied!";
      copyBtn.querySelector("use")?.setAttribute("href", "#i-check");
      if (copyResetTimer) clearTimeout(copyResetTimer);
      copyResetTimer = setTimeout(() => {
        copyBtn.classList.remove("is-copied");
        if (copyLabel) copyLabel.textContent = "Copy commands";
        copyBtn.querySelector("use")?.setAttribute("href", "#i-copy");
      }, 2200);
      unlock("courier");
      infoToast("CLI commands copied to your clipboard", "check");
    });
  }

  /* ------------------------------------------------------------------------
     GitHub links (Open Source)
     ------------------------------------------------------------------------ */

  $$("a[data-github]").forEach((link) => {
    link.addEventListener("click", () => unlock("star"));
  });

  /* ------------------------------------------------------------------------
     Trophy drawer
     ------------------------------------------------------------------------ */

  const drawer = $("#drawer");
  const drawerBackdrop = $("#drawer-backdrop");
  const drawerClose = $("#drawer-close");
  const openDrawerBtn = $("#open-drawer");
  const inertTargets = [document.querySelector("main"), header, document.querySelector(".site-footer"), toTop].filter(Boolean);
  let drawerOpen = false;
  let lastFocus = null;

  function focusables() {
    if (!drawer) return [];
    return $$('a[href], button:not([disabled]), [tabindex]:not([tabindex="-1"])', drawer)
      .filter((el) => el.offsetParent !== null || el === document.activeElement);
  }

  function openDrawer() {
    if (!drawer || drawerOpen) return;
    drawerOpen = true;
    lastFocus = document.activeElement;
    drawer.classList.add("is-open");
    drawer.setAttribute("aria-hidden", "false");
    if (drawerBackdrop) { drawerBackdrop.classList.add("is-open"); drawerBackdrop.setAttribute("aria-hidden", "false"); }
    document.body.classList.add("no-scroll");
    inertTargets.forEach((el) => { try { el.inert = true; } catch (e) { /* older browsers */ } });
    drawer.focus({ preventScroll: true });
    unlock("collector");
  }

  function closeDrawer() {
    if (!drawer || !drawerOpen) return;
    drawerOpen = false;
    drawer.classList.remove("is-open");
    drawer.setAttribute("aria-hidden", "true");
    if (drawerBackdrop) { drawerBackdrop.classList.remove("is-open"); drawerBackdrop.setAttribute("aria-hidden", "true"); }
    document.body.classList.remove("no-scroll");
    inertTargets.forEach((el) => { try { el.inert = false; } catch (e) { /* older browsers */ } });
    if (lastFocus && typeof lastFocus.focus === "function") lastFocus.focus({ preventScroll: true });
  }

  if (trophyBtn) trophyBtn.addEventListener("click", openDrawer);
  if (openDrawerBtn) openDrawerBtn.addEventListener("click", openDrawer);
  if (drawerClose) drawerClose.addEventListener("click", closeDrawer);
  if (drawerBackdrop) drawerBackdrop.addEventListener("click", closeDrawer);

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (drawerOpen) { closeDrawer(); return; }
      if (mobileNav && !mobileNav.hidden) closeMobileNav();
    }
    if (e.key === "Tab" && drawerOpen && drawer) {
      const items = focusables();
      if (!items.length) return;
      const first = items[0];
      const last = items[items.length - 1];
      if (e.shiftKey && (document.activeElement === first || document.activeElement === drawer)) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    }
  });

  /* ------------------------------------------------------------------------
     Reset progress
     ------------------------------------------------------------------------ */

  function resetProgress() {
    unlocked = new Set();
    persist();
    if (legendTimer) { clearTimeout(legendTimer); legendTimer = 0; }
    visited.clear();
    faqOpened.clear();
    seenStages.clear();
    stageTabs.forEach((tab) => tab.classList.remove("is-visited"));
    faqItems.forEach((item) => {
      item.classList.remove("is-open");
      const btn = $(".faq-q", item);
      const panel = $(".faq-a", item);
      if (btn) btn.setAttribute("aria-expanded", "false");
      if (panel) panel.hidden = true;
    });
    if (stageTabs.length) {
      const active = stageTabs.find((tab) => tab.getAttribute("aria-selected") === "true") || stageTabs[0];
      active.classList.add("is-visited");
      seenStages.add(active.dataset.stage);
    }
    updateAchievementUI();
    infoToast("Trophy progress reset", "reset");
  }

  const resetBtn = $("#reset-btn");
  const drawerReset = $("#drawer-reset");
  if (resetBtn) resetBtn.addEventListener("click", resetProgress);
  if (drawerReset) drawerReset.addEventListener("click", resetProgress);

  /* ------------------------------------------------------------------------
     Footer year + final init
     ------------------------------------------------------------------------ */

  const yearEl = $("#year");
  if (yearEl) yearEl.textContent = String(new Date().getFullYear());

  buildAchievementUI();
  updateAchievementUI();
  if (sampleBtns.length) setActiveSample(currentSample);
})();
