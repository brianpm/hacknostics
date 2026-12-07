// Index: search + filters (state kept in the URL hash so views can be shared). Example pages: lightbox + TOC highlight.
(function () {
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  if (window.EXAMPLES) {
    const grid = document.getElementById("grid"), q = document.getElementById("q"), count = document.getElementById("count");
    const state = { cat: "", libs: new Set(), q: "" };
    const ex = window.EXAMPLES.map((e) => ({ ...e, hay: [e.name, e.title, e.catLabel, e.ncl, e.desc, e.libs.join(" ")].join(" ").toLowerCase() }));

    function readHash() {
      const p = new URLSearchParams(location.hash.slice(1));
      state.cat = p.get("cat") || "";
      state.libs = new Set((p.get("lib") || "").split(",").filter(Boolean));
      state.q = p.get("q") || "";
      q.value = state.q;
    }
    function writeHash() {
      const p = new URLSearchParams();
      if (state.cat) p.set("cat", state.cat);
      if (state.libs.size) p.set("lib", [...state.libs].join(","));
      if (state.q) p.set("q", state.q);
      const h = p.toString();
      history.replaceState(null, "", h ? "#" + h : location.pathname);
    }
    function card(e) {
      const alt = e.hover ? `<img class="alt" src="${e.hover}" alt="" loading="lazy"><span class="tag">NCL look</span>` : "";
      const libs = e.libs.filter((l) => l !== "Matplotlib").map((l) => `<span>${esc(l)}</span>`).join("");
      return `<a class="card" href="ex/${e.name}.html">
        <div class="img">${e.thumb ? `<img class="main${e.hover ? " has-alt" : ""}" src="${e.thumb}" alt="" loading="lazy">` : ""}${alt}</div>
        <div class="body"><div class="nm">${esc(e.name)}</div><div class="tt">${esc(e.title)}</div>
        <div class="libs">${libs}</div><div class="cat">${esc(e.catLabel)}</div></div></a>`;
    }
    function render() {
      const words = state.q.toLowerCase().split(/\s+/).filter(Boolean);
      const hits = ex.filter((e) => (!state.cat || e.cat === state.cat)
        && [...state.libs].every((l) => e.libs.includes(l))
        && words.every((w) => e.hay.includes(w)));
      grid.innerHTML = hits.length ? hits.map(card).join("") : `<div class="empty">No examples match.</div>`;
      count.textContent = `${hits.length} of ${ex.length} examples`;
      document.querySelectorAll("#cats button").forEach((b) => b.classList.toggle("on", b.dataset.cat === state.cat));
      document.querySelectorAll("#libs button").forEach((b) => b.classList.toggle("on", state.libs.has(b.dataset.lib)));
    }
    document.getElementById("cats").addEventListener("click", (ev) => {
      const b = ev.target.closest("button"); if (!b) return;
      state.cat = b.dataset.cat; writeHash(); render();
    });
    document.getElementById("libs").addEventListener("click", (ev) => {
      const b = ev.target.closest("button"); if (!b) return;
      state.libs.has(b.dataset.lib) ? state.libs.delete(b.dataset.lib) : state.libs.add(b.dataset.lib);
      writeHash(); render();
    });
    q.addEventListener("input", () => { state.q = q.value.trim(); writeHash(); render(); });
    window.addEventListener("hashchange", () => { readHash(); render(); });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "/" && document.activeElement !== q) { ev.preventDefault(); q.focus(); }
    });
    readHash(); render();
  }

  const lb = document.querySelector(".lightbox");
  if (lb) {
    const img = lb.querySelector("img");
    document.addEventListener("click", (ev) => {
      const a = ev.target.closest("a.zoom"); if (!a) return;
      ev.preventDefault(); img.src = a.href; lb.hidden = false;
    });
    lb.addEventListener("click", () => { lb.hidden = true; });
    document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") lb.hidden = true; });
  }

  const links = [...document.querySelectorAll(".toc a")];
  if (links.length && "IntersectionObserver" in window) {
    const map = new Map(links.map((a) => [decodeURIComponent(a.hash.slice(1)), a]));
    const obs = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting) { links.forEach((a) => a.classList.remove("on")); map.get(en.target.id)?.classList.add("on"); }
      });
    }, { rootMargin: "-80px 0px -70% 0px" });
    map.forEach((_, id) => { const el = document.getElementById(id); if (el) obs.observe(el); });
  }
})();
