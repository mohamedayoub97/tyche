(function () {
  "use strict";
  // reveal on scroll
  var items = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (es) { es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }); }, { threshold: 0.08 });
    items.forEach(function (i) { io.observe(i); });
  } else { items.forEach(function (i) { i.classList.add("in"); }); }

  // OS tabs
  var tabs = document.querySelectorAll(".tabs button");
  tabs.forEach(function (t) {
    t.addEventListener("click", function () {
      tabs.forEach(function (x) { x.setAttribute("aria-selected", x === t ? "true" : "false"); });
      document.querySelectorAll("[data-panel]").forEach(function (p) { p.hidden = p.getAttribute("data-panel") !== t.getAttribute("data-os"); });
    });
  });

  // copy buttons
  document.querySelectorAll(".copy").forEach(function (b) {
    b.addEventListener("click", function () {
      var text = b.parentElement.querySelector("code").innerText;
      var done = function () { b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1400); };
      if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, function () { b.textContent = "Select and copy"; });
      else b.textContent = "Select and copy";
    });
  });

  // screenshot lightbox
  var dlg = document.getElementById("zoom");
  if (dlg && dlg.showModal) {
    document.querySelectorAll("[data-zoom]").forEach(function (b) {
      b.addEventListener("click", function () { var img = dlg.querySelector("img"); img.src = b.getAttribute("data-zoom"); img.alt = b.querySelector("img").alt; dlg.showModal(); });
    });
    dlg.addEventListener("click", function (e) { if (e.target === dlg) dlg.close(); });
  } else { document.querySelectorAll("[data-zoom]").forEach(function (b) { b.addEventListener("click", function () { window.open(b.getAttribute("data-zoom")); }); }); }
})();
