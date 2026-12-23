// Render ```mermaid fences once the library (loaded from the CDN) is present.
(function () {
  function init() {
    if (window.mermaid) {
      var dark = document.body.getAttribute("data-md-color-scheme") === "slate";
      window.mermaid.initialize({ startOnLoad: true, theme: dark ? "dark" : "default" });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
