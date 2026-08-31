// GasSense dashboard — shared helpers used across pages.

document.addEventListener("DOMContentLoaded", () => {
  const menuBtn = document.getElementById("menuBtn");
  const sidebar = document.getElementById("sidebar");
  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
    document.addEventListener("click", (e) => {
      if (window.innerWidth <= 860 && sidebar.classList.contains("open")) {
        if (!sidebar.contains(e.target) && !menuBtn.contains(e.target)) {
          sidebar.classList.remove("open");
        }
      }
    });
  }
});

// ---- Formatting helpers ----
function pct(value, digits = 1) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return (value * 100).toFixed(digits) + "%";
}

function num(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return Number(value).toFixed(digits);
}

// ---- Shared Chart.js defaults for a clean, scientific look ----
function chartDefaults() {
  if (window.Chart) {
    Chart.defaults.font.family = "Inter, sans-serif";
    Chart.defaults.color = "#5b6478";
    Chart.defaults.borderColor = "#e4e8f1";
  }
}
chartDefaults();

const GAS_COLORS = {
  Ethanol: "#2f5bea",
  Ethylene: "#0ea5b7",
  Ammonia: "#12946a",
  Acetaldehyde: "#b8790a",
  Acetone: "#d1394a",
  Toluene: "#9333ea",
};

function gasColor(name) {
  return GAS_COLORS[name] || "#5b6478";
}
