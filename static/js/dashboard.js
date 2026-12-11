document.addEventListener("DOMContentLoaded", () => {
  if (typeof Chart === "undefined") return;
  Chart.defaults.font.family = "'DM Sans', sans-serif";
  Chart.defaults.font.size = 11;
  Chart.defaults.color = "#7b8c8f";
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
  Chart.defaults.plugins.legend.labels.boxWidth = 8;

  const palette = ["#087e78", "#e5ad5c", "#547c91", "#9ac8b9", "#b2a0c7"];
  document.querySelectorAll("canvas[data-chart]").forEach((canvas) => {
    let config;
    try { config = JSON.parse(canvas.dataset.chart); } catch (e) { return; }
    if (!config || !config.data) return;
    config.options = config.options || {};
    config.options.responsive = true;
    config.options.maintainAspectRatio = false;
    config.options.plugins = config.options.plugins || {};
    config.options.plugins.tooltip = Object.assign({
      backgroundColor: "#173740",
      padding: 11,
      cornerRadius: 8,
      displayColors: true
    }, config.options.plugins.tooltip || {});
    config.data.datasets = (config.data.datasets || []).map((dataset, index) => ({
      ...dataset,
      backgroundColor: dataset.backgroundColor || (config.type === "doughnut" ? palette : palette[index % palette.length]),
      borderColor: dataset.borderColor || (config.type === "line" ? palette[index % palette.length] : "transparent"),
      borderRadius: dataset.borderRadius ?? (config.type === "bar" ? 5 : 0),
      borderWidth: dataset.borderWidth ?? (config.type === "line" ? 2 : 0),
      pointRadius: dataset.pointRadius ?? (config.type === "line" ? 4 : 0)
    }));
    if (config.type === "bar" || config.type === "line") {
      config.options.scales = config.options.scales || {};
      config.options.scales.x = Object.assign({grid: {display: false}, border: {display: false}}, config.options.scales.x || {});
      config.options.scales.y = Object.assign({grid: {color: "#edf2f0"}, border: {display: false}, beginAtZero: true}, config.options.scales.y || {});
    }
    new Chart(canvas, config);
  });
});
