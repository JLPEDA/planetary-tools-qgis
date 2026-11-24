var backend = null;
var chart = null;
var multiMode = false;
var manualYAxisRange = false;
var fullXRange = null;
var fullYRange = null;
var dragStart = null;
var datasetsByGroup = {};
var sliderIds = ["xMinSlider", "xMaxSlider", "yMinSlider", "yMaxSlider"];

function init() {
  createChart();
  setupChartInteraction();
  setupRangeSliders();
  try {
    new QWebChannel(qt.webChannelTransport, function (channel) {
      backend = channel.objects.backend;
      backend.spectrumDataChanged.connect(function (newSpectrumData) {
        if (!(multiMode && newSpectrumData.multi)) {
          clearChart();
        }

        multiMode = newSpectrumData.multi;
        var spectrumData = newSpectrumData.data || [];
        for (var i = 0; i < spectrumData.length; i++) {
          var v = spectrumData[i];
          if (multiMode || v.onc) {
            addLineSeriesError(v.name, v.data, v.color);
          } else {
            addLineSeries(v.name, v.data, v.color);
          }
        }
        rebuildRanges();
        autoZoom();
        updateLegend();
        chart.update(0);
        syncSlidersFromChart();
      });
    });
  } catch (e) {}
}

function createChart() {
  var canvas = document.getElementById("spectrumChart");
  chart = new Chart(canvas, {
    type: "line",
    data: {
      datasets: [],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: {
        duration: 0,
      },
      hover: {
        animationDuration: 0,
      },
      responsiveAnimationDuration: 0,
      tooltips: {
        enabled: false,
      },
      legend: {
        display: false,
      },
      scales: {
        xAxes: [{
          type: "linear",
          scaleLabel: {
            display: true,
            labelString: "Wavelength (µm)",
          },
        }],
        yAxes: [{
          type: "linear",
        }],
      },
      elements: {
        line: {
          tension: 0,
        },
        point: {
          radius: 0,
          hitRadius: 5,
          hoverRadius: 3,
        },
      },
    },
  });
}

function setupChartInteraction() {
  var canvas = chart.canvas;
  canvas.addEventListener("wheel", function (event) {
    if (!fullXRange || !fullYRange) {
      return;
    }
    event.preventDefault();
    var rect = canvas.getBoundingClientRect();
    var xValue = chart.scales["x-axis-0"].getValueForPixel(event.clientX - rect.left);
    var yValue = chart.scales["y-axis-0"].getValueForPixel(event.clientY - rect.top);
    var factor = event.deltaY < 0 ? 0.85 : 1.15;
    zoomScale("x", xValue, factor);
    zoomScale("y", yValue, factor);
    manualYAxisRange = true;
    chart.update(0);
    syncSlidersFromChart();
  }, { passive: false });

  canvas.addEventListener("mousedown", function (event) {
    dragStart = { x: event.clientX, y: event.clientY };
  });

  window.addEventListener("mouseup", function () {
    dragStart = null;
  });

  canvas.addEventListener("mousemove", function (event) {
    if (!dragStart) {
      updatePointerTooltip(event);
      return;
    }
    hideCustomTooltip();
    var dx = event.clientX - dragStart.x;
    var dy = event.clientY - dragStart.y;
    dragStart = { x: event.clientX, y: event.clientY };
    panScale("x", dx);
    panScale("y", dy);
    manualYAxisRange = true;
    chart.update(0);
    syncSlidersFromChart();
  });

  canvas.addEventListener("mouseleave", function () {
    hideCustomTooltip();
  });
}

function updatePointerTooltip(event) {
  var rect = chart.canvas.getBoundingClientRect();
  var mouseX = event.clientX - rect.left;
  var mouseY = event.clientY - rect.top;
  var chartArea = chart.chartArea || {};
  if (
    mouseX < chartArea.left ||
    mouseX > chartArea.right ||
    mouseY < chartArea.top ||
    mouseY > chartArea.bottom
  ) {
    hideCustomTooltip();
    return;
  }

  var nearest = findNearestTooltipPoint(mouseX, mouseY);
  if (!nearest) {
    hideCustomTooltip();
    return;
  }
  showCustomTooltip(nearest);
}

function findNearestTooltipPoint(mouseX, mouseY) {
  var xScale = chart.scales["x-axis-0"];
  var yScale = chart.scales["y-axis-0"];
  var best = null;
  var maxDistance = 24;
  for (var i = 0; i < chart.data.datasets.length; i++) {
    var dataset = chart.data.datasets[i];
    if (dataset.hidden || dataset.role !== "line") {
      continue;
    }
    var previous = null;
    for (var j = 0; j < dataset.data.length; j++) {
      var point = dataset.data[j];
      if (!finiteNumber(point.x) || !finiteNumber(point.y)) {
        previous = null;
        continue;
      }
      var pointX = xScale.getPixelForValue(point.x);
      var pointY = yScale.getPixelForValue(point.y);
      var candidate = nearestPointCandidate(mouseX, mouseY, pointX, pointY, point.x, point.y);
      if (previous) {
        var segment = nearestSegmentCandidate(mouseX, mouseY, previous, {
          pixelX: pointX,
          pixelY: pointY,
          x: point.x,
          y: point.y,
        });
        if (segment.distance < candidate.distance) {
          candidate = segment;
        }
      }
      var distance = candidate.distance;
      if (distance <= maxDistance && (!best || distance < best.distance)) {
        best = {
          color: dataset.borderColor || dataset.backgroundColor || "#1a73e8",
          x: candidate.x,
          y: candidate.y,
          pixelX: candidate.pixelX,
          pixelY: candidate.pixelY,
          distance: distance,
        };
      }
      previous = {
        pixelX: pointX,
        pixelY: pointY,
        x: point.x,
        y: point.y,
      };
    }
  }
  return best;
}

function nearestPointCandidate(mouseX, mouseY, pointX, pointY, valueX, valueY) {
  var dx = mouseX - pointX;
  var dy = mouseY - pointY;
  return {
    x: valueX,
    y: valueY,
    pixelX: pointX,
    pixelY: pointY,
    distance: Math.sqrt(dx * dx + dy * dy),
  };
}

function nearestSegmentCandidate(mouseX, mouseY, start, end) {
  var dx = end.pixelX - start.pixelX;
  var dy = end.pixelY - start.pixelY;
  var lengthSquared = dx * dx + dy * dy;
  if (!lengthSquared) {
    return nearestPointCandidate(mouseX, mouseY, start.pixelX, start.pixelY, start.x, start.y);
  }
  var t = ((mouseX - start.pixelX) * dx + (mouseY - start.pixelY) * dy) / lengthSquared;
  t = Math.max(0, Math.min(1, t));
  var pixelX = start.pixelX + t * dx;
  var pixelY = start.pixelY + t * dy;
  return nearestPointCandidate(
    mouseX,
    mouseY,
    pixelX,
    pixelY,
    start.x + t * (end.x - start.x),
    start.y + t * (end.y - start.y)
  );
}

function showCustomTooltip(point) {
  var tooltip = document.getElementById("chartTooltip");
  var wrap = document.getElementById("canvasWrap");
  if (!tooltip || !wrap) {
    return;
  }
  tooltip.innerHTML =
    '<span class="tooltipColor" style="background-color:' + escapeHtml(point.color) + '"></span>' +
    '<div class="tooltipLine">X: ' + escapeHtml(formatNumber(point.x)) + "</div>" +
    '<div class="tooltipLine">Y: ' + escapeHtml(formatNumber(point.y)) + "</div>";
  tooltip.style.display = "block";
  setTooltipPosition(tooltip, wrap, point.pixelX + 12, point.pixelY + 12);
}

function hideCustomTooltip() {
  var tooltip = document.getElementById("chartTooltip");
  if (tooltip) {
    tooltip.style.display = "none";
  }
}

function setTooltipPosition(tooltip, wrap, left, top) {
  var maxLeft = wrap.clientWidth - tooltip.offsetWidth - 4;
  var maxTop = wrap.clientHeight - tooltip.offsetHeight - 4;
  tooltip.style.left = Math.max(4, Math.min(left, maxLeft)) + "px";
  tooltip.style.top = Math.max(4, Math.min(top, maxTop)) + "px";
}

function setupRangeSliders() {
  for (var i = 0; i < sliderIds.length; i++) {
    var slider = document.getElementById(sliderIds[i]);
    if (!slider) {
      continue;
    }
    slider.addEventListener("input", applySliderRange);
  }
  window.addEventListener("resize", function () {
    syncSlidersFromChart();
  });
}

function addLineSeries(name, data, color) {
  var groupId = nextGroupId();
  var lineColor = color || "#0067A5";
  chart.data.datasets.push({
    label: name,
    data: toLineData(data),
    borderColor: lineColor,
    backgroundColor: lineColor,
    borderWidth: 2,
    fill: false,
    pointRadius: 0,
    pointHoverRadius: 3,
    spanGaps: false,
    groupId: groupId,
    legendLabel: name,
    legendColor: lineColor,
    role: "line",
  });
}

function addLineSeriesError(name, data, color) {
  var groupId = nextGroupId();
  var strokeColor = color || "#0067A5";
  var rangeColor = transparentColor(strokeColor, 0.25);

  chart.data.datasets.push({
    label: name + " Lower Range",
    data: toRangeData(data, "lowerError"),
    borderColor: rangeColor,
    backgroundColor: rangeColor,
    borderWidth: 0,
    fill: false,
    pointRadius: 0,
    spanGaps: false,
    groupId: groupId,
    role: "range",
    hiddenFromLegend: true,
  });
  chart.data.datasets.push({
    label: name + " Range",
    data: toRangeData(data, "upperError"),
    borderColor: rangeColor,
    backgroundColor: rangeColor,
    borderWidth: 0,
    fill: "-1",
    pointRadius: 0,
    spanGaps: false,
    groupId: groupId,
    role: "range",
    hiddenFromLegend: true,
  });
  chart.data.datasets.push({
    label: name,
    data: toLineData(data),
    borderColor: strokeColor,
    backgroundColor: strokeColor,
    borderWidth: 2,
    fill: false,
    pointRadius: 0,
    pointHoverRadius: 3,
    spanGaps: false,
    groupId: groupId,
    legendLabel: name,
    legendColor: strokeColor,
    role: "line",
  });
}

function toLineData(data) {
  var result = [];
  data = data || [];
  for (var i = 0; i < data.length; i++) {
    result.push({
      x: Number(data[i].wavelength),
      y: numericOrNull(data[i].value),
    });
  }
  return result;
}

function toRangeData(data, key) {
  var result = [];
  data = data || [];
  for (var i = 0; i < data.length; i++) {
    result.push({
      x: Number(data[i].wavelength),
      y: numericOrNull(data[i][key]),
    });
  }
  return result;
}

function numericOrNull(value) {
  if (value === null || value === undefined || value === "") {
    return null;
  }
  var numeric = Number(value);
  return finiteNumber(numeric) ? numeric : null;
}

function rebuildRanges() {
  var xMin = Infinity;
  var xMax = -Infinity;
  var yMin = Infinity;
  var yMax = -Infinity;
  for (var i = 0; i < chart.data.datasets.length; i++) {
    var dataset = chart.data.datasets[i];
    for (var j = 0; j < dataset.data.length; j++) {
      var point = dataset.data[j];
      if (finiteNumber(point.x)) {
        xMin = Math.min(xMin, point.x);
        xMax = Math.max(xMax, point.x);
      }
      if (!dataset.hidden && finiteNumber(point.y)) {
        yMin = Math.min(yMin, point.y);
        yMax = Math.max(yMax, point.y);
      }
    }
  }
  fullXRange = isFinite(xMin) && isFinite(xMax) ? { min: xMin, max: xMax } : null;
  fullYRange = isFinite(yMin) && isFinite(yMax) ? paddedRange(yMin, yMax) : null;
}

function autoZoom() {
  if (!chart || !fullXRange) {
    return;
  }
  var xTicks = chart.options.scales.xAxes[0].ticks || {};
  if (!finiteNumber(xTicks.min) || !finiteNumber(xTicks.max)) {
    xTicks.min = fullXRange.min;
    xTicks.max = fullXRange.max;
  }
  chart.options.scales.xAxes[0].ticks = xTicks;

  if (manualYAxisRange) {
    return;
  }

  var yMin = Infinity;
  var yMax = -Infinity;
  for (var i = 0; i < chart.data.datasets.length; i++) {
    var dataset = chart.data.datasets[i];
    if (dataset.hidden) {
      continue;
    }
    for (var j = 0; j < dataset.data.length; j++) {
      var point = dataset.data[j];
      if (point.x >= xTicks.min && point.x <= xTicks.max && finiteNumber(point.y)) {
        yMin = Math.min(yMin, point.y);
        yMax = Math.max(yMax, point.y);
      }
    }
  }

  var yTicks = chart.options.scales.yAxes[0].ticks || {};
  if (isFinite(yMin) && isFinite(yMax)) {
    var range = paddedRange(yMin, yMax);
    yTicks.min = range.min;
    yTicks.max = range.max;
  } else if (fullYRange) {
    yTicks.min = fullYRange.min;
    yTicks.max = fullYRange.max;
  }
  chart.options.scales.yAxes[0].ticks = yTicks;
}

function clearChart() {
  if (!chart) {
    return;
  }
  chart.data.datasets = [];
  datasetsByGroup = {};
  fullXRange = null;
  fullYRange = null;
  manualYAxisRange = false;
  chart.options.scales.xAxes[0].ticks = {};
  chart.options.scales.yAxes[0].ticks = {};
  updateLegend();
  chart.update(0);
  syncSlidersFromChart();
}

function clearChartZoom() {
  if (!chart) {
    return;
  }
  manualYAxisRange = false;
  var xTicks = {};
  var yTicks = {};
  if (fullXRange) {
    xTicks.min = fullXRange.min;
    xTicks.max = fullXRange.max;
  }
  if (fullYRange) {
    yTicks.min = fullYRange.min;
    yTicks.max = fullYRange.max;
  }
  chart.options.scales.xAxes[0].ticks = xTicks;
  chart.options.scales.yAxes[0].ticks = yTicks;
  autoZoom();
  chart.update(0);
  syncSlidersFromChart();
}

function setAxisRange(xMin, xMax, yMin, yMax) {
  if (!chart) {
    return;
  }
  var xTicks = chart.options.scales.xAxes[0].ticks || {};
  var yTicks = chart.options.scales.yAxes[0].ticks || {};
  if (xMin !== null && xMax !== null && xMin < xMax) {
    xTicks.min = Number(xMin);
    xTicks.max = Number(xMax);
  }
  if (yMin !== null && yMax !== null && yMin < yMax) {
    manualYAxisRange = true;
    yTicks.min = Number(yMin);
    yTicks.max = Number(yMax);
  } else {
    manualYAxisRange = false;
    chart.options.scales.xAxes[0].ticks = xTicks;
    autoZoom();
    chart.update(0);
    syncSlidersFromChart();
    return;
  }
  chart.options.scales.xAxes[0].ticks = xTicks;
  chart.options.scales.yAxes[0].ticks = yTicks;
  chart.update(0);
  syncSlidersFromChart();
}

function updateLegend() {
  var legend = document.getElementById("legend");
  if (!legend || !chart) {
    return;
  }
  legend.innerHTML = "";
  datasetsByGroup = {};
  for (var i = 0; i < chart.data.datasets.length; i++) {
    var dataset = chart.data.datasets[i];
    if (!dataset.groupId) {
      continue;
    }
    if (!datasetsByGroup[dataset.groupId]) {
      datasetsByGroup[dataset.groupId] = [];
    }
    datasetsByGroup[dataset.groupId].push(dataset);
  }

  for (var j = 0; j < chart.data.datasets.length; j++) {
    var legendDataset = chart.data.datasets[j];
    if (legendDataset.hiddenFromLegend) {
      continue;
    }
    appendLegendItem(legend, legendDataset);
  }
}

function appendLegendItem(legend, dataset) {
  var label = document.createElement("label");
  label.className = "legendItem";
  var checkbox = document.createElement("input");
  checkbox.type = "checkbox";
  checkbox.checked = !dataset.hidden;
  checkbox.addEventListener("change", function () {
    var group = datasetsByGroup[dataset.groupId] || [dataset];
    for (var i = 0; i < group.length; i++) {
      group[i].hidden = !checkbox.checked;
    }
    manualYAxisRange = false;
    rebuildRanges();
    autoZoom();
    chart.update(0);
    syncSlidersFromChart();
  });
  var swatch = document.createElement("span");
  swatch.className = "legendSwatch";
  swatch.style.backgroundColor = dataset.legendColor || dataset.borderColor;
  var text = document.createElement("span");
  text.textContent = dataset.legendLabel || dataset.label;
  label.appendChild(checkbox);
  label.appendChild(swatch);
  label.appendChild(text);
  legend.appendChild(label);
}

function zoomScale(axisId, centerValue, factor) {
  var ticks = axisId === "x" ? chart.options.scales.xAxes[0].ticks : chart.options.scales.yAxes[0].ticks;
  var scale = axisId === "x" ? chart.scales["x-axis-0"] : chart.scales["y-axis-0"];
  var currentMin = finiteNumber(ticks.min) ? ticks.min : scale.min;
  var currentMax = finiteNumber(ticks.max) ? ticks.max : scale.max;
  ticks.min = centerValue - (centerValue - currentMin) * factor;
  ticks.max = centerValue + (currentMax - centerValue) * factor;
}

function applySliderRange() {
  if (!chart || !fullXRange || !fullYRange) {
    return;
  }
  var xMinSlider = document.getElementById("xMinSlider");
  var xMaxSlider = document.getElementById("xMaxSlider");
  var yMinSlider = document.getElementById("yMinSlider");
  var yMaxSlider = document.getElementById("yMaxSlider");
  var xMin = Number(xMinSlider.value);
  var xMax = Number(xMaxSlider.value);
  var yMin = Number(yMinSlider.value);
  var yMax = Number(yMaxSlider.value);

  if (xMin > xMax) {
    var tmpX = xMin;
    xMin = xMax;
    xMax = tmpX;
  }
  if (yMin > yMax) {
    var tmpY = yMin;
    yMin = yMax;
    yMax = tmpY;
  }

  chart.options.scales.xAxes[0].ticks = { min: xMin, max: xMax };
  chart.options.scales.yAxes[0].ticks = { min: yMin, max: yMax };
  manualYAxisRange = true;
  chart.update(0);
  updateRangeFills();
}

function syncSlidersFromChart() {
  updateSliderBounds("x", fullXRange);
  updateSliderBounds("y", fullYRange);
  updateVerticalSliderWidth();
  if (!fullXRange || !fullYRange) {
    updateRangeFills();
    return;
  }

  var xTicks = chart.options.scales.xAxes[0].ticks || {};
  var yTicks = chart.options.scales.yAxes[0].ticks || {};
  setSliderValue("xMinSlider", finiteNumber(xTicks.min) ? xTicks.min : fullXRange.min);
  setSliderValue("xMaxSlider", finiteNumber(xTicks.max) ? xTicks.max : fullXRange.max);
  setSliderValue("yMinSlider", finiteNumber(yTicks.min) ? yTicks.min : fullYRange.min);
  setSliderValue("yMaxSlider", finiteNumber(yTicks.max) ? yTicks.max : fullYRange.max);
  updateRangeFills();
}

function updateSliderBounds(axisId, range) {
  var minSlider = document.getElementById(axisId + "MinSlider");
  var maxSlider = document.getElementById(axisId + "MaxSlider");
  if (!minSlider || !maxSlider) {
    return;
  }
  if (!range) {
    minSlider.disabled = true;
    maxSlider.disabled = true;
    return;
  }
  var step = Math.abs(range.max - range.min) / 1000;
  if (!finiteNumber(step) || step === 0) {
    step = 0.000001;
  }
  minSlider.min = range.min;
  minSlider.max = range.max;
  minSlider.step = step;
  maxSlider.min = range.min;
  maxSlider.max = range.max;
  maxSlider.step = step;
  minSlider.disabled = false;
  maxSlider.disabled = false;
}

function setSliderValue(id, value) {
  var slider = document.getElementById(id);
  if (slider && finiteNumber(value)) {
    slider.value = value;
  }
}

function updateRangeFills() {
  updateRangeFill("x", fullXRange);
  updateRangeFill("y", fullYRange);
}

function updateRangeFill(axisId, range) {
  var fill = document.getElementById(axisId + "RangeFill");
  var minSlider = document.getElementById(axisId + "MinSlider");
  var maxSlider = document.getElementById(axisId + "MaxSlider");
  if (!fill || !minSlider || !maxSlider || !range || minSlider.disabled || maxSlider.disabled) {
    if (fill) {
      fill.style.display = "none";
    }
    return;
  }

  var rangeSize = range.max - range.min;
  if (!finiteNumber(rangeSize) || rangeSize === 0) {
    fill.style.display = "none";
    return;
  }

  var minValue = Number(minSlider.value);
  var maxValue = Number(maxSlider.value);
  var startPercent = ((Math.min(minValue, maxValue) - range.min) / rangeSize) * 100;
  var endPercent = ((Math.max(minValue, maxValue) - range.min) / rangeSize) * 100;
  startPercent = clampPercent(startPercent);
  endPercent = clampPercent(endPercent);

  fill.style.display = "block";
  if (axisId === "x") {
    fill.style.left = startPercent + "%";
    fill.style.width = (endPercent - startPercent) + "%";
    fill.style.bottom = "";
    fill.style.height = "";
  } else {
    fill.style.bottom = startPercent + "%";
    fill.style.height = (endPercent - startPercent) + "%";
    fill.style.left = "";
    fill.style.width = "";
  }
}

function updateVerticalSliderWidth() {
  var track = document.getElementById("yRangeTrack");
  if (!track) {
    return;
  }
  var width = track.clientHeight;
  if (!width) {
    return;
  }
  var minSlider = document.getElementById("yMinSlider");
  var maxSlider = document.getElementById("yMaxSlider");
  if (minSlider) {
    minSlider.style.width = width + "px";
  }
  if (maxSlider) {
    maxSlider.style.width = width + "px";
  }
}

function clampPercent(value) {
  if (!finiteNumber(value)) {
    return 0;
  }
  return Math.max(0, Math.min(100, value));
}

function panScale(axisId, deltaPixel) {
  var ticks = axisId === "x" ? chart.options.scales.xAxes[0].ticks : chart.options.scales.yAxes[0].ticks;
  var scale = axisId === "x" ? chart.scales["x-axis-0"] : chart.scales["y-axis-0"];
  var size = axisId === "x" ? scale.width : scale.height;
  var start = scale.getValueForPixel(0);
  var end = scale.getValueForPixel(size);
  var unitsPerPixel = (end - start) / size;
  var delta = -deltaPixel * unitsPerPixel;
  if (axisId === "y") {
    delta = -delta;
  }
  var currentMin = finiteNumber(ticks.min) ? ticks.min : scale.min;
  var currentMax = finiteNumber(ticks.max) ? ticks.max : scale.max;
  ticks.min = currentMin + delta;
  ticks.max = currentMax + delta;
}

function paddedRange(min, max) {
  if (min === max) {
    var singlePad = Math.abs(min || 1) * 0.05;
    return { min: min - singlePad, max: max + singlePad };
  }
  var pad = (max - min) * 0.05;
  return { min: min - pad, max: max + pad };
}

function nextGroupId() {
  return "group_" + chart.data.datasets.length + "_" + new Date().getTime();
}

function transparentColor(color, alpha) {
  if (!color || color.charAt(0) !== "#") {
    return color || "rgba(0, 103, 165, " + alpha + ")";
  }
  var hex = color.slice(1);
  var r = parseInt(hex.slice(0, 2), 16);
  var g = parseInt(hex.slice(2, 4), 16);
  var b = parseInt(hex.slice(4, 6), 16);
  return "rgba(" + r + ", " + g + ", " + b + ", " + alpha + ")";
}

function formatNumber(value) {
  return finiteNumber(value) ? Number(value).toPrecision(6) : "";
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, function (character) {
    return {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[character];
  });
}

function finiteNumber(value) {
  return typeof value === "number" && isFinite(value);
}
