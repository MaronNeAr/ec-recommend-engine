"use strict";

const byId = (id) => document.getElementById(id);
const ui = {
  dataset: byId("dataset-status"), error: byId("app-error"), form: byId("session-form"),
  user: byId("user-select"), seed: byId("seed-input"), left: byId("left-algorithm"),
  right: byId("right-algorithm"), reset: byId("reset-button"), step: byId("session-step"),
  progress: byId("session-progress"), clicks: byId("session-clicks"), remaining: byId("session-remaining"),
  feedback: byId("session-feedback"), overlap: byId("ranking-overlap"), rankings: byId("rankings"),
  fatigue: byId("fatigue-grid"),
  trainingContext: byId("training-context"), canvas: byId("training-chart"), legend: byId("chart-legend"),
  range: byId("training-range"), position: byId("training-position"), play: byId("play-button"),
};

const metricButtons = [...document.querySelectorAll("[data-metric]")];
const modelColors = {actor_critic: "#1855a3", ppo: "#a64a17", trpo: "#087761"};
const modelDashes = {actor_critic: [], ppo: [7, 4], trpo: [8, 4, 2, 4]};
const categoryColors = ["#247f78", "#5075b8", "#a26929", "#8657a4", "#c0665a", "#427e9d", "#79863a", "#9a5771"];
const metrics = {
  mean_episode_return: {label: "平均回报", unit: "次 / 会话", digits: 2},
  mean_policy_entropy: {label: "策略熵", unit: "nat", digits: 2},
};
const formatInteger = new Intl.NumberFormat("zh-CN");

let config, session, training;
let busy = false;
let playTimer = null;
let chartMetric = "mean_episode_return";

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

async function requestJson(path, body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  if (!response.headers.get("content-type")?.includes("application/json")) {
    throw new Error(`服务返回意外响应（${response.status}）`);
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `请求失败（${response.status}）`);
  return data;
}

function categoryColor(category) {
  const index = config.categories.indexOf(category);
  return categoryColors[(index + categoryColors.length) % categoryColors.length];
}

function markCategory(node, category) {
  node.style.setProperty("--category-color", categoryColor(category));
  return node;
}

function setError(message) {
  ui.error.textContent = message;
  ui.error.hidden = !message;
}

function setBusy(value) {
  busy = value;
  for (const control of [ui.user, ui.seed, ui.left, ui.right, ui.reset]) control.disabled = value;
  for (const button of ui.rankings.querySelectorAll(".expose-button")) button.disabled = value;
  ui.rankings.setAttribute("aria-busy", String(value));
}

function syncAlgorithmChoices() {
  for (const [menu, other] of [[ui.left, ui.right], [ui.right, ui.left]]) {
    for (const option of menu.options) option.disabled = option.value === other.value;
  }
}

function distributionView(distribution) {
  const chart = element("div", "category-distribution");
  chart.append(element("h4", "", "Top-5 品类分布"));
  const bar = element("div", "distribution-bar");
  bar.setAttribute("aria-hidden", "true");
  const legend = element("div", "distribution-legend");
  const counts = distribution.filter(({count}) => count > 0);
  const total = counts.reduce((sum, {count}) => sum + count, 0);
  for (const {category, count} of counts) {
    const segment = markCategory(element("span", "distribution-segment"), category);
    segment.style.flexGrow = count;
    segment.style.width = `${100 * count / total}%`;
    bar.append(segment);
    const key = markCategory(element("span", "distribution-key"), category);
    key.append(element("span", "color-dot"), element("span", "", `${category} ${count} 件`));
    legend.append(key);
  }
  chart.append(bar, legend);
  return chart;
}

function recommendationRow(item, index) {
  const row = element("li", "recommendation-row");
  const rank = element("span", "rank-number", `${index + 1}`);
  rank.setAttribute("aria-hidden", "true");
  const info = element("div", "product-info");
  const title = element("span", "product-title", item.title);
  title.title = item.title;
  const meta = element("div", "product-meta");
  const tag = markCategory(element("span", "category-tag", item.category), item.category);
  meta.append(tag, element("span", "", item.item_id));
  info.append(title, meta);
  const actions = element("div", "recommendation-actions");
  const probability = element("span", "click-probability", `${(100 * item.probability).toFixed(1)}%`);
  probability.title = "仿真点击概率";
  probability.setAttribute("aria-label", `仿真点击概率 ${probability.textContent}`);
  const button = element("button", "expose-button", "曝光");
  button.type = "button";
  button.disabled = busy;
  button.setAttribute("aria-label", `曝光 ${item.title}`);
  button.addEventListener("click", () => refreshSession({expose: item.item_id}));
  actions.append(probability, button);
  row.append(rank, info, actions);
  return row;
}

function renderSession() {
  ui.step.textContent = `${session.step} / ${session.horizon}`;
  ui.progress.max = session.horizon;
  ui.progress.value = session.step;
  ui.clicks.textContent = formatInteger.format(session.clicks);
  ui.remaining.textContent = formatInteger.format(session.remaining);
  const last = session.history.at(-1);
  if (last) {
    const ending = session.terminated ? " 会话已结束，可重置后继续。" : "";
    ui.feedback.textContent = `第 ${session.step} 步 · ${last.reward ? "已点击" : "未点击"} · ${last.title}${ending}`;
  } else {
    ui.feedback.textContent = "选择任一榜单中的商品进行曝光，两份榜单会同步更新。";
  }

  const [leftRanking, rightRanking] = session.rankings;
  const rightItems = new Set(rightRanking.recommendations.map(({item_id}) => item_id));
  const sharedCount = leftRanking.recommendations.filter(({item_id}) => rightItems.has(item_id)).length;
  const listSize = Math.min(leftRanking.recommendations.length, rightRanking.recommendations.length);
  ui.overlap.hidden = listSize === 0;
  ui.overlap.textContent = listSize ? `榜单重合 ${sharedCount} / ${listSize} 件` : "";

  ui.rankings.replaceChildren(...session.rankings.map((ranking) => {
    const card = element("article", "algorithm-card panel");
    card.style.setProperty("--algorithm-color", modelColors[ranking.algorithm]);
    const heading = element("div", "algorithm-head");
    const label = element("h3", "algorithm-label");
    label.append(element("span", "algorithm-dot"), element("span", "", ranking.label));
    heading.append(label, element("span", "", "仿真点击概率"));
    card.append(heading);
    if (!ranking.recommendations.length) {
      card.append(element("p", "empty-state", "本次会话已结束。重置后查看新榜单。"));
      return card;
    }
    const rows = element("ol", "recommendations");
    rows.append(...ranking.recommendations.map(recommendationRow));
    card.append(rows, distributionView(ranking.distribution));
    return card;
  }));

  ui.fatigue.replaceChildren(...session.fatigue.map(({category, value}) => {
    const percent = Math.round(100 * value);
    const widget = markCategory(element("div", "fatigue-item"), category);
    const title = element("div", "fatigue-top");
    title.append(element("span", "", category), element("span", "", `${percent}%`));
    const track = element("div", "fatigue-track");
    track.setAttribute("role", "meter");
    track.setAttribute("aria-label", `${category}品类疲劳`);
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "100");
    track.setAttribute("aria-valuenow", String(percent));
    const fill = element("span", "fatigue-fill");
    fill.style.width = `${percent}%`;
    track.append(fill);
    widget.append(title, track);
    return widget;
  }));
}

async function refreshSession({reset = false, expose} = {}) {
  if (!config || busy || !ui.form.reportValidity()) return;
  const user_id = ui.user.value;
  const seed = Number(ui.seed.value);
  if (!Number.isSafeInteger(seed) || seed < 0) {
    setError("请使用非负整数作为会话种子。");
    return;
  }
  const algorithms = [ui.left.value, ui.right.value];
  const newUserOrSeed = session?.user_id !== user_id || session?.seed !== seed;
  const exposures = reset || newUserOrSeed ? [] : session.exposures;
  const body = {user_id, seed, algorithms, exposures};
  if (expose && !newUserOrSeed) body.expose = expose;
  const focused = document.activeElement;
  const removedExposureControl = ui.rankings.contains(focused);
  setError("");
  setBusy(true);
  try {
    session = await requestJson("/api/session", body);
    renderSession();
  } catch (error) {
    setError(`会话更新失败。${error.message}`);
    if (session) {
      ui.user.value = session.user_id;
      ui.seed.value = session.seed;
      [ui.left.value, ui.right.value] = session.rankings.map(({algorithm}) => algorithm);
      syncAlgorithmChoices();
    }
  } finally {
    setBusy(false);
    if (document.activeElement === document.body) {
      if (removedExposureControl) {
        ui.feedback.tabIndex = -1;
        ui.feedback.focus({preventScroll: true});
      } else if (ui.form.contains(focused)) {
        focused.focus({preventScroll: true});
      }
    }
  }
}

async function loadSessionControls() {
  setBusy(true);
  try {
    config = await requestJson("/api/config");
    ui.dataset.textContent = `${formatInteger.format(config.item_count)} 件商品 · ${formatInteger.format(config.user_count)} 名虚拟用户`;
    for (const {user_id, favorite_category} of config.users) {
      ui.user.add(new Option(`${user_id} · ${favorite_category}`, user_id));
    }
    for (const {id, label} of config.algorithms) {
      ui.left.add(new Option(label, id));
      ui.right.add(new Option(label, id));
    }
    ui.user.value = config.defaults.user_id;
    ui.seed.value = config.defaults.seed;
    [ui.left.value, ui.right.value] = config.defaults.algorithms;
    syncAlgorithmChoices();
    setBusy(false);
    await refreshSession({reset: true});
  } catch (error) {
    ui.dataset.textContent = "仿真环境加载失败";
    setError(`无法加载仿真环境。${error.message}`);
  }
}

ui.form.addEventListener("submit", (event) => {
  event.preventDefault();
  refreshSession({reset: true});
});
for (const control of [ui.left, ui.right]) {
  control.addEventListener("change", () => {
    syncAlgorithmChoices();
    refreshSession();
  });
}
ui.user.addEventListener("change", () => refreshSession({reset: true}));
ui.seed.addEventListener("change", () => refreshSession({reset: true}));

function drawChart() {
  if (!training) return;
  const canvas = ui.canvas;
  const bounds = canvas.getBoundingClientRect();
  const width = bounds.width;
  const height = bounds.height;
  if (width < 1 || height < 1) return;
  const density = Math.min(window.devicePixelRatio || 1, 2);
  const pixelsWide = Math.round(width * density);
  const pixelsHigh = Math.round(height * density);
  if (canvas.width !== pixelsWide || canvas.height !== pixelsHigh) {
    canvas.width = pixelsWide;
    canvas.height = pixelsHigh;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(density, 0, 0, density, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.font = '12px system-ui, "PingFang SC", sans-serif';

  const left = 40;
  const right = width - 18;
  const top = 12;
  const bottom = height - 30;
  const points = training.series[0].points;
  const total = points.length;
  const position = Number(ui.range.value) - 1;
  const rangeStep = chartMetric === "mean_episode_return" ? 2 : 0.5;
  const values = training.series.flatMap((series) => series.points.map((p) => p[chartMetric]));
  const min = Math.floor(Math.min(...values) / rangeStep) * rangeStep;
  const max = Math.ceil(Math.max(...values) / rangeStep) * rangeStep || rangeStep;
  const x = (index) => left + (right - left) * index / Math.max(1, total - 1);
  const y = (value) => bottom - (bottom - top) * (value - min) / Math.max(rangeStep, max - min);

  ctx.lineWidth = 1;
  ctx.strokeStyle = "#dee7e5";
  ctx.fillStyle = "#526764";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let tick = min; tick <= max; tick += rangeStep) {
    const row = y(tick);
    ctx.beginPath();
    ctx.moveTo(left, row);
    ctx.lineTo(right, row);
    ctx.stroke();
    ctx.fillText(tick.toString(), left - 8, row);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const intervals = width < 420 ? 3 : 5;
  for (let step = 0; step <= intervals; step += 1) {
    const index = Math.round(step * (total - 1) / intervals);
    ctx.fillText(String(points[index].update), x(index), bottom + 8);
  }

  if (position < total - 1) {
    ctx.strokeStyle = "#a3b4af";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(x(position), top);
    ctx.lineTo(x(position), bottom);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  for (const series of training.series) {
    const color = modelColors[series.algorithm];
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2.4;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.setLineDash(modelDashes[series.algorithm]);
    ctx.beginPath();
    ctx.moveTo(x(0), y(series.points[0][chartMetric]));
    for (let index = 1; index <= position; index += 1) {
      ctx.lineTo(x(index), y(series.points[index][chartMetric]));
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(x(position), y(series.points[position][chartMetric]), 3.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

function renderTraining() {
  if (!training) return;
  const index = Number(ui.range.value) - 1;
  const points = training.series[0].points;
  const point = points[index];
  const metric = metrics[chartMetric];
  ui.position.textContent = `第 ${point.update} / ${points.at(-1).update} 次更新 · ${formatInteger.format(point.environment_steps)} 步`;
  ui.range.setAttribute("aria-valuetext", `第 ${point.update} 次更新`);
  ui.canvas.setAttribute("aria-label", `${metric.label}训练曲线，当前第 ${point.update} 次更新`);
  ui.legend.replaceChildren(...training.series.map((series) => {
    const key = element("span", "chart-key");
    key.style.setProperty("--algorithm-color", modelColors[series.algorithm]);
    const value = series.points[index][chartMetric].toFixed(metric.digits);
    key.append(element("span", "chart-key-dot"), element("span", "", series.label),
      element("strong", "chart-key-value", `${value} ${metric.unit}`));
    return key;
  }));
  drawChart();
}

function stopPlayback() {
  window.clearInterval(playTimer);
  playTimer = null;
  ui.play.textContent = "播放";
  ui.play.setAttribute("aria-pressed", "false");
}

ui.play.addEventListener("click", () => {
  if (!training) return;
  if (playTimer !== null) {
    stopPlayback();
    return;
  }
  if (ui.range.value === ui.range.max) ui.range.value = 1;
  if (ui.range.max === "1") return;
  ui.play.textContent = "暂停";
  ui.play.setAttribute("aria-pressed", "true");
  renderTraining();
  playTimer = window.setInterval(() => {
    ui.range.stepUp();
    renderTraining();
    if (ui.range.value === ui.range.max) stopPlayback();
  }, 85);
});
ui.range.addEventListener("input", () => {
  stopPlayback();
  renderTraining();
});
for (const button of metricButtons) {
  button.addEventListener("click", () => {
    chartMetric = button.dataset.metric;
    for (const choice of metricButtons) choice.setAttribute("aria-pressed", String(choice === button));
    renderTraining();
  });
}

async function loadTraining() {
  const controls = [ui.range, ui.play, ...metricButtons];
  for (const control of controls) control.disabled = true;
  try {
    training = await requestJson("/api/training");
    ui.trainingContext.textContent = `${training.seed_count} 个训练种子 · ${training.window} 次更新移动平均`;
    ui.range.min = 1;
    ui.range.max = training.series[0].points.length;
    ui.range.value = ui.range.max;
    for (const control of controls) control.disabled = false;
    new ResizeObserver(drawChart).observe(ui.canvas);
    renderTraining();
  } catch (error) {
    ui.trainingContext.textContent = `无法加载训练数据。${error.message}`;
  }
}

loadSessionControls();
loadTraining();
