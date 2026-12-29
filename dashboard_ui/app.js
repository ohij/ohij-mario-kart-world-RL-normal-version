"use strict";

const $ = (id) => document.getElementById(id);
const state = { rows: [], metrics: [], actions: [], offset: 0, index: 0, key: "", generation: 0 };
const policy = { random: "무작위 탐색", greedy: "신경망 최대 Q", prefix: "저장 경로 재생", hold: "입력 중립" };
const reasons = {
  scored: "보상 계산 완료", finish_credit: "이전 완주 행동에 보상 반영", hold: "중립 입력",
  penalty_only: "패널티만 반영 · 진행도 미검증", incident_credit: "직전 주행 행동에 패널티 반영",
  penalty_unpaired: "에피소드에 패널티 반영 · 학습 전이 미확인",
  offroad: "오프로드", rescue: "김수한무 복구",
  fade: "주행 중 암전", return_waiting_for_hud: "복귀 HUD 확인 중",
  return_verified: "같은 랩·타이머 복귀 확인", fade_and_return: "암전·HUD 복귀·이미지 일치",
  fade_and_stable_marker: "암전·HUD 복귀·정차 위치·복구 이미지 확인",
  template: "복구 이미지 일치", scan: "일반 스캔", inactive: "스캔 대상 아님",
  prior_progress_missing: "직전 진행도 검증 실패", next_progress_missing: "이후 진행도 검증 실패",
  frame_gap: "관측 간격 초과", ok: "검증 통과", hud: "타이머 또는 랩 인식 실패",
  marker: "미니맵 마커 신뢰도 부족", clock_or_lap: "시간 또는 랩 순서 불일치",
  clock: "타이머 정지 또는 점프", jump: "마커 좌표 급변", lap_jump: "랩 경계 불일치",
  off_map_or_jump: "트랙 경로와 위치 불일치", ambiguous: "겹치는 경로로 진행도 불확실",
  start: "출발 랩 미확인", ready: "출발 대기", running: "주행 중", unknown: "인식 불확실",
  limit: "에피소드 시간 제한", finish: "완주", game_timeout: "게임 시간 제한", hud_timeout: "HUD 인식 시간 초과",
};
const video = $("video");
const fmt = (v, n = 3) => Number.isFinite(v) ? v.toFixed(n) : "—";
const signed = (v) => Number.isFinite(v) ? (v > 0 ? "+" : "") + v.toFixed(4) : "—";
const pct = (v) => Number.isFinite(v) ? (v * 100).toFixed(2) + "%" : "—";
const yesNo = (v) => typeof v === "boolean" ? (v ? "예" : "아니요") : "—";
const text = (id, value) => { $(id).textContent = value ?? "—"; };
const label = (value) => reasons[value] ?? value ?? "—";
const stamp = (id) => id ? new Date(Number(BigInt(id) / 1000000n)).toLocaleString("ko-KR", {hour12: false}) : "";
const steering = (x) => x === 128 ? "중앙" : x < 128 ? "왼쪽" : "오른쪽";

function query(includeEpisode = false) {
  const data = {group: $("group").value, view: $("view").value};
  if ($("session").value) data.session = $("session").value;
  if (includeEpisode && $("episode").value) data.episode = $("episode").value;
  return new URLSearchParams(data);
}

async function get(path, params) {
  const response = await fetch(path + "?" + params, {cache: "no-store", signal: AbortSignal.timeout(4000)});
  if (!response.ok) throw new Error("HTTP " + response.status);
  return response.json();
}

function options(id, items, value, describe) {
  const el = $(id);
  if (el.options.length === items.length && items.every((item, i) => el.options[i].value === item)) {
    el.value = value ?? "";
    return;
  }
  el.replaceChildren(...items.map((item) => new Option(describe(item), item)));
  el.value = value ?? "";
}

function facts(id, items) {
  $(id).replaceChildren(...items.flatMap(([name, value]) => {
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = name;
    dd.textContent = value ?? "—";
    return [dt, dd];
  }));
}

function actionName(index) {
  if (index == null) return "중립";
  const action = state.actions[index];
  if (!action) return "#" + index;
  return (action[0].join("+") || "버튼 없음") + " · " + steering(action[1]) +
    (action[2] ? " · " + action[2] + "ms" : "");
}

function clearEpisode(key) {
  Object.assign(state, { key, rows: [], offset: 0, index: 0, summary: null, failure: null, preview: null, video: false });
  video.removeAttribute("src");
  video.load();
  $("preview").removeAttribute("src");
  $("stack").removeAttribute("src");
}

async function refresh() {
  const generation = state.generation;
  const following = $("follow").checked;
  const now = Date.now();
  if (!state.catalogAt || now - state.catalogAt > 1800) {
    const catalogParams = query();
    if (following) catalogParams.delete("session");
    const catalog = await get("/api/catalog", catalogParams);
    if (generation !== state.generation) return;
    if ($("session").value !== catalog.session) state.metrics = [];
    options("session", catalog.sessions, catalog.session, stamp);
    const previous = $("episode").value;
    const episodeId = following || !catalog.episodes.includes(previous) ? catalog.episodes[0] : previous;
    options("episode", catalog.episodes, episodeId, stamp);
    state.actions = catalog.actions;
    state.catalogAt = now;
    if (catalog.session) state.metrics = await get("/api/metrics", query());
    if (generation !== state.generation) return;
  }

  const selection = query(true);
  const token = selection.get("episode");
  const key = token ? selection.toString() : "";
  if (key !== state.key) clearEpisode(key);
  if (token) {
    const params = new URLSearchParams(selection);
    params.set("offset", state.offset);
    const result = await get("/api/episode", params);
    if (generation !== state.generation) return;
    let total = state.rows.at(-1)?.cumulative ?? 0;
    for (const row of result.rows) {
      total += row.reward ?? 0;
      row.cumulative = total;
      state.rows.push(row);
    }
    state.offset = result.offset;
    state.summary = result.summary;
    state.failure = result.failure;
    state.video = result.video;
    state.active = result.active;
    if ($("follow").checked) {
      state.index = Math.max(0, state.rows.length - 1);
      if (!result.summary && !result.failure) {
        const preview = await get("/api/preview", query());
        if (generation !== state.generation) return;
        if (preview?.episode === token) state.preview = preview;
      }
    }
    if (result.video && !video.getAttribute("src")) {
      $("original").href = "/api/video?" + key;
      video.src = $("original").href + "&browser=1";
    }
    if (!result.video && video.getAttribute("src")) {
      video.removeAttribute("src");
      video.load();
    }
  }
  text("connection", !token ? "연결됨 · 기록 대기" : state.failure ? "오류 기록" :
    state.summary ? "저장된 기록" : state.active ? "주행 기록 수신 중" : "새 행동 기록 대기 중");
  render();
}

function showVideo() {
  const live = $("follow").checked && !state.summary && !state.failure && state.preview;
  const sampled = state.preview && state.preview.index === state.index;
  const showStill = live || (!state.video && sampled);
  $("original").hidden = !state.video;
  video.hidden = !state.video || Boolean(live) || Boolean(video.error);
  $("preview").hidden = !showStill;
  $("stack-wrap").hidden = !showStill;
  $("no-video").hidden = showStill || !video.hidden;
  if (showStill) {
    $("preview").src = "data:image/jpeg;base64," + state.preview.jpeg;
    $("stack").src = "data:image/jpeg;base64," + state.preview.inputs;
    text("video-label", "캡처 " + fmt(state.preview.elapsed, 2) + "초 · 행동 #" + (state.preview.index + 1));
  } else {
    text("video-label", state.video ? "저장된 MP4" : "");
  }
  text("no-video", video.error ? "브라우저 재생 실패 · 원본 MP4를 열어 확인할 수 있습니다." :
    "이 에피소드의 주행 화면이 없습니다.");
}

function chooseIndex(index, seek = true) {
  $("follow").checked = false;
  state.index = Math.max(0, Math.min(index, state.rows.length - 1));
  const time = state.rows[state.index]?.t;
  if (seek && state.video && Number.isFinite(video.duration) && Number.isFinite(time)) {
    video.currentTime = Math.min(time, video.duration);
  }
  render();
}

function showQ(row) {
  const values = row?.trace?.q_values;
  const container = $("q-values");
  if (!values?.some(Number.isFinite)) {
    text("q-note", row?.kind === "hold" ? "주행 입력 대기" : row ? "이 행동의 Q값 기록 없음" : "");
    container.replaceChildren();
    return;
  }
  const finite = values.filter(Number.isFinite);
  const best = values.indexOf(Math.max(...finite));
  const maxMagnitude = Math.max(...finite.map(Math.abs), 0.00001);
  text("q-note", "최대 Q #" + best + " · 실제 " + (row.action ?? "중립"));
  container.replaceChildren(...values.map((value, index) => {
    const item = document.createElement("div");
    const name = document.createElement("span");
    const bar = document.createElement("progress");
    const amount = document.createElement("strong");
    item.className = "q-row";
    item.classList.toggle("best", index === best);
    item.classList.toggle("chosen", index === row.action);
    name.textContent = "#" + index + " " + actionName(index);
    if (index === best || index === row.action) {
      name.title = [index === best ? "신경망 최대 Q" : "", index === row.action ? "실제 전송" : ""].filter(Boolean).join(" / ");
    }
    bar.max = maxMagnitude;
    bar.value = Math.abs(value ?? 0);
    bar.setAttribute("aria-label", name.textContent + " Q값 절댓값");
    amount.textContent = signed(value);
    item.append(name, bar, amount);
    return item;
  }));
}

function displayRow(row) {
  const trace = row?.trace;
  const action = row?.action == null ? null : state.actions[row.action];
  const receipt = row?.receipt;
  const bytes = receipt?.report_hex?.match(/.{2}/g)?.map((s) => parseInt(s, 16));
  const buttons = bytes?.length >= 9 ? ["B", "A", "R"].filter(
    (name) => (bytes[2] & {B: 2, A: 4, R: 32}[name]) !== 0
  ) : action?.[0] ?? [];
  const axis = bytes?.[5] ?? action?.[1] ?? 128;
  for (const key of ["a", "b", "r"]) $("key-" + key).classList.toggle("active", buttons.includes(key.toUpperCase()));
  $("stick").style.left = (axis / 255 * 100) + "%";
  text("steering", row ? steering(axis) + " " + axis : "—");
  text("policy-kind", policy[row?.kind]);
  text("step-reward", signed(row?.reward));
  const sentMs = bytes?.length >= 9 ? bytes[0] + 256 * bytes[1] : trace?.action_ms;
  facts("control-facts", [
    ["행동 ID", row?.action ?? (row ? "중립" : "—")],
    ["모델 관측 시점", trace ? fmt(trace.policy_time, 3) + "초" : "—"],
    ["전송 시간 · 응답", receipt ? sentMs + " ms · " + fmt((receipt.finished_rx_ns - receipt.send_start_ns) / 1e6, 1) + " ms" : "—"],
    ["장치 명령 ID", receipt?.command_id], ["HID 보고서", receipt?.report_hex],
  ]);
  const parts = row?.reward_parts ?? trace?.reward_parts;
  const scoring = row?.reward_status ?? trace?.reward_status;
  const credit = row?.finish_credit_index ?? row?.penalty_credit_index;
  const evidence = row?.driving_event;
  const penaltyWithoutProgress = ["penalty_only", "incident_credit", "penalty_unpaired"].includes(scoring);
  facts("reward-facts", [
    ["보상 판정", scoring ? label(scoring) : row ? (row.reward == null ? "미계산 · 상세 사유 없음" : "계산됨") : "—"],
    ["진행도 전 → 후", penaltyWithoutProgress ? "—" : pct(trace?.reward_before ?? row?.prior) + " → " + pct(trace?.reward_after ?? row?.progress)],
    ["진행도 · 행동 비용", signed(parts?.progress) + " · " + signed(parts?.action)],
    ["완주 보너스", signed(parts?.finish)],
    ["B 버튼 패널티", signed(parts?.brake)],
    ["오프로드 패널티", signed(parts?.offroad)],
    ["김수한무 패널티", signed(parts?.rescue)],
    ["R 길게 누르기 보상", signed(parts?.r_hold)],
    ["R 연타 패널티", signed(parts?.r_repeat)],
    ["직전 R 탭과 간격", row?.r_tap_gap_ms == null ? "—" : fmt(row.r_tap_gap_ms, 1) + " ms"],
    ["보상 반영 행동", credit != null ? "#" + (credit + 1) + " · " + actionName(row.reward_action ?? trace?.reward_action) : "—"],
    ["관측 간격", row ? fmt(row.interval_ms, 1) + " ms" + (trace ? " / 상한 " + trace.max_interval_ms + " ms" : "") : "—"],
  ]);
  const marker = row?.marker;
  facts("hud-facts", [
    ["이전 → 현재 상태", trace ? label(trace.source_hud?.cue) + " → " + label(trace.hud?.cue) : "—"],
    ["랩 · 타이머", row ? (row.lap ?? "—") + " / 3 · " + (row.timer_ms == null ? "—" : fmt(row.timer_ms / 1000, 3) + "초") : "—"],
    ["타이머 숫자 오차", trace ? fmt(trace.hud?.digit_error, 4) + " / 상한 0.135" : "—"],
    ["미니맵 좌표", marker?.map_x != null ? marker.map_x + ", " + marker.map_y : "—"],
    ["마커 일치도", fmt(marker?.map_score) + (trace ? " / 하한 " + fmt(trace.min_marker_score, 2) : "")],
    ["진행도 판정", label(row?.status)],
    ["감지된 주행 이벤트", label(evidence?.kind)],
    ["미니맵 트랙 이격", evidence?.track_distance != null ? fmt(evidence.track_distance, 2) + " px" : "—"],
    ["복구 이미지 일치도", fmt(evidence?.rescue_score)],
    ["복구 판정 근거", label(evidence?.rescue_evidence ?? evidence?.rescue_phase)],
    ["복구 스캔 프레임", evidence?.rescue_frames],
    ["완주 메뉴 일치도", trace ? fmt(trace.finish_similarity) + " / 하한 0.92" : "—"],
    ["확인된 랩 · 타이머 정지", trace ? (trace.laps_seen.join(" → ") || "—") + " · " + yesNo(trace.timer_frozen) : "—"],
  ]);
  facts("learning-facts", [
    ["장치", trace?.device],
    ["리플레이에 추가", yesNo(trace?.replay_added)],
    ["기존 전이 보상 갱신", yesNo(trace?.replay_adjusted)],
    ["누적 전이", trace?.steps],
    ["옵티마이저 업데이트", trace ? trace.updates_before + " → " + trace.updates : "—"],
    ["최근 Smooth L1 손실", fmt(trace?.loss, 6)],
    ["최근 학습 배치 평균 Q", fmt(trace?.batch_mean_q, 5)],
    ["종료 · 잘림", row ? yesNo(row.terminated) + " · " + yesNo(row.truncated) : "—"],
  ]);
  showQ(row);
}

function plot(canvas, rows, xValue, left, right, cursor, invalid) {
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const pad = 44;
  const maxX = Math.max(1, xValue(rows.at(-1) ?? {}, Math.max(0, rows.length - 1)) || 0);
  const toX = (x) => pad + (width - 2 * pad) * (x / maxX);
  const top = 12, bottom = height - 20;
  const series = [[left, "#5ae2d3", pad - 6, "right"], [right, "#ffc970", width - pad + 6, "left"]];
  ctx.font = "11px system-ui";
  for (let i = 0; i <= 4; i++) {
    const y = top + (bottom - top) * i / 4;
    ctx.strokeStyle = "#2d394b";
    ctx.beginPath();
    ctx.moveTo(pad, y);
    ctx.lineTo(width - pad, y);
    ctx.stroke();
  }
  for (const [value, color, labelX, align] of series) {
    const data = rows.map(value).filter(Number.isFinite);
    if (!data.length) continue;
    const max = Math.max(0.001, ...data);
    const min = Math.min(0, ...data);
    ctx.textAlign = align;
    ctx.fillStyle = color;
    ctx.fillText(fmt(max, 2), labelX, top + 5);
    ctx.fillText(fmt(min, 2), labelX, bottom);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.7;
    ctx.beginPath();
    let open = false;
    rows.forEach((row, i) => {
      const v = value(row);
      if (!Number.isFinite(v)) { open = false; return; }
      const x = toX(xValue(row, i));
      const y = bottom - (bottom - top) * (v - min) / (max - min);
      if (open) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
      open = true;
    });
    ctx.stroke();
  }
  if (invalid) {
    ctx.fillStyle = "#fd8c95";
    rows.forEach((row, i) => {
      if (invalid(row)) ctx.fillRect(toX(xValue(row, i)), bottom + 3, 1.5, 5);
    });
  }
  if (Number.isFinite(cursor)) {
    ctx.strokeStyle = "#edf7ff";
    ctx.lineWidth = 1;
    const x = toX(xValue(rows[cursor], cursor));
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
    ctx.stroke();
  }
}

function drawCharts() {
  plot($("timeline"), state.rows, (r) => r.t, (r) => r.progress == null ? null : r.progress * 100,
    (r) => r.cumulative, state.rows.length ? state.index : null, (r) => r.action != null && r.reward == null);
  plot($("trend"), state.metrics, (_, i) => i, (r) => r.peak * 100, (r) => r.reward);
}

function addLog(container, items) {
  $(container).replaceChildren(...items.map(([cells, callback, current]) => {
    const row = document.createElement("button");
    row.type = "button";
    row.classList.toggle("current", Boolean(current));
    for (const value of cells) {
      const span = document.createElement("span");
      span.textContent = value;
      row.append(span);
    }
    row.addEventListener("click", callback);
    return row;
  }));
}

function render() {
  const row = state.rows[state.index];
  const last = state.rows.at(-1);
  const summary = state.summary;
  const decisionCount = state.rows.filter((r) => r.action != null).length;
  const scoredCount = state.rows.filter((r) => r.transition_added ?? (r.reward != null)).length;
  const trace = last?.trace;
  text("total", signed(summary?.reward ?? last?.cumulative));
  text("peak", pct(summary?.peak ?? (last ? Math.max(0, ...state.rows.map((r) => r.progress ?? 0)) : null)));
  text("coverage", pct(summary?.coverage ?? (decisionCount ? scoredCount / decisionCount : null)));
  text("epsilon", pct(row?.trace?.epsilon ?? row?.epsilon));
  const steps = summary?.steps ?? trace?.steps, updates = summary?.updates ?? trace?.updates;
  text("updates", steps == null ? "—" : steps.toLocaleString() + " · " + updates.toLocaleString());
  text("row-position", row ? "#" + (state.index + 1) + " / " + state.rows.length + " · " + fmt(row.t, 2) + "초" : "");
  $("cursor").max = Math.max(0, state.rows.length - 1);
  $("cursor").value = state.index;
  const notice = state.failure?.error ?? (summary ? label(summary.reason) :
    (!state.key ? "저장된 에피소드가 없습니다. 상세 기록은 Run_Current.cmd --telemetry로 시작하세요." :
      (last && !trace ? "기존 로그입니다. 이 에피소드에는 Q값과 상세 보상 항목이 기록되지 않았습니다." : "")));
  text("notice", notice);
  $("notice").hidden = !notice;
  showVideo();
  displayRow(row);
  drawCharts();
  const first = Math.max(0, state.index - 5);
  addLog("actions-log", state.rows.slice(first, state.index + 6).map((r, i) => [
    ["#" + (first + i + 1) + " · " + fmt(r.t, 2) + "s", actionName(r.action) + " / " + (policy[r.kind] ?? r.kind), signed(r.reward)],
    () => chooseIndex(first + i), first + i === state.index,
  ]));
  addLog("recent", state.metrics.slice(-20).reverse().map((m) => [
    [stamp(m.episode), pct(m.peak) + " · " + label(m.reason), signed(m.reward) + (m.reward_version > 1 ? " · v" + m.reward_version : "")],
    () => {
      if ([...$("episode").options].some((o) => o.value === m.episode)) {
        $("episode").value = m.episode;
        selectHistory();
      }
    },
    $("episode").value === m.episode,
  ]));
}

function selectHistory() {
  $("follow").checked = false;
  state.generation++;
  state.catalogAt = 0;
}

for (const id of ["group", "view", "session", "episode"]) {
  $(id).addEventListener("change", () => {
    if (id === "group") $("session").replaceChildren();
    if (id !== "episode") $("episode").replaceChildren();
    selectHistory();
  });
}
$("follow").addEventListener("change", () => { state.catalogAt = 0; state.generation++; });
$("cursor").addEventListener("input", (e) => chooseIndex(Number(e.target.value)));
$("prev").addEventListener("click", () => chooseIndex(state.index - 1));
$("next").addEventListener("click", () => chooseIndex(state.index + 1));
$("timeline").addEventListener("click", (event) => {
  if (!state.rows.length) return;
  const width = $("timeline").getBoundingClientRect().width;
  const time = (event.offsetX - 44) / Math.max(width - 88, 1) * state.rows.at(-1).t;
  const nearest = state.rows.reduce((best, row, i) =>
    Math.abs(row.t - time) < Math.abs(state.rows[best].t - time) ? i : best, 0);
  chooseIndex(nearest);
});
video.addEventListener("timeupdate", () => {
  if (video.paused || $("follow").checked || !state.rows.length) return;
  const next = state.rows.findIndex((row) => row.t >= video.currentTime);
  const index = next < 0 ? state.rows.length - 1 : next;
  if (index !== state.index) chooseIndex(index, false);
});
video.addEventListener("error", showVideo);
video.addEventListener("loadedmetadata", () => {
  const time = state.rows[state.index]?.t;
  if (Number.isFinite(time)) video.currentTime = Math.min(time, video.duration);
  showVideo();
});
window.addEventListener("resize", drawCharts);

async function poll() {
  try {
    await refresh();
  } catch (error) {
    text("connection", "연결 확인 중 · " + error.message);
  } finally {
    window.setTimeout(poll, 400);
  }
}
poll();
