const $ = (id) => document.getElementById(id);
let lastPayload = null;

function setBusy(on) {
  $("busy").classList.toggle("is-on", on);
  $("run").disabled = on;
}

function kpis(k) {
  k = k || {};
  $("k-workers").textContent = k.workers == null ? "—" : k.workers;
  $("k-viol").textContent = k.violations == null ? "—" : k.violations;
  $("k-ok").textContent = k.compliant == null ? "—" : k.compliant;
  $("k-rate").textContent = k.compliance_rate == null ? "—" : k.compliance_rate + "%";
}

function paint(j) {
  lastPayload = j;
  $("vis").src = j.image_jpeg || "";
  $("sum").textContent = j.summary || "";
  $("json").textContent = JSON.stringify(j.events, null, 2);
  $("explain").textContent = j.explanation || "";
  const vlm = j.vlm || {};
  const card = $("briefing-card");
  if (vlm.briefing) {
    card.hidden = false;
    $("briefing").textContent = vlm.briefing;
    const p = vlm.provenance || {};
    $("vlm-meta").textContent =
      (p.backend || "") +
      " · " +
      (p.model_id || "") +
      " · " +
      (p.latency_s != null ? p.latency_s + "s" : "") +
      (p.prompt_hash ? " · prompt " + String(p.prompt_hash).slice(0, 12) : "") +
      (vlm.referred_box_ids && vlm.referred_box_ids.length
        ? " · 待复核 box " + vlm.referred_box_ids.join(",")
        : "");
  } else {
    card.hidden = true;
  }
  const r = j.report || {};
  const st = r.status || r.kpis?.status || "IDLE";
  kpis(r.kpis);
  $("overlay").className = "overlay " + st;
  $("overlay").textContent = st;
  const banner = $("banner");
  banner.className = "status " + st;
  banner.innerHTML =
    '<span class="st">' +
    st +
    "</span><h3>" +
    esc(r.title || "无报告") +
    "</h3><p>" +
    esc(r.subtitle || "") +
    (r.dispatch ? " · 已 notify_supervisor" : " · 静图不派单") +
    "</p>";
  const box = $("tracks");
  box.innerHTML = "";
  (r.tracks || []).forEach((t) => {
    const el = document.createElement("article");
    el.className = "tcard";
    el.innerHTML =
      "<h4>" +
      esc(t.class_zh) +
      " · t" +
      t.track_id +
      "</h4><div class='meta'>" +
      cell("类别", t.class_name) +
      cell("置信度", String(t.confidence)) +
      cell("风险", t.risk_zh) +
      cell("确认", t.confirmed ? "已确认" : "暂定") +
      cell("复核", t.pending_review ? "待人工" : "否") +
      cell("动作", t.actions?.length ? t.actions.join(", ") : "无") +
      cell("高度区", t.zone_id || "无") +
      "</div>";
    box.appendChild(el);
  });
  loadHistory();
}

function cell(k, v) {
  return "<div>" + k + "<br><b>" + esc(v) + "</b></div>";
}
function esc(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

async function detectFile(file) {
  if (!file) {
    alert("请选择图片/视频或使用样例");
    return;
  }
  const isVid = /video\//.test(file.type) || /\.(mp4|webm|mov)$/i.test(file.name);
  const fd = new FormData();
  fd.append(isVid ? "video" : "image", file);
  setBusy(true);
  $("busy").textContent = isVid ? "视频驻留中…" : "CS-YOLO 检测 + Qwen3-VL 简报…";
  try {
    paint(await (await fetch(isVid ? "/api/watch" : "/api/detect", { method: "POST", body: fd })).json());
  } finally {
    setBusy(false);
  }
}

async function sample(id) {
  window._sampleId = id;
  document.querySelectorAll("[data-sample]").forEach((c) => {
    c.classList.toggle("on", c.getAttribute("data-sample") === id);
  });
  setBusy(true);
  try {
    paint(await (await fetch("/api/detect_sample?id=" + encodeURIComponent(id), { method: "POST" })).json());
  } finally {
    setBusy(false);
  }
}

async function loadHistory(status) {
  const q = status && status !== "all" ? "?status=" + encodeURIComponent(status) : "";
  const rows = await (await fetch("/api/history" + q)).json();
  const tb = $("hist-body");
  if (!rows.length) {
    tb.innerHTML = "<tr><td colspan='7' class='hint'>暂无会话</td></tr>";
    return;
  }
  tb.innerHTML = rows
    .map((r) => {
      const img = r.thumb ? "<img alt='' src='" + r.thumb + "'>" : "";
      return (
        "<tr><td>" +
        img +
        "</td><td>" +
        esc((r.ts || "").replace("T", " ").slice(0, 19)) +
        "</td><td class='badge " +
        esc(r.status || "") +
        "'>" +
        esc(r.status || "") +
        "</td><td>" +
        r.workers +
        "</td><td>" +
        r.violations +
        "</td><td>" +
        r.compliance_rate +
        "%</td><td>" +
        esc(r.title || "") +
        "</td></tr>"
      );
    })
    .join("");
}

$("file").addEventListener("change", () => {
  const f = $("file").files[0];
  $("fname").textContent = f ? f.name : "未标注的 JPG / PNG，不是带框图";
});
$("run").onclick = () => detectFile($("file").files[0]);
$("clear").onclick = () => {
  lastPayload = null;
  $("file").value = "";
  window._sampleId = null;
  $("fname").textContent = "未标注的 JPG / PNG，不是带框图";
  $("vis").removeAttribute("src");
  $("overlay").className = "overlay idle";
  $("overlay").textContent = "等待上传";
  kpis({});
  $("tracks").innerHTML = "";
  $("explain").textContent = "";
  $("briefing-card").hidden = true;
  $("briefing").textContent = "尚未生成";
  $("json").textContent = "尚未检测";
  $("ans").hidden = true;
  $("banner").className = "status idle";
  $("banner").innerHTML =
    "<span class='st'>IDLE</span><h3>等待静图</h3><p>感知：CS-YOLO。解释：受约束 Qwen3-VL，不改检测类别。</p>";
};
$("export").onclick = () => {
  if (!lastPayload) {
    alert("先跑一次检测");
    return;
  }
  const blob = new Blob([JSON.stringify(lastPayload, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "hookguard-session.json";
  a.click();
};
$("dwell").onclick = async () => {
  const f = $("file").files[0];
  const fd = new FormData();
  if (f) fd.append("image", f);
  else if (window._sampleId) fd.append("sample", window._sampleId);
  else {
    alert("先选图或样例");
    return;
  }
  setBusy(true);
  try {
    paint(await (await fetch("/api/dwell", { method: "POST", body: fd })).json());
  } finally {
    setBusy(false);
  }
};
$("ask").onclick = async () => {
  const j = await (
    await fetch("/api/chat", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ message: $("q").value }),
    })
  ).json();
  $("ans").hidden = false;
  $("ans").textContent = j.reply;
};
$("vid-sample").onclick = async () => {
  setBusy(true);
  $("busy").textContent = "视频驻留中…";
  try {
    paint(await (await fetch("/api/watch", { method: "POST" })).json());
  } finally {
    setBusy(false);
  }
};

async function loadReview(verdict) {
  const q = verdict && verdict !== "all" ? "?verdict=" + encodeURIComponent(verdict) : "?verdict=all";
  const rows = await (await fetch("/api/review" + q)).json();
  const tb = $("rev-body");
  if (!rows.length) {
    tb.innerHTML = "<tr><td colspan='6' class='hint'>队列为空。CLI: PYTHONPATH=src python -m hook_status_agent mine</td></tr>";
    return;
  }
  tb.innerHTML = rows
    .map((r) => {
      const img = r.thumb ? "<img alt='' src='" + r.thumb + "'>" : "";
      return (
        "<tr><td>" +
        img +
        "</td><td>" +
        esc(r.kind || "") +
        "</td><td>" +
        esc(r.gt_class || "—") +
        "</td><td>" +
        esc(r.pred_class || "—") +
        "</td><td>" +
        (r.confidence == null ? "—" : r.confidence) +
        "</td><td class='rev-ops'>" +
        "<button type='button' class='ghost' data-vid='" +
        r.id +
        "' data-v='keep'>keep</button> " +
        "<button type='button' class='ghost' data-vid='" +
        r.id +
        "' data-v='relabel' data-to='Belt_UnHooked'>→未挂</button> " +
        "<button type='button' class='ghost' data-vid='" +
        r.id +
        "' data-v='discard'>丢弃</button></td></tr>"
      );
    })
    .join("");
  tb.querySelectorAll("button[data-vid]").forEach((b) => {
    b.onclick = async () => {
      await fetch("/api/review_verdict", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          id: b.getAttribute("data-vid"),
          verdict: b.getAttribute("data-v"),
          relabel_to: b.getAttribute("data-to") || null,
        }),
      });
      loadReview(window._revFilter || "pending");
    };
  });
}
document.querySelectorAll("[data-rev]").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll("[data-rev]").forEach((x) => x.classList.remove("on"));
    b.classList.add("on");
    window._revFilter = b.getAttribute("data-rev");
    loadReview(window._revFilter);
  };
});
document.querySelectorAll("[data-sample]").forEach((b) => {
  b.onclick = () => sample(b.getAttribute("data-sample"));
});
document.querySelectorAll("[data-filter]").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll("[data-filter]").forEach((x) => x.classList.remove("on"));
    b.classList.add("on");
    loadHistory(b.getAttribute("data-filter"));
  };
});

const drop = $("drop");
["dragenter", "dragover"].forEach((ev) =>
  drop.addEventListener(ev, (e) => {
    e.preventDefault();
    drop.classList.add("over");
  })
);
["dragleave", "drop"].forEach((ev) =>
  drop.addEventListener(ev, (e) => {
    e.preventDefault();
    drop.classList.remove("over");
  })
);
drop.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (!f) return;
  const dt = new DataTransfer();
  dt.items.add(f);
  $("file").files = dt.files;
  $("fname").textContent = f.name;
  detectFile(f);
});

fetch("/api/health")
  .then((r) => r.json())
  .then((h) => {
    $("health").textContent = h.ready
      ? (h.vlm_ready ? "CS-YOLO + Qwen3-VL" : "CS-YOLO") +
        (h.shadow_mode ? " · 影子模式" : "") +
        (h.review_pending ? " · 待审 " + h.review_pending : "")
      : "无权重";
    if (h.ready) $("health").classList.add("ready");
  })
  .catch(() => {
    $("health").textContent = "离线";
  });
loadHistory();
loadReview("pending");
