const API = "";
let state = { batches: [], results: [], status: {} };

async function api(method, path, body = null) {
    const opts = { method, headers: { "Content-Type": "application/json" } };
    if (body) opts.body = JSON.stringify(body);
    const res = await fetch(API + path, opts);
    if (!res.ok) { const e = await res.json().catch(() => ({ detail: res.statusText })); throw new Error(e.detail || "Request failed"); }
    return res.json();
}
function toast(msg, type = "info") { const c = document.getElementById("toast-container"); const e = document.createElement("div"); e.className = `toast ${type}`; e.textContent = msg; c.appendChild(e); setTimeout(() => e.remove(), 4000); }
function setLoading(id, on) { const e = document.getElementById(id); if (!e) return; if (on) { e.dataset.prev = e.innerHTML; e.innerHTML = '<span class="spinner"></span> Working...'; e.disabled = true; } else { e.innerHTML = e.dataset.prev || e.innerHTML; e.disabled = false; } }
function $(s) { return document.querySelector(s); }
function $$(s) { return document.querySelectorAll(s); }
function verdictBadge(v) { return `<span class="badge badge-${v}">${v.toUpperCase()}</span>`; }

// ── Nav ──────────────────────────────────────────────────────────────
function navigateTo(sec) {
    $$(".section").forEach(s => s.classList.remove("active"));
    $$(".sidebar nav a").forEach(a => a.classList.remove("active"));
    const el = document.getElementById(`section-${sec}`);
    const nav = document.querySelector(`[data-section="${sec}"]`);
    if (el) el.classList.add("active"); if (nav) nav.classList.add("active");
    if (sec === "dashboard") loadDashboard();
    if (sec === "batches") loadBatches();
    if (sec === "run") loadRunPage();
    if (sec === "results") loadResults();
    if (sec === "explore") loadExplore();
    if (sec === "audit") loadAudit();
}

// ── Dashboard ────────────────────────────────────────────────────────
async function loadDashboard() {
    try {
        const s = await api("GET", "/api/dashboard/status");
        state.status = s;
        $("#stat-batches").textContent = s.batches_count;
        $("#stat-hypotheses").textContent = s.total_hypotheses;
        $("#stat-tested").textContent = s.total_tested;
        $("#stat-pass").textContent = s.pass_count;
        $("#stat-fail").textContent = s.fail_count;
        $("#stat-inconclusive").textContent = s.inconclusive_count;
    } catch (_) {}
}

// ── Batches ──────────────────────────────────────────────────────────
async function loadBatches() {
    try {
        const res = await api("GET", "/api/batches/");
        state.batches = res.batches || [];
        renderBatchList();
    } catch (e) { toast(e.message, "error"); }
}
function renderBatchList() {
    const c = $("#batch-list");
    if (!state.batches.length) { c.innerHTML = '<div class="empty-state"><div class="icon">&#128203;</div><p>No batches yet. Create one or load the sample.</p></div>'; return; }
    c.innerHTML = state.batches.map(b => `
        <div class="card" style="padding:16px 20px"><div style="display:flex;justify-content:space-between;align-items:center">
            <div><strong>${b.batch_id}</strong> <span class="badge badge-muted">${b.hypothesis_count} hypotheses</span>
            <br><span style="font-size:.82rem;color:var(--muted)">${b.description || b.author || 'No description'}</span></div>
            <div style="display:flex;gap:8px">
                <button class="btn btn-secondary btn-sm" onclick="viewBatch('${b.batch_id}')">View</button>
                <button class="btn btn-primary btn-sm" onclick="runBatchFromList('${b.batch_id}')">Run</button>
                <button class="btn btn-danger btn-sm" onclick="deleteBatch('${b.batch_id}')">Delete</button>
            </div>
        </div></div>`).join("");
}
async function viewBatch(id) {
    try {
        const b = await api("GET", `/api/batches/${id}`);
        let html = `<p style="margin-bottom:14px"><strong>${b.hypotheses.length}</strong> hypotheses</p>`;
        b.hypotheses.forEach(h => {
            html += `<div class="result-card"><div class="title">${h.id}: ${h.title}</div><p style="font-size:.85rem;color:var(--muted)">${h.description || ''}</p><div class="meta"><span>Type: ${h.type}</span><span>Direction: ${h.expected_direction}</span><span>Tables: ${(h.tables_hint||[]).join(', ')}</span></div></div>`;
        });
        showModal(`Batch: ${id}`, html);
    } catch (e) { toast(e.message, "error"); }
}
async function deleteBatch(id) {
    if (!confirm("Delete this batch?")) return;
    try { await api("DELETE", `/api/batches/${id}`); toast("Deleted", "success"); loadBatches(); } catch (e) { toast(e.message, "error"); }
}

// ── Run ──────────────────────────────────────────────────────────────
async function loadRunPage() {
    try {
        const res = await api("GET", "/api/batches/");
        state.batches = res.batches || [];
        const sel = $("#run-batch-select");
        sel.innerHTML = '<option value="">Select a batch...</option>' + state.batches.map(b => `<option value="${b.batch_id}">${b.batch_id} (${b.hypothesis_count} hypotheses)</option>`).join("");
    } catch (_) {}
}
async function runBatchFromList(id) {
    navigateTo("run");
    setTimeout(() => { $("#run-batch-select").value = id; }, 200);
}
async function runSelectedBatch() {
    const bid = $("#run-batch-select").value;
    if (!bid) return toast("Select a batch", "error");
    setLoading("btn-run-batch", true);
    $("#run-results").innerHTML = '<div style="text-align:center;padding:40px;color:var(--muted)"><span class="spinner"></span> Running hypotheses... this may take a moment.</div>';
    try {
        const result = await api("POST", "/api/run/batch", { batch_id: bid });
        toast(`Batch complete! ${result.summary.pass} passed, ${result.summary.fail} failed.`, "success");
        renderRunResults(result);
    } catch (e) { toast(e.message, "error"); $("#run-results").innerHTML = ""; }
    finally { setLoading("btn-run-batch", false); }
}
function renderRunResults(data) {
    const c = $("#run-results");
    let html = `<div class="stats-grid" style="margin-bottom:20px">
        <div class="stat-card"><div class="label">Total</div><div class="value accent">${data.total_hypotheses}</div></div>
        <div class="stat-card"><div class="label">Pass</div><div class="value green">${data.summary.pass}</div></div>
        <div class="stat-card"><div class="label">Fail</div><div class="value red">${data.summary.fail}</div></div>
        <div class="stat-card"><div class="label">Inconclusive</div><div class="value yellow">${data.summary.inconclusive}</div></div>
        <div class="stat-card"><div class="label">Error</div><div class="value gray">${data.summary.error||0}</div></div>
    </div>`;
    html += renderResultCards(data.results);
    c.innerHTML = html;
}
function renderResultCards(results) {
    return results.map(r => {
        const pv = r.p_value != null ? r.p_value.toFixed(6) : 'N/A';
        const es = r.effect_size != null ? r.effect_size.toFixed(4) : 'N/A';
        return `<div class="result-card">
            <div style="display:flex;justify-content:space-between;align-items:start">
                <div class="title">${r.hypothesis_id}: ${r.title || ''}</div>
                ${verdictBadge(r.verdict)}
            </div>
            <p style="font-size:.88rem;margin-top:6px">${r.summary}</p>
            <div class="meta"><span>p-value: <strong>${pv}</strong></span><span>Effect: <strong>${es}</strong></span><span>Samples: <strong>${r.sample_size||'N/A'}</strong></span></div>
            <details><summary>Reasoning & Queries</summary><pre>${r.reasoning||'N/A'}</pre>
            ${(r.queries_executed||[]).length ? '<h4 style="margin:10px 0 6px;font-size:.85rem">Queries Executed:</h4>' + r.queries_executed.map(q => `<div class="sql-output">${q}</div>`).join('') : ''}
            </details>
        </div>`;
    }).join("");
}

// ── Run Single ───────────────────────────────────────────────────────
async function runSingleHypothesis() {
    const id = $("#single-id").value.trim() || "SINGLE_001";
    const title = $("#single-title").value.trim();
    const desc = $("#single-desc").value.trim();
    const type = $("#single-type").value;
    const direction = $("#single-direction").value;
    if (!title) return toast("Title is required", "error");
    setLoading("btn-run-single", true);
    $("#single-result").innerHTML = '<div style="text-align:center;padding:30px;color:var(--muted)"><span class="spinner"></span> Testing hypothesis...</div>';
    try {
        const result = await api("POST", "/api/run/single", {
            hypothesis: { id, title, description: desc, type, expected_direction: direction, significance_level: 0.05, minimum_sample_size: 30, tables_hint: ["user_cohorts", "sentiment_scores", "user_posts"] }
        });
        toast(`Done! Verdict: ${result.verdict}`, result.verdict === "pass" ? "success" : "info");
        $("#single-result").innerHTML = renderResultCards([result]);
    } catch (e) { toast(e.message, "error"); $("#single-result").innerHTML = ""; }
    finally { setLoading("btn-run-single", false); }
}

// ── Results ──────────────────────────────────────────────────────────
async function loadResults() {
    try {
        const res = await api("GET", "/api/results/");
        state.results = res.results || [];
        renderResultsList();
    } catch (e) { toast(e.message, "error"); }
}
function renderResultsList() {
    const c = $("#results-list");
    if (!state.results.length) { c.innerHTML = '<div class="empty-state"><div class="icon">&#128202;</div><p>No results yet. Run a batch first.</p></div>'; return; }
    c.innerHTML = state.results.map(r => {
        const s = r.summary || {};
        return `<div class="card" style="padding:16px 20px"><div style="display:flex;justify-content:space-between;align-items:center">
            <div><strong>${r.batch_id}</strong> <span class="badge badge-muted">${r.total_hypotheses} hypotheses</span>
            <div style="display:flex;gap:8px;margin-top:4px">${verdictBadge('pass')} ${s.pass||0} ${verdictBadge('fail')} ${s.fail||0} ${verdictBadge('inconclusive')} ${s.inconclusive||0}</div>
            <span style="font-size:.8rem;color:var(--muted)">${r.run_timestamp ? new Date(r.run_timestamp).toLocaleString() : ''}</span></div>
            <button class="btn btn-secondary btn-sm" onclick="viewResult('${r.batch_id}')">View Details</button>
        </div></div>`;
    }).join("");
}
async function viewResult(id) {
    try {
        const data = await api("GET", `/api/results/${id}`);
        let html = `<div class="stats-grid" style="margin-bottom:16px">
            <div class="stat-card"><div class="label">Pass</div><div class="value green">${data.summary.pass}</div></div>
            <div class="stat-card"><div class="label">Fail</div><div class="value red">${data.summary.fail}</div></div>
            <div class="stat-card"><div class="label">Inconclusive</div><div class="value yellow">${data.summary.inconclusive}</div></div>
        </div>`;
        html += renderResultCards(data.results);
        showModal(`Results: ${id}`, html);
    } catch (e) { toast(e.message, "error"); }
}

// ── Explore DB ───────────────────────────────────────────────────────
async function loadExplore() {
    try {
        const res = await api("GET", "/api/db/tables");
        const c = $("#db-tables");
        c.innerHTML = (res.tables || []).map(t => `<button class="btn btn-secondary btn-sm" style="margin:3px" onclick="showTableSchema('${t}')">${t}</button>`).join("");
    } catch (_) {}
}
async function showTableSchema(name) {
    try {
        const res = await api("GET", `/api/db/schema/${name}`);
        let html = `<table><thead><tr><th>Column</th><th>Type</th><th>Nullable</th></tr></thead><tbody>`;
        (res.columns || []).forEach(c => { html += `<tr><td>${c.column_name}</td><td>${c.data_type}</td><td>${c.is_nullable}</td></tr>`; });
        html += '</tbody></table>';
        showModal(`Schema: ${name}`, html);
    } catch (e) { toast(e.message, "error"); }
}
async function runExploreQuery() {
    const q = $("#explore-query").value.trim();
    if (!q) return toast("Enter a SQL query", "error");
    setLoading("btn-explore-query", true);
    try {
        const res = await api("POST", "/api/db/query", { query: q });
        if (res.error) { toast(res.error, "error"); $("#explore-result").innerHTML = `<div class="sql-output" style="color:var(--red)">${res.error}</div>`; return; }
        let html = `<p style="color:var(--muted);margin-bottom:8px;font-size:.85rem">${res.row_count} rows in ${res.execution_time_seconds}s</p>`;
        if (res.rows.length) {
            html += '<div style="overflow-x:auto"><table><thead><tr>' + res.columns.map(c => `<th>${c}</th>`).join("") + '</tr></thead><tbody>';
            res.rows.slice(0, 100).forEach(r => { html += '<tr>' + res.columns.map(c => `<td>${r[c] ?? ''}</td>`).join("") + '</tr>'; });
            html += '</tbody></table></div>';
            if (res.row_count > 100) html += `<p style="color:var(--muted);font-size:.85rem;margin-top:6px">Showing 100 of ${res.row_count} rows</p>`;
        }
        $("#explore-result").innerHTML = html;
    } catch (e) { toast(e.message, "error"); }
    finally { setLoading("btn-explore-query", false); }
}

// ── Audit Log ────────────────────────────────────────────────────────
async function loadAudit() {
    try {
        const res = await api("GET", "/api/db/audit-log");
        const c = $("#audit-log-body");
        const logs = (res.log || []).slice(-100).reverse();
        if (!logs.length) { c.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--muted)">No queries logged yet</td></tr>'; return; }
        c.innerHTML = logs.map(l => `<tr>
            <td>${l.timestamp ? new Date(l.timestamp).toLocaleTimeString() : ''}</td>
            <td><span class="badge badge-muted">${l.hypothesis_id || ''}</span></td>
            <td style="font-family:monospace;font-size:.8rem;max-width:400px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${l.query || ''}</td>
            <td>${l.success ? '<span style="color:var(--green)">OK</span>' : '<span style="color:var(--red)">ERR</span>'}</td>
            <td>${l.row_count ?? (l.error || '')}</td>
        </tr>`).join("");
    } catch (_) {}
}

// ── Modal ────────────────────────────────────────────────────────────
function showModal(title, content) {
    let m = document.getElementById("app-modal");
    if (!m) { m = document.createElement("div"); m.id = "app-modal"; m.style.cssText = "position:fixed;inset:0;z-index:9999;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,.6)"; document.body.appendChild(m); }
    m.innerHTML = `<div style="background:var(--card);border:1px solid var(--border);border-radius:12px;padding:28px 32px;max-width:800px;width:92%;max-height:85vh;overflow-y:auto;box-shadow:0 8px 40px rgba(0,0,0,.5)">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px"><h3>${title}</h3><button onclick="document.getElementById('app-modal').remove()" style="background:none;border:none;color:var(--muted);font-size:1.3rem;cursor:pointer">&times;</button></div>
        <div>${content}</div></div>`;
    m.onclick = e => { if (e.target === m) m.remove(); };
}

// ── Init ─────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    $$(".sidebar nav a").forEach(a => a.addEventListener("click", e => { e.preventDefault(); navigateTo(a.dataset.section); }));
    navigateTo("dashboard");
});
