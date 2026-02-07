/* ── Knowledge Distillation Framework – Frontend App ──────────────── */

const API = "";

// ── State ────────────────────────────────────────────────────────────

let state = {
    taxonomies: [],
    generations: [],
    models: [],
    status: {},
};

// ── Helpers ──────────────────────────────────────────────────────────

async function api(method, path, body = null) {
    const opts = {
        method,
        headers: { "Content-Type": "application/json" },
    };
    if (body) opts.body = JSON.stringify(body);
    const res = await fetch(API + path, opts);
    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Request failed");
    }
    return res.json();
}

function toast(message, type = "info") {
    const container = document.getElementById("toast-container");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => el.remove(), 4000);
}

function setLoading(id, loading) {
    const el = document.getElementById(id);
    if (!el) return;
    if (loading) {
        el.dataset.prevHtml = el.innerHTML;
        el.innerHTML = '<span class="spinner"></span> Working...';
        el.disabled = true;
    } else {
        el.innerHTML = el.dataset.prevHtml || el.innerHTML;
        el.disabled = false;
    }
}

function $(sel) { return document.querySelector(sel); }
function $$(sel) { return document.querySelectorAll(sel); }

// ── Navigation ───────────────────────────────────────────────────────

function navigateTo(section) {
    $$(".section").forEach(s => s.classList.remove("active"));
    $$(".sidebar nav a").forEach(a => a.classList.remove("active"));

    const secEl = document.getElementById(`section-${section}`);
    const navEl = document.querySelector(`[data-section="${section}"]`);
    if (secEl) secEl.classList.add("active");
    if (navEl) navEl.classList.add("active");

    // Refresh data for the section
    if (section === "dashboard") loadDashboard();
    if (section === "taxonomy") loadTaxonomies();
    if (section === "generate") loadGeneratePage();
    if (section === "train") loadTrainPage();
    if (section === "predict") loadPredictPage();
    if (section === "evaluate") loadEvaluatePage();
}

// ── Dashboard ────────────────────────────────────────────────────────

async function loadDashboard() {
    try {
        const status = await api("GET", "/api/dashboard/status");
        state.status = status;
        $("#stat-taxonomies").textContent = status.taxonomies_count;
        $("#stat-generations").textContent = status.generations_count;
        $("#stat-models").textContent = status.models_count;
        $("#stat-accuracy").textContent =
            status.latest_accuracy !== null
                ? (status.latest_accuracy * 100).toFixed(1) + "%"
                : "—";
    } catch (e) {
        console.error(e);
    }

    // Load recent models for dashboard table
    try {
        const res = await api("GET", "/api/training/");
        state.models = res.models || [];
        renderDashboardModels();
    } catch (_) {}
}

function renderDashboardModels() {
    const tbody = $("#dashboard-models-body");
    if (!tbody) return;
    if (state.models.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--muted);">No models trained yet</td></tr>';
        return;
    }
    tbody.innerHTML = state.models.map(m => `
        <tr>
            <td>${m.model_name}</td>
            <td><span class="badge badge-muted">${m.model_id}</span></td>
            <td><strong style="color:var(--green)">${(m.metrics.test_accuracy * 100).toFixed(1)}%</strong></td>
            <td>${m.metrics.n_classes} classes</td>
            <td>${new Date(m.trained_at).toLocaleString()}</td>
        </tr>
    `).join("");
}

// ── Taxonomy ─────────────────────────────────────────────────────────

let taxonomyCategories = [];

async function loadTaxonomies() {
    try {
        const res = await api("GET", "/api/taxonomy/");
        state.taxonomies = res.taxonomies || [];
        renderTaxonomyList();
    } catch (e) {
        toast(e.message, "error");
    }
}

function renderTaxonomyList() {
    const container = $("#taxonomy-list");
    if (!container) return;
    if (state.taxonomies.length === 0) {
        container.innerHTML = `
            <div class="empty-state">
                <div class="icon">&#128203;</div>
                <p>No taxonomies yet. Create one to get started.</p>
            </div>`;
        return;
    }
    container.innerHTML = state.taxonomies.map(t => `
        <div class="card" style="padding:18px 22px;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <strong>${t.name}</strong>
                    <span class="badge badge-blue" style="margin-left:8px;">${t.category_count} categories</span>
                    <br><span style="font-size:0.82rem;color:var(--muted);">${t.description || 'No description'}</span>
                </div>
                <div style="display:flex;gap:8px;">
                    <button class="btn btn-secondary btn-sm" onclick="viewTaxonomy('${t.id}')">View</button>
                    <button class="btn btn-danger btn-sm" onclick="deleteTaxonomy('${t.id}')">Delete</button>
                </div>
            </div>
        </div>
    `).join("");
}

function addCategoryField() {
    const idx = taxonomyCategories.length;
    taxonomyCategories.push({ name: "", description: "", keywords: "" });
    renderCategoryFields();
}

function removeCategoryField(idx) {
    taxonomyCategories.splice(idx, 1);
    renderCategoryFields();
}

function renderCategoryFields() {
    const container = $("#categories-container");
    if (!container) return;
    container.innerHTML = taxonomyCategories.map((cat, i) => `
        <div class="category-entry">
            <button class="remove-btn" onclick="removeCategoryField(${i})">&times;</button>
            <div class="form-grid">
                <div class="form-group">
                    <label>Name</label>
                    <input type="text" placeholder="e.g. Economic Anxiety" value="${cat.name}"
                        onchange="taxonomyCategories[${i}].name=this.value" />
                </div>
                <div class="form-group">
                    <label>Keywords (comma separated)</label>
                    <input type="text" placeholder="inflation, recession" value="${cat.keywords}"
                        onchange="taxonomyCategories[${i}].keywords=this.value" />
                </div>
                <div class="form-group full">
                    <label>Description</label>
                    <input type="text" placeholder="Brief description of this category" value="${cat.description}"
                        onchange="taxonomyCategories[${i}].description=this.value" />
                </div>
            </div>
        </div>
    `).join("");
}

async function createTaxonomy() {
    const name = $("#tax-name").value.trim();
    const desc = $("#tax-desc").value.trim();
    if (!name) return toast("Taxonomy name is required", "error");
    if (taxonomyCategories.length === 0) return toast("Add at least one category", "error");

    const categories = taxonomyCategories.map(c => ({
        name: c.name,
        description: c.description,
        keywords: c.keywords.split(",").map(k => k.trim()).filter(Boolean),
    }));

    const invalid = categories.find(c => !c.name);
    if (invalid) return toast("All categories need a name", "error");

    setLoading("btn-create-taxonomy", true);
    try {
        await api("POST", "/api/taxonomy/", { name, description: desc, categories });
        toast("Taxonomy created!", "success");
        taxonomyCategories = [];
        $("#tax-name").value = "";
        $("#tax-desc").value = "";
        renderCategoryFields();
        loadTaxonomies();
    } catch (e) {
        toast(e.message, "error");
    } finally {
        setLoading("btn-create-taxonomy", false);
    }
}

async function viewTaxonomy(id) {
    try {
        const t = await api("GET", `/api/taxonomy/${id}`);
        let html = `<h3>${t.name}</h3><p style="color:var(--muted);margin-bottom:16px;">${t.description || ''}</p>`;
        html += '<table><thead><tr><th>Category</th><th>Description</th><th>Keywords</th></tr></thead><tbody>';
        t.categories.forEach(c => {
            const kws = (c.keywords || []).map(k => `<span class="badge badge-muted">${k}</span>`).join(" ");
            html += `<tr><td><strong>${c.name}</strong></td><td>${c.description || '—'}</td><td>${kws || '—'}</td></tr>`;
        });
        html += '</tbody></table>';
        showModal("Taxonomy Details", html);
    } catch (e) { toast(e.message, "error"); }
}

async function deleteTaxonomy(id) {
    if (!confirm("Delete this taxonomy?")) return;
    try {
        await api("DELETE", `/api/taxonomy/${id}`);
        toast("Taxonomy deleted", "success");
        loadTaxonomies();
    } catch (e) { toast(e.message, "error"); }
}

// ── Modal ────────────────────────────────────────────────────────────

function showModal(title, content) {
    let modal = document.getElementById("app-modal");
    if (!modal) {
        modal = document.createElement("div");
        modal.id = "app-modal";
        modal.style.cssText = "position:fixed;inset:0;z-index:9999;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,.6);";
        document.body.appendChild(modal);
    }
    modal.innerHTML = `
        <div style="background:var(--card);border:1px solid var(--border);border-radius:12px;padding:28px 32px;max-width:700px;width:90%;max-height:80vh;overflow-y:auto;box-shadow:0 8px 40px rgba(0,0,0,.5);">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:18px;">
                <h3>${title}</h3>
                <button onclick="document.getElementById('app-modal').remove()" style="background:none;border:none;color:var(--muted);font-size:1.3rem;cursor:pointer;">&times;</button>
            </div>
            <div>${content}</div>
        </div>
    `;
    modal.onclick = (e) => { if (e.target === modal) modal.remove(); };
}

// ── Generate ─────────────────────────────────────────────────────────

async function loadGeneratePage() {
    try {
        const res = await api("GET", "/api/taxonomy/");
        state.taxonomies = res.taxonomies || [];
        const sel = $("#gen-taxonomy-select");
        if (sel) {
            sel.innerHTML = '<option value="">Select a taxonomy...</option>' +
                state.taxonomies.map(t => `<option value="${t.id}">${t.name} (${t.category_count} categories)</option>`).join("");
        }
    } catch (_) {}

    // Load existing generations
    try {
        const res = await api("GET", "/api/generation/");
        state.generations = res.generations || [];
        renderGenerationsList();
    } catch (_) {}
}

function renderGenerationsList() {
    const container = $("#generations-list");
    if (!container) return;
    if (state.generations.length === 0) {
        container.innerHTML = '<p style="color:var(--muted);text-align:center;padding:20px;">No generations yet.</p>';
        return;
    }
    container.innerHTML = state.generations.map(g => `
        <div class="card" style="padding:16px 20px;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <strong>${g.taxonomy_name}</strong>
                    <span class="badge badge-green" style="margin-left:8px;">${g.total_examples} examples</span>
                    <br><span style="font-size:0.8rem;color:var(--muted);">ID: ${g.generation_id} &middot; ${new Date(g.generated_at).toLocaleString()}</span>
                </div>
                <button class="btn btn-secondary btn-sm" onclick="viewGeneration('${g.generation_id}')">View</button>
            </div>
        </div>
    `).join("");
}

async function runGeneration() {
    const taxonomyId = $("#gen-taxonomy-select").value;
    const nExamples = parseInt($("#gen-n-examples").value) || 50;
    if (!taxonomyId) return toast("Select a taxonomy first", "error");

    setLoading("btn-generate", true);
    try {
        const result = await api("POST", "/api/generation/", {
            taxonomy_id: taxonomyId,
            examples_per_category: nExamples,
        });
        toast(`Generated ${result.total_examples} examples!`, "success");
        loadGeneratePage();
    } catch (e) {
        toast(e.message, "error");
    } finally {
        setLoading("btn-generate", false);
    }
}

async function viewGeneration(id) {
    try {
        const g = await api("GET", `/api/generation/${id}`);
        let html = `<p style="margin-bottom:14px;"><strong>${g.total_examples}</strong> total examples across <strong>${g.categories.length}</strong> categories</p>`;
        g.categories.forEach(cat => {
            html += `<details style="margin-bottom:10px;"><summary style="cursor:pointer;font-weight:600;">${cat.category_name} <span class="badge badge-muted">${cat.count} examples</span></summary>`;
            html += '<div style="padding:10px 0;font-size:0.88rem;">';
            cat.examples.slice(0, 5).forEach(ex => {
                html += `<p style="color:var(--muted);margin-bottom:6px;padding-left:12px;border-left:2px solid var(--border);">${ex}</p>`;
            });
            if (cat.count > 5) html += `<p style="color:var(--muted);font-style:italic;">...and ${cat.count - 5} more</p>`;
            html += '</div></details>';
        });
        showModal("Generation Details", html);
    } catch (e) { toast(e.message, "error"); }
}

// ── Train ────────────────────────────────────────────────────────────

async function loadTrainPage() {
    try {
        const res = await api("GET", "/api/generation/");
        state.generations = res.generations || [];
        const sel = $("#train-gen-select");
        if (sel) {
            sel.innerHTML = '<option value="">Select a generation...</option>' +
                state.generations.map(g => `<option value="${g.generation_id}">${g.taxonomy_name} — ${g.total_examples} examples (${g.generation_id})</option>`).join("");
        }
    } catch (_) {}

    try {
        const res = await api("GET", "/api/training/");
        state.models = res.models || [];
        renderModelsList();
    } catch (_) {}
}

function renderModelsList() {
    const container = $("#models-list");
    if (!container) return;
    if (state.models.length === 0) {
        container.innerHTML = '<p style="color:var(--muted);text-align:center;padding:20px;">No models trained yet.</p>';
        return;
    }
    container.innerHTML = `
        <div class="table-wrap"><table>
            <thead><tr><th>Name</th><th>ID</th><th>Accuracy</th><th>Classes</th><th>Trained</th><th></th></tr></thead>
            <tbody>${state.models.map(m => `
                <tr>
                    <td><strong>${m.model_name}</strong></td>
                    <td><span class="badge badge-muted">${m.model_id}</span></td>
                    <td><strong style="color:var(--green)">${(m.metrics.test_accuracy * 100).toFixed(1)}%</strong></td>
                    <td>${m.metrics.n_classes}</td>
                    <td>${new Date(m.trained_at).toLocaleString()}</td>
                    <td><button class="btn btn-secondary btn-sm" onclick="viewModelMetrics('${m.model_id}')">Metrics</button></td>
                </tr>
            `).join("")}</tbody>
        </table></div>`;
}

async function trainModel() {
    const genId = $("#train-gen-select").value;
    const modelName = $("#train-model-name").value.trim();
    const testSplit = parseFloat($("#train-test-split").value) || 0.2;
    if (!genId) return toast("Select a generation first", "error");

    setLoading("btn-train", true);
    try {
        const result = await api("POST", "/api/training/", {
            generation_id: genId,
            model_name: modelName || undefined,
            test_split: testSplit,
        });
        toast(`Model trained! Accuracy: ${(result.metrics.test_accuracy * 100).toFixed(1)}%`, "success");
        loadTrainPage();
        showTrainingResult(result);
    } catch (e) {
        toast(e.message, "error");
    } finally {
        setLoading("btn-train", false);
    }
}

function showTrainingResult(result) {
    const m = result.metrics;
    let html = `
        <div class="stats-grid" style="margin-bottom:18px;">
            <div class="stat-card"><div class="label">Train Accuracy</div><div class="value green">${(m.train_accuracy*100).toFixed(1)}%</div></div>
            <div class="stat-card"><div class="label">Test Accuracy</div><div class="value accent">${(m.test_accuracy*100).toFixed(1)}%</div></div>
            <div class="stat-card"><div class="label">Train / Test</div><div class="value blue">${m.n_train} / ${m.n_test}</div></div>
            <div class="stat-card"><div class="label">Classes</div><div class="value yellow">${m.n_classes}</div></div>
        </div>
    `;
    html += renderPerClassTable(m);
    html += renderConfusionMatrix(m);
    showModal("Training Results — " + result.model_name, html);
}

function viewModelMetrics(modelId) {
    const m = state.models.find(m => m.model_id === modelId);
    if (!m) return;
    showTrainingResult(m);
}

function renderPerClassTable(metrics) {
    const pc = metrics.per_class;
    if (!pc) return "";
    let html = '<h4 style="margin:16px 0 8px;">Per-Class Metrics</h4><div class="table-wrap"><table><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>';
    for (const [cls, vals] of Object.entries(pc)) {
        html += `<tr><td>${cls}</td><td>${(vals.precision*100).toFixed(1)}%</td><td>${(vals.recall*100).toFixed(1)}%</td><td>${(vals.f1*100).toFixed(1)}%</td></tr>`;
    }
    html += '</tbody></table></div>';
    return html;
}

function renderConfusionMatrix(metrics) {
    const cm = metrics.confusion_matrix;
    const labels = metrics.class_labels;
    if (!cm || !labels) return "";
    const maxVal = Math.max(...cm.flat());
    let html = '<h4 style="margin:18px 0 8px;">Confusion Matrix</h4><div class="table-wrap"><table class="matrix-table"><thead><tr><th></th>';
    labels.forEach(l => html += `<th style="font-size:0.72rem;">${l.length > 12 ? l.slice(0,12)+'…' : l}</th>`);
    html += '</tr></thead><tbody>';
    cm.forEach((row, i) => {
        html += `<tr><th style="text-align:right;font-size:0.72rem;">${labels[i].length > 12 ? labels[i].slice(0,12)+'…' : labels[i]}</th>`;
        row.forEach((val, j) => {
            const pct = maxVal > 0 ? val / maxVal : 0;
            const cls = pct > 0.6 ? 'high' : pct > 0.2 ? 'mid' : '';
            html += `<td class="${cls}">${val}</td>`;
        });
        html += '</tr>';
    });
    html += '</tbody></table></div>';
    return html;
}

// ── Predict ──────────────────────────────────────────────────────────

async function loadPredictPage() {
    try {
        const res = await api("GET", "/api/training/");
        state.models = res.models || [];
        const sel = $("#predict-model-select");
        if (sel) {
            sel.innerHTML = '<option value="">Select a model...</option>' +
                state.models.map(m => `<option value="${m.model_id}">${m.model_name} — ${(m.metrics.test_accuracy*100).toFixed(1)}% accuracy</option>`).join("");
        }
    } catch (_) {}
}

async function runPrediction() {
    const modelId = $("#predict-model-select").value;
    const rawTexts = $("#predict-texts").value.trim();
    if (!modelId) return toast("Select a model first", "error");
    if (!rawTexts) return toast("Enter some texts to classify", "error");

    const texts = rawTexts.split("\n").map(t => t.trim()).filter(Boolean);

    setLoading("btn-predict", true);
    try {
        const result = await api("POST", "/api/prediction/", { model_id: modelId, texts });
        renderPredictions(result.predictions);
        toast(`Classified ${result.count} texts`, "success");
    } catch (e) {
        toast(e.message, "error");
    } finally {
        setLoading("btn-predict", false);
    }
}

function renderPredictions(predictions) {
    const container = $("#prediction-results");
    if (!container) return;
    container.innerHTML = predictions.map(p => {
        const scores = Object.entries(p.all_scores).sort((a, b) => b[1] - a[1]);
        const bars = scores.map(([label, score]) => `
            <div class="score-bar-item">
                <span class="bar-label">${label}</span>
                <div class="bar-track"><div class="bar-fill" style="width:${(score*100).toFixed(0)}%"></div></div>
                <span class="bar-value">${(score*100).toFixed(1)}%</span>
            </div>
        `).join("");
        return `
            <div class="prediction-card">
                <div class="pred-text">"${p.text}"</div>
                <div><span class="pred-label">${p.predicted_category}</span> <span class="pred-conf">(${(p.confidence*100).toFixed(1)}% confidence)</span></div>
                <div class="score-bar-wrap">${bars}</div>
            </div>
        `;
    }).join("");
}

// ── Evaluate ─────────────────────────────────────────────────────────

async function loadEvaluatePage() {
    try {
        const res = await api("GET", "/api/training/");
        state.models = res.models || [];
        const sel = $("#eval-model-select");
        if (sel) {
            sel.innerHTML = '<option value="">Select a model...</option>' +
                state.models.map(m => `<option value="${m.model_id}" data-gen="${m.generation_id}">${m.model_name} — ${(m.metrics.test_accuracy*100).toFixed(1)}%</option>`).join("");
        }
    } catch (_) {}
}

async function runEvaluation() {
    const sel = $("#eval-model-select");
    const modelId = sel.value;
    if (!modelId) return toast("Select a model first", "error");
    const genId = sel.selectedOptions[0].dataset.gen;
    if (!genId) return toast("No generation linked to this model", "error");

    setLoading("btn-evaluate", true);
    try {
        const result = await api("POST", "/api/evaluation/", { model_id: modelId, generation_id: genId });
        renderEvaluationResult(result);
        toast(`Evaluation complete: ${(result.accuracy*100).toFixed(1)}% accuracy`, "success");
    } catch (e) {
        toast(e.message, "error");
    } finally {
        setLoading("btn-evaluate", false);
    }
}

function renderEvaluationResult(result) {
    const container = $("#evaluation-results");
    if (!container) return;
    let html = `
        <div class="stats-grid">
            <div class="stat-card"><div class="label">Accuracy</div><div class="value green">${(result.accuracy*100).toFixed(1)}%</div></div>
            <div class="stat-card"><div class="label">Samples</div><div class="value blue">${result.n_samples}</div></div>
        </div>
    `;
    html += renderConfusionMatrix({ confusion_matrix: result.confusion_matrix, class_labels: result.class_labels });
    container.innerHTML = html;
}

// ── Quick Demo (pre-fill sample taxonomy) ────────────────────────────

function loadSampleTaxonomy() {
    $("#tax-name").value = "Social Media Narrative Taxonomy";
    $("#tax-desc").value = "Comprehensive narrative categories for classifying social media posts, tweets, comments, and threads across platforms.";
    taxonomyCategories = [
        { name: "Economic Anxiety", description: "Posts expressing worry or frustration about personal finances, inflation, cost of living, job insecurity, or economic downturn", keywords: "inflation, rent, groceries, layoffs, recession, paycheck, cost of living, wages, debt, unemployment" },
        { name: "Climate & Environment", description: "Social media content about climate change, environmental disasters, sustainability efforts, or green policy debate", keywords: "climate change, wildfire, flood, emissions, renewable energy, fossil fuels, carbon footprint, net zero, pollution, sustainability" },
        { name: "Tech Hype & AI Fear", description: "Posts celebrating or fearing technology advances — AI replacing jobs, new product launches, tech dystopia, or startup culture", keywords: "AI, ChatGPT, automation, robots, Silicon Valley, tech layoffs, AGI, machine learning, deepfake, startups" },
        { name: "Health & Wellness", description: "Content about physical/mental health, healthcare costs, fitness trends, pandemic aftermath, or wellness misinformation", keywords: "mental health, anxiety, therapy, vaccine, healthcare, gym, burnout, self-care, insurance, wellness" },
        { name: "Political Outrage", description: "Highly partisan posts expressing anger toward political figures, parties, policies, or perceived injustice in governance", keywords: "corrupt, rigged, politician, Congress, election, protest, censorship, freedom, government, outrage" },
        { name: "Social Justice & Equality", description: "Advocacy posts about racial equity, gender rights, LGBTQ+ issues, disability inclusion, or systemic discrimination", keywords: "equality, racism, BLM, feminism, LGBTQ, discrimination, privilege, inclusion, representation, justice" },
        { name: "Misinformation & Conspiracy", description: "Posts spreading unverified claims, conspiracy theories, distrust in institutions, or 'do your own research' rhetoric", keywords: "cover-up, mainstream media, they don't want you to know, hoax, wake up, conspiracy, deep state, propaganda, fake news, controlled" },
        { name: "Culture War & Identity", description: "Debates about cultural values, woke vs. traditional, cancel culture, immigration identity, or generational conflict", keywords: "cancel culture, woke, tradition, gen Z, boomer, immigrant, values, identity, culture war, political correctness" },
        { name: "Influencer & Hustle Culture", description: "Posts about personal branding, side hustles, crypto/NFT promotion, grindset mentality, or lifestyle flexing", keywords: "passive income, hustle, grind, crypto, NFT, entrepreneur, brand, followers, monetize, dropshipping" },
        { name: "Community & Feel-Good", description: "Wholesome or uplifting posts — acts of kindness, local community wins, heartwarming stories, or positive news", keywords: "wholesome, kindness, community, volunteer, hero, donate, reunion, faith in humanity, good news, inspire" },
        { name: "Breaking News & Crisis", description: "Real-time posts reacting to breaking events — natural disasters, shootings, geopolitical conflict, or major incidents", keywords: "breaking, developing, shooting, earthquake, explosion, war, emergency, evacuate, casualties, live updates" },
        { name: "Entertainment & Pop Culture", description: "Posts about movies, music, celebrities, memes, viral trends, gaming, or reality TV", keywords: "movie, album, concert, celebrity, meme, viral, streaming, Netflix, gaming, reality TV" },
    ];
    renderCategoryFields();
    toast("Social Media Narrative taxonomy loaded with 12 categories! Click 'Create Taxonomy' to save.", "info");
}

// ── Init ─────────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
    // Wire up nav links
    $$(".sidebar nav a").forEach(a => {
        a.addEventListener("click", (e) => {
            e.preventDefault();
            navigateTo(a.dataset.section);
        });
    });

    // Start on dashboard
    navigateTo("dashboard");
});
