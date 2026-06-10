// 检查登录状态
const currentUser = sessionStorage.getItem('currentUser');
const currentRole = sessionStorage.getItem('currentRole');
if (!currentUser || currentRole !== 'admin') {
    window.location.href = '/';
}

let currentPage = 'metrics';

const contentArea = document.getElementById('content-area');
const navItems = document.querySelectorAll('#nav-menu li');

navItems.forEach(item => {
    item.addEventListener('click', () => {
        navItems.forEach(i => i.classList.remove('active'));
        item.classList.add('active');
        currentPage = item.dataset.page;
        loadPage(currentPage);
    });
});

loadPage('metrics');

function loadPage(page) {
    if (page === 'metrics') renderMetrics();
    else if (page === 'persons') renderPersons();
    else if (page === 'history') renderHistory();
    else if (page === 'stats') renderStats();
}

// ---------- 模型性能 ----------
async function renderMetrics() {
    const metricsRes = await fetch('/api/metrics');
    const metricsData = await metricsRes.json();
    const humanMetrics = metricsData.data?.human;
    const animalMetrics = metricsData.data?.animal;

    // 获取人类损失
    const humanLossRes = await fetch('/api/loss_history/human');
    const humanLossData = humanLossRes.ok ? await humanLossRes.json() : { data: null };
    // 获取动物损失
    const animalLossRes = await fetch('/api/loss_history/animal');
    const animalLossData = animalLossRes.ok ? await animalLossRes.json() : { data: null };

    contentArea.innerHTML = `
        <div class="card">
            <h3>模型性能指标</h3>
            <div style="display: flex; gap: 30px; flex-wrap: wrap;">
                <!-- 人类指标 -->
                <div style="flex: 1; min-width: 250px;">
                    <h4>人类模型</h4>
                    <div style="background: #0571D4; color: white; padding: 15px; border-radius: 8px; margin-bottom: 10px;">
                        <div>Accuracy</div>
                        <div style="font-size: 1.8rem;">${humanMetrics ? (humanMetrics.accuracy * 100).toFixed(2) : 'N/A'}%</div>
                    </div>
                    <div style="background: #0F648D; color: white; padding: 15px; border-radius: 8px; margin-bottom: 10px;">
                        <div>Rank-1</div>
                        <div style="font-size: 1.8rem;">${humanMetrics ? (humanMetrics.rank1 * 100).toFixed(2) : 'N/A'}%</div>
                    </div>
                    <div style="background: #0571D4; color: white; padding: 15px; border-radius: 8px;">
                        <div>TAR@FAR=0.1</div>
                        <div style="font-size: 1.8rem;">${humanMetrics ? (humanMetrics['tar@far0.1'] * 100).toFixed(2) : 'N/A'}%</div>
                    </div>
                </div>
                <!-- 动物指标 -->
                <div style="flex: 1; min-width: 250px;">
                    <h4>动物模型</h4>
                    <div style="background: #0571D4; color: white; padding: 15px; border-radius: 8px; margin-bottom: 10px;">
                        <div>Accuracy</div>
                        <div style="font-size: 1.8rem;">${animalMetrics ? (animalMetrics.accuracy * 100).toFixed(2) : 'N/A'}%</div>
                    </div>
                    <div style="background: #0F648D; color: white; padding: 15px; border-radius: 8px; margin-bottom: 10px;">
                        <div>Rank-1</div>
                        <div style="font-size: 1.8rem;">${animalMetrics ? (animalMetrics.rank1 * 100).toFixed(2) : 'N/A'}%</div>
                    </div>
                    <div style="background: #0571D4; color: white; padding: 15px; border-radius: 8px;">
                        <div>TAR@FAR=0.1</div>
                        <div style="font-size: 1.8rem;">${animalMetrics ? (animalMetrics['tar@far0.1'] * 100).toFixed(2) : 'N/A'}%</div>
                    </div>
                </div>
            </div>
            <h4 style="margin-top: 30px;">训练损失曲线</h4>
            <div style="display: flex; gap: 20px; flex-wrap: wrap;">
                <div style="flex: 1; min-width: 300px;">
                    <h5>人类模型损失</h5>
                    <canvas id="human-loss-chart" width="400" height="200"></canvas>
                </div>
                <div style="flex: 1; min-width: 300px;">
                    <h5>动物模型损失</h5>
                    <canvas id="animal-loss-chart" width="400" height="200"></canvas>
                </div>
            </div>
        </div>
    `;

    if (humanLossData.data) {
        const ctxHuman = document.getElementById('human-loss-chart').getContext('2d');
        new Chart(ctxHuman, {
            type: 'line',
            data: {
                labels: humanLossData.data.map((_, i) => `Epoch ${i+1}`),
                datasets: [{
                    label: 'Human Loss',
                    data: humanLossData.data,
                    borderColor: '#0571D4',
                    tension: 0.1
                }]
            }
        });
    }
    if (animalLossData.data) {
        const ctxAnimal = document.getElementById('animal-loss-chart').getContext('2d');
        new Chart(ctxAnimal, {
            type: 'line',
            data: {
                labels: animalLossData.data.map((_, i) => `Epoch ${i+1}`),
                datasets: [{
                    label: 'Animal Loss',
                    data: animalLossData.data,
                    borderColor: '#0F648D',
                    tension: 0.1
                }]
            }
        });
    }
}

// ---------- 人员管理 ----------
async function renderPersons() {
    const res = await fetch('/get_persons');
    const data = await res.json();
    const persons = data.data;

    contentArea.innerHTML = `
        <div class="card">
            <h3><i class="fas fa-paw"></i> 生物管理</h3>
            <div style="display: flex; gap: 1rem; margin-bottom: 1.5rem; align-items: center;">
                <input type="text" id="search-person" placeholder="搜索ID/姓名..." style="flex:1; padding:0.5rem; border:1px solid #e2e8f0; border-radius:8px;">
                <select id="species-filter" style="padding:0.5rem; border:1px solid #e2e8f0; border-radius:8px;">
                    <option value="all">全部物种</option>
                    <option value="human">人类</option>
                    <option value="animal">动物</option>
                </select>
                <button class="btn" id="add-person-btn"><i class="fas fa-plus"></i> 添加生物</button>
            </div>
            <table>
                <thead>
                    <tr><th>物种</th><th>ID/名称</th><th>图片数量</th><th>操作</th></tr>
                </thead>
                <tbody id="person-table-body">
                    <!-- 动态填充 -->
                </tbody>
            </table>
        </div>
        <div id="add-person-modal" class="modal" style="display:none;">
            <h4>新增生物</h4>
            <input type="text" id="new-person-id" placeholder="ID/名称">
            <select id="new-person-species">
                <option value="human">人类</option>
                <option value="animal">动物</option>
            </select>
            <input type="file" id="new-person-images" multiple accept="image/*">
            <div class="modal-actions">
                <button class="btn" id="save-person">保存</button>
                <button class="btn" id="cancel-person">取消</button>
            </div>
        </div>
    `;

    const tbody = document.getElementById('person-table-body');
    const searchInput = document.getElementById('search-person');
    const speciesFilter = document.getElementById('species-filter');
    const addBtn = document.getElementById('add-person-btn');
    const modal = document.getElementById('add-person-modal');
    const saveBtn = document.getElementById('save-person');
    const cancelBtn = document.getElementById('cancel-person');

    function renderTable() {
        const searchTerm = searchInput.value.toLowerCase();
        const species = speciesFilter.value;
        const filtered = persons.filter(p => {
            if (species !== 'all' && p.species !== species) return false;
            if (searchTerm && !p.person_id.toLowerCase().includes(searchTerm)) return false;
            return true;
        });

        tbody.innerHTML = filtered.map(p => `
            <tr>
                <td>${p.species === 'human' ? '人类' : '动物'}</td>
                <td>${p.person_id}</td>
                <td>${p.face_count}</td>
                <td>
                    <button class="btn btn-sm btn-danger" data-id="${p.person_id}" data-species="${p.species}">
                        <i class="fas fa-trash"></i> 删除
                    </button>
                </td>
            </tr>
        `).join('');

        // 绑定删除事件
        document.querySelectorAll('[data-id]').forEach(btn => {
            btn.addEventListener('click', async (e) => {
                const id = e.currentTarget.dataset.id;
                const species = e.currentTarget.dataset.species;
                if (confirm(`确定删除 ${species === 'human' ? '人类' : '动物'} ${id} 吗？`)) {
                    await fetch('/delete_person', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ person_id: id, species: species })
                    });
                    renderPersons(); // 刷新
                }
            });
        });
    }

    searchInput.addEventListener('input', renderTable);
    speciesFilter.addEventListener('change', renderTable);

    // 添加人员
    addBtn.addEventListener('click', () => {
        modal.style.display = 'block';
    });
    cancelBtn.addEventListener('click', () => {
        modal.style.display = 'none';
    });
    saveBtn.addEventListener('click', async () => {
        const personId = document.getElementById('new-person-id').value;
        const species = document.getElementById('new-person-species').value;
        const files = document.getElementById('new-person-images').files;
        const formData = new FormData();
        formData.append('person_id', personId);
        formData.append('species', species);
        Array.from(files).forEach(f => formData.append('images', f));
        await fetch('/add_person', { method: 'POST', body: formData });
        modal.style.display = 'none';
        renderPersons(); // 刷新
    });

    renderTable();
}

// ---------- 历史记录（复用用户界面的逻辑） ----------
async function renderHistory() {
    const res = await fetch('/get_history');
    const data = await res.json();
    const history = data.data;
    contentArea.innerHTML = `
        <div class="card">
            <h3>历史记录</h3>
            <button class="btn" id="export-csv">导出CSV</button>
            <button class="btn btn-danger" id="clear-history">清空</button>
            <table>
                <thead><tr><th>时间</th><th>测试图片</th><th>测试ID</th><th>匹配ID</th><th>相似度</th><th>是否匹配</th><th>年份差</th><th>操作员</th></tr></thead>
                <tbody>
                    ${history.map(r => `<tr>
                        <td>${r.time}</td>
                        <td><img src="${r.test_url}" style="width: 50px; height: 50px; object-fit: cover;"></td>
                        <td>${r.test_id}</td>
                        <td>${r.matched_id}</td>
                        <td>${r.score}%</td>
                        <td>${r.is_same ? '是' : '否'}</td>
                        <td>${r.year_diff ?? ''}</td>
                        <td>${r.operator}</td>
                    </tr>`).join('')}
                </tbody>
            </table>
        </div>
    `;
    document.getElementById('export-csv').addEventListener('click', () => {
        window.location.href = '/export_csv';
    });
    document.getElementById('clear-history').addEventListener('click', async () => {
        await fetch('/clear_history', { method: 'POST' });
        renderHistory();
    });
}

// ---------- 系统统计 ----------
async function renderStats() {
    const res = await fetch('/stats');
    const data = await res.json();
    const s = data.data;
    contentArea.innerHTML = `
        <div class="card">
            <h3><i class="fas fa-chart-simple"></i> 系统统计</h3>
            <div class="stat-grid">
                <div class="stat-card"><span class="stat-label">总人数</span><span class="stat-value">${s.total_human}</span></div>
                <div class="stat-card"><span class="stat-label">总动物个体</span><span class="stat-value">${s.total_animal}</span></div>
                <div class="stat-card"><span class="stat-label">总识别次数</span><span class="stat-value">${s.total_infers}</span></div>
                <div class="stat-card"><span class="stat-label">今日识别</span><span class="stat-value">${s.today_infers}</span></div>
                <div class="stat-card"><span class="stat-label">平均相似度</span><span class="stat-value">${s.avg_score}%</span></div>
                <div class="stat-card"><span class="stat-label">匹配率</span><span class="stat-value">${s.match_rate}%</span></div>
            </div>
            <div style="display: flex; gap: 1.5rem; margin-top: 1.5rem; flex-wrap: wrap;">
                <div style="flex: 1 1 300px; min-width: 250px;">
                    <h4>近7天识别量</h4>
                    <div style="position: relative; width: 100%; height: 200px;">
                        <canvas id="weekly-chart" style="width:100%; height:100%;"></canvas>
                    </div>
                </div>
                <div style="flex: 1 1 300px; min-width: 250px;">
                    <h4>年份跨度分布</h4>
                    <div style="position: relative; width: 100%; height: 200px;">
                        <canvas id="span-chart" style="width:100%; height:100%;"></canvas>
                    </div>
                </div>
            </div>
        </div>
    `;

    // 绘制周统计
    new Chart(document.getElementById('weekly-chart'), {
        type: 'bar',
        data: {
            labels: s.weekly.map(w => w.day),
            datasets: [{
                label: '识别次数',
                data: s.weekly.map(w => w.count),
                backgroundColor: '#0571D4'
            }]
        },
        options: { responsive: true, maintainAspectRatio: false }
    });
    // 绘制跨度分布饼图
    new Chart(document.getElementById('span-chart'), {
        type: 'pie',
        data: {
            labels: Object.keys(s.span_dist),
            datasets: [{
                data: Object.values(s.span_dist),
                backgroundColor: ['#0F648D', '#0571D4', '#1e1e1e', '#dadff9']
            }]
        },
        options: { responsive: true, maintainAspectRatio: false }
    });
}

document.getElementById('logout-btn').addEventListener('click', () => {
    sessionStorage.clear();
    window.location.href = '/';
});