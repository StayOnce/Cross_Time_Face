// 检查登录状态
const currentUser = sessionStorage.getItem('currentUser');
const currentRole = sessionStorage.getItem('currentRole');
if (!currentUser || currentRole !== 'user') {
    window.location.href = '/';
}

let currentPage = 'recognize';

const contentArea = document.getElementById('content-area');
const navItems = document.querySelectorAll('#nav-menu li');

// 菜单点击切换
navItems.forEach(item => {
    item.addEventListener('click', () => {
        navItems.forEach(i => i.classList.remove('active'));
        item.classList.add('active');
        currentPage = item.dataset.page;
        loadPage(currentPage);
    });
});

// 初始化加载默认页面
loadPage('recognize');

function loadPage(page) {
    if (page === 'recognize') renderRecognize();
    else if (page === 'history') renderHistory();
}

// ---------- 人脸识别 ----------
function renderRecognize() {
    contentArea.innerHTML = `
        <div class="card">
            <h3>上传照片（可多选）</h3>
            <div class="upload-area" id="upload-area">
                <p>点击或拖拽图片至此</p>
                <input type="file" id="file-input" multiple accept="image/*" hidden>
            </div>
            <div class="image-preview" id="preview"></div>
            <button class="btn" id="start-infer" style="margin-top: 15px;" disabled>开始识别</button>
        </div>
        <div id="infer-results"></div>
    `;

    const uploadArea = document.getElementById('upload-area');
    const fileInput = document.getElementById('file-input');
    const preview = document.getElementById('preview');
    const startBtn = document.getElementById('start-infer');
    let selectedFiles = [];

    uploadArea.addEventListener('click', () => fileInput.click());
    uploadArea.addEventListener('dragover', (e) => e.preventDefault());
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        handleFiles(e.dataTransfer.files);
    });

    fileInput.addEventListener('change', (e) => handleFiles(e.target.files));

    function handleFiles(files) {
        selectedFiles = Array.from(files).filter(f => /\.(jpg|jpeg|png|bmp|webp)$/i.test(f.name));
        preview.innerHTML = '';
        selectedFiles.forEach(f => {
            const reader = new FileReader();
            reader.onload = (e) => {
                const img = document.createElement('img');
                img.src = e.target.result;
                img.className = 'image-preview-item';
                preview.appendChild(img);
            };
            reader.readAsDataURL(f);
        });
        startBtn.disabled = selectedFiles.length === 0;
    }

    startBtn.addEventListener('click', async () => {
        const formData = new FormData();
        selectedFiles.forEach(f => formData.append('images', f));
        formData.append('operator', currentUser);
        const res = await fetch('/infer', { method: 'POST', body: formData });
        const data = await res.json();
        displayResults(data.data);
    });

    function displayResults(results) {
    const resultsDiv = document.getElementById('infer-results');
    resultsDiv.innerHTML = '<h3><i class="fas fa-list"></i> 识别结果</h3>';
    if (results.length === 0) {
        resultsDiv.innerHTML += '<p class="no-data">无结果</p>';
        return;
    }
    results.forEach((item, index) => {
        const info = item.file_info || {};
        const species = info.species === 'human' ? '人类' : (info.species === 'animal' ? '动物' : '未知');
        const displayId = info.display_id || '—';
        const age = info.age ? `年龄：${info.age}` : '';
        const yearFromInfo = info.year ? `年份：${info.year}` : '';
        const remark = info.remark || '';
        const testYear = item.test_year ? `文件名年份：${item.test_year}` : '';

        const html = `
            <div class="card result-item">
                <div style="display: flex; gap: 1.5rem; align-items: flex-start;">
                    <img src="${item.test_url}" style="width: 100px; height: 100px; object-fit: cover; border-radius: 12px; border: 1px solid #e2e8f0;">
                    <div style="flex:1;">
                        <h4 style="margin-top:0; display: flex; align-items: center; gap:0.5rem;">
                            <span class="badge">#${index+1}</span> 测试文件：${item.test_id}
                        </h4>
                        <p><strong>物种：</strong>${species}</p>
                        <p><strong>ID/姓名：</strong>${displayId}</p>
                        ${age ? `<p>${age}</p>` : ''}
                        ${yearFromInfo ? `<p>${yearFromInfo}</p>` : ''}
                        ${testYear ? `<p>${testYear}</p>` : ''}
                        ${remark ? `<p><strong>备注：</strong>${remark}</p>` : ''}
                    </div>
                </div>
                <h5 style="margin: 1rem 0 0.5rem 0;">相似度前三（训练库匹配）</h5>
                ${item.matches.slice(0,3).map(m => `
                    <div class="match-item">
                        <img src="${m.train_url}" alt="">
                        <div>
                            <p>ID/姓名：${m.original_id} | 年份：${parseYearFromPath(m.train_url)} | 相似度：${m.score}%</p>
                            <p>${m.age_diff !== undefined ? `年龄差：${m.age_diff}` : (m.year_diff !== undefined ? `年份差：${m.year_diff}` : '')}</p>
                        </div>
                    </div>
                `).join('')}
            </div>
        `;
        resultsDiv.innerHTML += html;
    });
}
}

// 辅助函数：从URL提取年份
function extractYear(url) {
    const match = url.match(/(19|20)\d{2}/);
    return match ? match[0] : null;
}
function parseYearFromPath(path) {
    const parts = path.split('/');
    const filename = parts[parts.length-1];
    return extractYear(filename);
}

// ---------- 历史记录 ----------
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
        renderHistory(); // 刷新
    });
}

document.getElementById('logout-btn').addEventListener('click', () => {
    sessionStorage.clear();
    window.location.href = '/';
});