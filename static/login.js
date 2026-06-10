document.getElementById('login-btn').addEventListener('click', async () => {
    const username = document.getElementById('username').value;
    const password = document.getElementById('password').value;
    const res = await fetch('/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username, password })
    });
    const data = await res.json();
    if (data.success) {
        // 存储用户信息到 sessionStorage
        sessionStorage.setItem('currentUser', username);
        sessionStorage.setItem('currentRole', data.role);
        // 根据角色跳转
        if (data.role === 'admin') {
            window.location.href = '/admin';
        } else {
            window.location.href = '/user';
        }
    } else {
        document.getElementById('login-error').textContent = data.msg;
    }
});