"""
Self-hosted HTML fixtures for reproducible tasks.

Each fixture is a minimal HTML page served on localhost. The page exposes
a JS function `window.__webgyms_check()` that returns the current task
state as JSON — this is the ONLY DOM call we make, used purely for reward
computation (never for finding elements).
"""

CLICK_TARGET = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Click Task</title>
<style>
  body { margin:0; display:flex; justify-content:center; align-items:center;
         height:100vh; background:#f5f5f5; font-family:sans-serif; }
  .target { padding:16px 32px; font-size:18px; border-radius:8px; cursor:pointer;
            border:none; color:white; }
  .clicked { opacity:0.5; }
  #status { position:fixed; top:10px; left:10px; font-size:12px; color:#999; }
</style></head>
<body>
<div id="status">Click the button</div>
<button class="target" id="target"
  style="background:BUTTON_COLOR; position:absolute; left:BUTTON_X px; top:BUTTON_Y px;"
  onclick="this.classList.add('clicked'); document.getElementById('status').textContent='CLICKED'">
  TARGET_TEXT
</button>
<script>
window.__webgyms_check = () => JSON.stringify({
  clicked: document.getElementById('target').classList.contains('clicked'),
  target_text: 'TARGET_TEXT',
  target_x: TARGET_X, target_y: TARGET_Y
});
</script>
</body></html>"""

TYPE_FIELD = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Type Task</title>
<style>
  body { margin:40px; font-family:sans-serif; background:#f5f5f5; }
  label { display:block; margin-bottom:8px; font-weight:bold; }
  input { padding:10px; font-size:16px; width:300px; border:1px solid #ccc; border-radius:4px; }
  .fields { display:flex; flex-direction:column; gap:20px; max-width:400px; }
</style></head>
<body>
<h2>FORM_TITLE</h2>
<div class="fields">FIELD_HTML</div>
<script>
window.__webgyms_check = () => {
  const fields = {};
  document.querySelectorAll('input').forEach(el => {
    fields[el.name] = { value: el.value, expected: el.dataset.expected };
  });
  return JSON.stringify({ fields, all_correct: Object.values(fields).every(f => f.value === f.expected) });
};
</script>
</body></html>"""

SEARCH_PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Search</title>
<style>
  body { margin:0; font-family:sans-serif; background:#fff; }
  .header { padding:20px; text-align:center; }
  .header h1 { font-size:48px; margin:40px 0 20px; }
  .search-box { display:flex; justify-content:center; gap:8px; }
  input { padding:12px; font-size:16px; width:400px; border:1px solid #ccc; border-radius:24px; padding-left:20px; }
  button { padding:12px 24px; font-size:14px; background:#4285f4; color:white; border:none; border-radius:24px; cursor:pointer; }
  .results { padding:20px 60px; display:none; }
  .result { margin-bottom:20px; }
  .result a { color:#1a0dab; font-size:18px; text-decoration:none; }
  .result .url { color:#006621; font-size:13px; }
  .result .snippet { color:#545454; font-size:14px; margin-top:4px; }
</style></head>
<body>
<div class="header">
  <h1>🔍 SearchGyms</h1>
  <div class="search-box">
    <input id="q" type="text" placeholder="Search..." autofocus>
    <button onclick="search()">Search</button>
  </div>
</div>
<div class="results" id="results"></div>
<script>
const DB = SEARCH_DB;
function search() {
  const q = document.getElementById('q').value.toLowerCase().trim();
  const results = DB.filter(r => r.keywords.some(k => q.includes(k)));
  const el = document.getElementById('results');
  if (results.length) {
    el.innerHTML = results.map(r =>
      '<div class="result"><a href="#" onclick="navigate(\\'' + r.id + '\\')">'+r.title+'</a>' +
      '<div class="url">'+r.url+'</div><div class="snippet">'+r.snippet+'</div></div>'
    ).join('');
    el.style.display = 'block';
    document.title = q + ' - Search Results';
  } else {
    el.innerHTML = '<p>No results found for "'+q+'"</p>';
    el.style.display = 'block';
  }
}
function navigate(id) { document.title = 'VISITED:' + id; }
document.getElementById('q').addEventListener('keydown', e => { if(e.key==='Enter') search(); });
window.__webgyms_check = () => JSON.stringify({
  query: document.getElementById('q').value,
  results_visible: document.getElementById('results').style.display === 'block',
  visited: document.title.startsWith('VISITED:') ? document.title.slice(8) : null,
  title: document.title
});
</script>
</body></html>"""

NAV_PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>PAGE_TITLE</title>
<style>
  body { margin:0; font-family:sans-serif; }
  nav { background:#333; padding:10px 20px; display:flex; gap:16px; }
  nav a { color:white; text-decoration:none; font-size:14px; }
  nav a:hover { text-decoration:underline; }
  main { padding:20px; }
  h1 { margin-top:0; }
  .section { margin:20px 0; padding:20px; background:#f9f9f9; border-radius:8px; }
</style></head>
<body>
<nav>NAV_LINKS</nav>
<main>
<h1>PAGE_TITLE</h1>
PAGE_CONTENT
</main>
<script>
window.__webgyms_check = () => JSON.stringify({
  page: document.title,
  scroll_y: window.scrollY,
  scroll_max: document.documentElement.scrollHeight - window.innerHeight,
  visible_text: document.body.innerText.slice(0, 500)
});
</script>
</body></html>"""
