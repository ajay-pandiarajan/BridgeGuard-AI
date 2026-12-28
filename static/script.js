const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);
const root = document.documentElement;
const nav = $('#nav');

let timer;
function toast(t) {
  $('#toast').textContent = t;
  clearTimeout(timer);
  timer = setTimeout(() => $('#toast').textContent = '', 2000);
}

// Put your profile links here
const links = { github: '', instagram: '', twitter: '' };
$$('[data-link]').forEach(a => {
  const url = links[a.dataset.link];
  if (url) { a.href = url; a.target = '_blank'; a.rel = 'noopener'; }
  else { a.href = '#'; a.onclick = (e) => { e.preventDefault(); toast('Link not added yet'); }; }
});

function go(view) {
  if (view !== 'scan') stopCamera();
  root.dataset.view = view;
  nav.classList.remove('mini');
  $$('#nav [data-go]').forEach(b => b.classList.toggle('on', b.dataset.go === view));
  scrollTo(0, 0);
  // restart the donut animation
  const arc = $('.arc');
  arc.style.strokeDashoffset = 100;
  if (view === 'scan') setTimeout(() => arc.style.strokeDashoffset = 100 - 68, 100);
}
$$('[data-go]').forEach(b => b.onclick = () => go(b.dataset.go));

// Menu collapses on scroll down, expands on tap or scroll up
let lastY = 0;
addEventListener('scroll', () => {
  if (Math.abs(scrollY - lastY) < 8) return;
  nav.classList.toggle('mini', scrollY > lastY && scrollY > 40);
  lastY = scrollY;
}, { passive: true });
$('#menu').onclick = () => nav.classList.remove('mini');

// Theme
function setTheme(dark) {
  root.dataset.theme = dark ? 'dark' : 'light';
  $('#dark').checked = dark;
  try { localStorage.setItem('bg-theme', root.dataset.theme); } catch (e) {}
}
$('#dark').onchange = (e) => setTheme(e.target.checked);
try { setTheme(localStorage.getItem('bg-theme') === 'dark'); } catch (e) {}

// Dashboard: only your own scans, kept in this browser
let scans = [];
try { scans = JSON.parse(localStorage.getItem('bg-scans')) || []; } catch (e) {}
function render() {
  const n = scans.length;
  const cracked = scans.filter(s => s.cracked).length;
  const critical = scans.filter(s => s.cracked && s.score >= 90).length;
  const week = scans.filter(s => s.t > Date.now() - 6048e5).length;
  const card = (label, value, badge, cls) => `<div class="glass stat ${cls}"><em>${badge}</em>${label}<b>${n ? value : '—'}</b><i><u style="width:${n ? value / n * 100 : 0}%"></u></i></div>`;
  $('#stats').innerHTML = card('Scans done', n, `+${week} this week`, '') + card('Cracks found', cracked, 'Alert', 'amber') + card('Active critical risks', critical, 'Critical', 'red');
  const last = scans.slice(-10);
  const points = last.map((s, i) => {
    const a = i / last.length * 2 * Math.PI, r = (s.cracked ? s.score : 0) * .9;
    return `${100 + r * Math.sin(a)},${100 - r * Math.cos(a)}`;
  });
  $('#radar').innerHTML = n ? `<svg viewBox="0 0 200 200" role="img" aria-label="Scores: ${last.map(s => s.cracked ? Math.round(s.score) : 0).join(', ')}">
    <polygon points="${points.join(' ')}" fill="#5856d655" stroke="#8b5cf6" stroke-width="2"/>
    ${points.map(p => `<circle cx="${p.split(',')[0]}" cy="${p.split(',')[1]}" r="4" fill="#8b5cf6"/>`).join('')}</svg>` : '<small>No scans yet</small>';
  $('#clear').hidden = !n;
}
function save() {
  try { localStorage.setItem('bg-scans', JSON.stringify(scans)); } catch (e) {}
  render();
}
$('#clear').onclick = () => { scans = []; save(); };
$('#bell').onclick = () => toast('No new notifications');
render();

// Scanner
let stream, report, busy;
function stopCamera() {
  stream?.getTracks().forEach(t => t.stop());
  stream = null;
  $('#video').hidden = true;
  $('#camera').textContent = 'Camera';
}
async function analyze(file) {
  if (!file || busy) return;
  busy = true;
  stopCamera();
  report = null;
  URL.revokeObjectURL($('#preview').src);
  $('#preview').src = URL.createObjectURL(file);
  $('#preview').hidden = false;
  $('#hint').hidden = $('#result').hidden = true;
  $('#title').textContent = 'Analyzing...';
  $('#camera').disabled = $('#browse').disabled = true;
  const body = new FormData();
  body.append('image', file);
  try {
    const res = await fetch('/api/predict', { method: 'POST', body });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Request failed');
    const cracked = data.label === 'Cracked';
    const text = `${data.label} (${data.confidence.toFixed(1)}%)`;
    scans.push({ cracked, score: data.confidence, t: Date.now() });
    save();
    report = `${new Date().toLocaleString()}\nImage: ${file.name}\nResult: ${text}`;
    $('#title').textContent = cracked ? 'Crack Detected' : 'No Crack Detected';
    $('#result').textContent = `${text}. An inspector should verify this result.`;
  } catch (err) {
    $('#title').textContent = 'Scan failed';
    $('#result').textContent = err.message;
  }
  $('#result').hidden = false;
  $('#camera').disabled = $('#browse').disabled = busy = false;
}
$('#browse').onclick = () => $('#file').click();
$$('#file, #shot').forEach(input => input.onchange = () => { analyze(input.files[0]); input.value = ''; });
$('#camera').onclick = async () => {
  const v = $('#video');
  if (stream) {
    if (!v.videoWidth) return;
    const c = document.createElement('canvas');
    c.width = v.videoWidth; c.height = v.videoHeight;
    c.getContext('2d').drawImage(v, 0, 0);
    c.toBlob(b => analyze(new File([b], 'camera.jpg', { type: 'image/jpeg' })), 'image/jpeg', .92);
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
    if (root.dataset.view !== 'scan') return stopCamera();
    v.srcObject = stream;
    v.hidden = false;
    $('#preview').hidden = $('#hint').hidden = true;
    $('#camera').textContent = 'Capture';
  } catch (e) { $('#shot').click(); }
};
$('#report').onclick = () => {
  if (!report) return toast('Scan an image first');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([`BridgeGuard AI inspection report\n\n${report}\n\nAI result, not yet verified by an inspector.`], { type: 'text/plain' }));
  a.download = 'inspection-report.txt';
  a.click();
  URL.revokeObjectURL(a.href);
};
