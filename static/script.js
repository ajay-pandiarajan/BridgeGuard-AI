const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);
const root = document.documentElement;

// Icons drawn as SVG paths (SF Symbols cannot be used on the web)
const icons = {
  grid: 'M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z',
  scan: 'M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M9 9h6v6H9z',
  building: 'M5 21V4h10v17M15 9h4v12M3 21h18M8 8h4M8 12h4M8 16h4',
  chart: 'M4 20V12M10 20V5M16 20V9M3 21h18', doc: 'M6 3h9l4 4v14H6zM9 12h7M9 16h7',
  gear: 'M12 9a3 3 0 100 6 3 3 0 000-6zM12 3v3M12 18v3M3 12h3M18 12h3M6 6l2 2M16 16l2 2M6 18l2-2M16 8l2-2',
  share: 'M12 15V4M8 8l4-4 4 4M6 12v8h12v-8', search: 'M10 4a6 6 0 100 12 6 6 0 000-12zM15 15l5 5',
  alert: 'M12 3L2 21h20zM12 10v5M12 18v.1', target: 'M12 3a9 9 0 100 18 9 9 0 000-18zM12 8a4 4 0 100 8 4 4 0 000-8z',
  user: 'M12 4a4 4 0 100 8 4 4 0 000-8zM4 21c1-8 15-8 16 0', bell: 'M6 17v-6a6 6 0 0112 0v6l2 1H4zM10 21h4',
  half: 'M12 3a9 9 0 100 18 9 9 0 000-18zM12 3v18', wifi: 'M3 9c5-5 13-5 18 0M6 13c4-3 8-3 12 0M12 18v.1M4 4l16 16',
  help: 'M12 3a9 9 0 100 18 9 9 0 000-18zM9 9c1-3 7-2 5 1l-2 2v2M12 17v.1',
  camera: 'M3 8h4l2-3h6l2 3h4v11H3zM12 10a3 3 0 100 6 3 3 0 000-6z', folder: 'M3 6h6l2 3h10v10H3z'
};
$$('[data-i]').forEach(e => e.insertAdjacentHTML('afterbegin', `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="${icons[e.dataset.i]}"/></svg>`));

let timer;
function toast(t) {
  $('#toast').textContent = t;
  clearTimeout(timer);
  timer = setTimeout(() => $('#toast').textContent = '', 2000);
}
function go(v) {
  if (v !== 'scan') stopCamera();
  root.dataset.view = v;
  $$('#nav [data-go]').forEach(b => b.classList.toggle('on', b.dataset.go === v));
  scrollTo(0, 0);
}
$$('[data-go]').forEach(b => b.onclick = () => go(b.dataset.go));
$$('[data-msg]').forEach(b => b.onclick = () => toast(b.dataset.msg || 'Not built yet'));

const media = matchMedia('(prefers-color-scheme: dark)');
let theme = 'light';
try { theme = localStorage.getItem('bg-theme') || 'light'; } catch (e) {}
function setTheme(t) {
  theme = t;
  const dark = t === 'dark' || (t === 'system' && media.matches);
  root.dataset.theme = dark ? 'dark' : 'light';
  $$('.dark').forEach(c => c.checked = dark);
  $$('[data-theme-set]').forEach(b => b.classList.toggle('on', b.dataset.themeSet === t));
  try { localStorage.setItem('bg-theme', t); } catch (e) {}
}
$$('.dark').forEach(c => c.onchange = () => setTheme(c.checked ? 'dark' : 'light'));
$$('[data-theme-set]').forEach(b => b.onclick = () => setTheme(b.dataset.themeSet));
media.onchange = () => setTheme(theme);

// Smooth sample chart
$$('.chart').forEach(el => {
  const c = el.classList.contains('green') ? '#34c759' : '#5856d6';
  const path = 'M30 104C70 100 80 90 120 84S170 88 195 70S250 62 290 18';
  el.innerHTML = `<svg viewBox="0 0 300 130" role="img" aria-label="Sample growth curve">
  ${[0, 5, 10, 15, 20].map(v => `<text x="0" y="${113 - v * 5}" font-size="8" fill="#8e8e93">${v}%</text><path d="M24 ${110 - v * 5}H295" stroke="#8884" stroke-width=".5"/>`).join('')}
  <path d="${path}V110H30Z" fill="${c}" opacity=".15"/><path d="${path}" fill="none" stroke="${c}" stroke-width="2"/><circle cx="290" cy="18" r="3.5" fill="${c}"/>
  ${['Apr','May','Jun','Jul','Aug','Sep','Oct'].map((m, i) => `<text x="${30 + i * 41}" y="125" font-size="8" fill="#8e8e93">${m}</text>`).join('')}</svg>`;
});

// Bridge illustration with stress colours
let b = `<defs><linearGradient id="heat"><stop stop-color="#2f6fed"/><stop offset=".3" stop-color="#34c759"/><stop offset=".5" stop-color="#ffcc00"/><stop offset=".65" stop-color="#ff3b30"/><stop offset="1" stop-color="#2f6fed"/></linearGradient></defs>`;
[0, 22].forEach(d => {
  b += `<g transform="translate(${d},${-d / 2})" fill="none" stroke="#4a6fa5" stroke-width="2"><path d="M10 150Q50 130 85 35Q150 150 215 15Q245 85 290 90"/><path d="M85 35V170M215 15V140" stroke-width="5"/>`;
  for (let x = 30; x < 280; x += 16) b += `<path d="M${x} ${150 - (x - 10) * .21}v-30" stroke-width=".8"/>`;
  b += '</g>';
});
$('#bridge').innerHTML = b + '<path d="M10 150L290 91L312 80L32 139Z" fill="url(#heat)"/>';

// Scanner
let photo, stream, last;
function stopCamera() {
  stream?.getTracks().forEach(t => t.stop());
  stream = null;
  $('#video').hidden = true;
  $('#camera').lastChild.textContent = 'Camera';
}
async function analyze(file) {
  if (!file) return;
  stopCamera();
  const id = photo = file;
  last = null;
  URL.revokeObjectURL($('#preview').src);
  $('#preview').src = URL.createObjectURL(file);
  $('#preview').hidden = false;
  $('#hint').hidden = true;
  $('#tag').hidden = true;
  $('#title').textContent = 'Analyzing...';
  $('#result').hidden = true;
  const body = new FormData();
  body.append('image', file);
  try {
    const res = await fetch('/api/predict', { method: 'POST', body });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Request failed');
    if (id !== photo) return;
    const cracked = data.label === 'Cracked';
    const conf = data.confidence.toFixed(1) + '%';
    last = `${new Date().toLocaleString()}\nImage: ${file.name}\nResult: ${data.label} (${conf})`;
    $('#title').textContent = cracked ? 'Crack Detected' : 'No Crack Detected';
    $('#tag').innerHTML = '';
    const s = document.createElement('span');
    s.textContent = `${data.label} (${conf})`;
    $('#tag').append(s);
    $('#tag').hidden = false;
    $('#result').textContent = cracked ? '⚠ Inspector check recommended' : 'An inspector should still verify this result';
  } catch (err) {
    if (id !== photo) return;
    $('#title').textContent = 'Scan failed';
    $('#result').textContent = err.message;
  }
  $('#result').hidden = false;
}
$('#browse').onclick = () => $('#file').click();
['#file', '#shot'].forEach(s => $(s).onchange = (e) => { analyze(e.target.files[0]); e.target.value = ''; });
$('#camera').onclick = async () => {
  if (stream) {
    const v = $('#video');
    if (!v.videoWidth) return;
    const cv = document.createElement('canvas');
    cv.width = v.videoWidth; cv.height = v.videoHeight;
    cv.getContext('2d').drawImage(v, 0, 0);
    cv.toBlob(x => analyze(new File([x], 'camera.jpg', { type: 'image/jpeg' })), 'image/jpeg', .92);
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
    if (root.dataset.view !== 'scan') return stopCamera();
    $('#video').srcObject = stream;
    $('#video').hidden = false;
    $('#preview').hidden = $('#tag').hidden = $('#hint').hidden = true;
    $('#camera').lastChild.textContent = 'Capture';
  } catch (e) { $('#shot').click(); }
};
$$('.report').forEach(btn => btn.onclick = () => {
  if (!last) return toast('Scan an image first');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([`BridgeGuard AI inspection report\n\n${last}\n\nAI result, not yet verified by an inspector.`], { type: 'text/plain' }));
  a.download = 'inspection-report.txt';
  a.click();
  URL.revokeObjectURL(a.href);
});
setTheme(theme);
go('home');
