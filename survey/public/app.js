'use strict';
const status = document.querySelector('#status');
const content = document.querySelector('#content');
const dialog = document.querySelector('#dialog');
const body = document.querySelector('#dialog-body');
const labels = { support: '支持', challenge: '反証', qualify: '限定・補足' };
const directions = { increase: '上昇', decrease: '低下', similar: '同程度', mixed: '混在', observed: '観察あり', notDetected: '効果未検出' };
const frequencyRoles = { stimulus: '刺激周波数', harmonic: '応答高調波', analysisBand: '解析帯域', reportedRange: '報告範囲' };
const paradigms = ['視覚環境の前後並進', '視覚環境の回転', '視覚の回転・並進の比較', '支持面の前後並進', 'その他'];
const viewNames = { papers: '論文一覧', claims: '主張と根拠', bands: '周波数別の傾向' };
const swayMethods = ['試行平均', '周波数応答解析', '確率的モデル化'];
const shown = [['citation','論文','bib'],['population','対象','bib'],['analysis','応答解析','experiment'],
  ['swaySeparation','自然動揺の切り離し方','experiment'],
  ['motion','映像の運動','stimulus'],['surface','支持面','experiment'],['outputType','解析出力','measure'],
  ['figureX','結果図の横軸','measure'],['model','モデル系列','model']];
const categories = [
  [0, 12, '書誌・研究内容', 'bib'], [12, 24, '映像刺激', 'stimulus'], [24, 26, '実験条件', 'experiment'],
  [26, 34, '計測・結果図', 'measure'], [34, 40, 'モデル', 'model'], [40, 42, '出典', 'source-group'],
];
let db;
const state = { query: '', model: '', surface: '', band: '' };
const escape = (value) => String(value ?? '').replace(/[&<>"']/g, (char) =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char]);
const visible = (value) => value === '' || value == null ? '—' : escape(value);
const paperValue = (fields, key) => key === 'swaySeparation' ? fields[key] || '未確認' : fields[key];
const options = (values, selected) => values.map(([value, name]) =>
  `<option value="${escape(value)}"${value === selected ? ' selected' : ''}>${escape(name)}</option>`).join('');
const control = (name, label, value, type = 'text', attrs = '') =>
  `<label>${escape(label)}<input name="${name}" type="${type}" value="${escape(value)}" ${attrs}></label>`;
const textarea = (name, label, value, required = false) =>
  `<label class="wide">${escape(label)}<textarea name="${name}" ${required ? 'required' : ''}>${escape(value)}</textarea></label>`;
const select = (name, label, values, selected) =>
  `<label>${escape(label)}<select name="${name}">${options(values, selected)}</select></label>`;
const button = (action, label, id = '', primary = false) =>
  `<button type="button" class="${primary ? 'primary' : ''}" data-action="${action}" data-id="${escape(id)}">${label}</button>`;
const link = (id, caption) =>
  `<button type="button" class="link-button" data-action="paper" data-id="${escape(id)}">${escape(caption)}</button>`;
const getPaper = (id) => db.papers.find((p) => p.id === id);
const getClaim = (id) => db.claims.find((c) => c.id === id);
const reload = async () => {
  const response = await fetch('/api/database');
  if (!response.ok) throw Error('データを読み込めませんでした。');
  db = await response.json();
};

function papers() {
  const filters = ['model', 'surface'].map((key) => {
    const values = [...new Set(db.papers.map((p) => p.fields[key]).filter(Boolean))].sort();
    return select(key, key === 'model' ? 'モデル系列' : '支持面', [['', 'すべて'], ...values.map((v) => [v, v])], state[key]);
  }).join('');
  content.innerHTML = `<div class="heading"><h1>論文一覧</h1>${button('edit-paper', '論文を追加', '', true)}</div>
    <div class="toolbar"><label class="search">論文・著者・実験条件
    <input id="query" type="search" value="${escape(state.query)}" placeholder="例：足関節、PRTS、Peterka"></label>${filters}</div>
    <p class="small" id="paper-count"></p><div id="table"></div>`;
  document.querySelector('#query').addEventListener('input', (event) => {
    state.query = event.target.value;
    paperTable();
  });
  for (const field of ['model', 'surface']) {
    content.querySelector(`[name="${field}"]`).addEventListener('change', (event) => {
      state[field] = event.target.value;
      paperTable();
    });
  }
  paperTable();
}

function paperTable() {
  const terms = state.query.toLowerCase().trim().split(/\s+/).filter(Boolean);
  const list = db.papers.filter(({ fields, notes }) =>
    (!state.model || fields.model === state.model) && (!state.surface || fields.surface === state.surface)
    && terms.every((term) => [...Object.values(fields), paperValue(fields, 'swaySeparation'), ...Object.values(notes)]
      .join(' ').toLowerCase().includes(term)));
  document.querySelector('#paper-count').textContent = `${list.length} / ${db.papers.length} 本`;
  const rows = list.map((p) => `<tr>${shown.map(([key, , color]) => `<td class="${color}">${key === 'citation'
    ? link(p.id, p.fields.citation) + `<small>${escape(p.fields.title)}</small>`
    : visible(paperValue(p.fields, key))}</td>`).join('')}</tr>`).join('');
  const head = shown.map(([, name, color]) => `<th scope="col" class="${color}">${name}</th>`).join('');
  document.querySelector('#table').innerHTML = list.length
    ? `<div class="sheet"><table><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div>`
    : '<p>条件に一致する論文がありません。</p>';
}

function claims() {
  const cards = db.claims.map((claim) => {
    const records = db.findings.filter((f) => f.claimId === claim.id);
    const groups = Object.entries(labels).map(([stance, title]) => {
      const group = records.filter((f) => f.stance === stance);
      return `<section class="lane ${stance}"><h3>${title}（${group.length}件）</h3>
        ${group.length ? group.map(findingCard).join('') : '<p class="small">登録なし</p>'}</section>`;
    }).join('');
    return `<article class="card"><div class="heading"><h2>${escape(claim.text)}</h2>
      ${button('edit-claim', '編集', claim.id)}</div>
      <p class="small">${escape(claim.scope)}</p><div class="claim-rows">${groups}</div></article>`;
  }).join('');
  content.innerHTML = `<div class="heading"><h1>主張と根拠</h1><div>${button('edit-claim', '主張を追加')}
    ${button('edit-finding', '根拠を追加', '', true)}</div></div><div class="cards">${cards}</div>`;
}

function findingCard(finding) {
  const paper = getPaper(finding.paperId);
  const band = finding.band ? `<span class="small">　${frequencyLabel(finding.band)}</span>` : '';
  return `<div class="finding">${link(paper.id, paper.fields.citation)}${band}
    <p>${escape(finding.summary)}</p><small>${escape(finding.locator)}</small>
    ${button('edit-finding', '編集', finding.id)}</div>`;
}

function bands() {
  const records = db.findings.filter((f) => f.band);
  const groups = [...new Set(records.map((f) => bandGroup(f.band)))];
  const selected = groups.includes(state.band) ? state.band : groups.find((g) => g === paradigms[0]) || groups[0] || '';
  const list = records.filter((f) => bandGroup(f.band) === selected)
    .sort((a, b) => a.band.minHz - b.band.minHz || a.band.maxHz - b.band.maxHz);
  content.innerHTML = `<div class="heading"><h1>周波数別の傾向</h1>
    ${button('edit-finding', '根拠を追加', '', true)}</div>
    <div class="toolbar">${groups.length ? select('band', '外乱の種類', groups.map((g) => [g,g]), selected) : ''}</div>
    <p class="small">横軸は周波数（Hz、対数目盛）。点は個別の周波数、帯は報告範囲、◇は応答高調波。行ごとに評価指標と比較条件が異なります。</p>
    ${list.length ? bandChart(list) : '<p>周波数帯つきの根拠がありません。</p>'}`;
  content.querySelector('[name="band"]')?.addEventListener('change', (event) => {
    state.band = event.target.value;
    bands();
  });
}

function bandGroup(band) {
  return band.paradigm || 'その他';
}

function frequencyLabel(band) {
  if (band.pointsHz) return band.pointsHz.join('、') + ' Hz';
  return (band.minHz === band.maxHz ? band.minHz : `${band.minHz}–${band.maxHz}`) + ' Hz';
}

function bandChart(list) {
  const low = Math.min(...list.map((f) => f.band.minHz)) / 1.35;
  const high = Math.max(...list.map((f) => f.band.maxHz)) * 1.35;
  const percent = (hz) => 100 * Math.log(hz / low) / Math.log(high / low);
  const ticks = [];
  for (let exponent = Math.floor(Math.log10(low)); exponent <= Math.ceil(Math.log10(high)); exponent += 1) {
    for (const multiplier of [1, 2, 5]) {
      const hz = multiplier * 10 ** exponent;
      if (hz >= low && hz <= high) ticks.push(hz);
    }
  }
  const scale = ticks.map((hz) =>
    `<span class="tick" style="left:${percent(hz)}%">${Number(hz.toPrecision(4))}</span>`).join('');
  const rows = list.map(({ band, paperId, id, summary, locator }) => {
    const paper = getPaper(paperId);
    const range = frequencyLabel(band);
    const description = `${range}、${directions[band.trend]}`;
    const marker = (left, width, kind, label) => `<button type="button" class="band ${band.trend} ${kind}"
      data-action="edit-finding" data-id="${escape(id)}" style="left:${left}%;width:${width}%"
      aria-label="${escape(label)}" title="${escape(label)}"></button>`;
    const points = band.pointsHz || (band.minHz === band.maxHz ? [band.minHz] : null);
    const marks = points
      ? points.map((hz) => marker(percent(hz), 0, band.role === 'harmonic' ? 'point harmonic' : 'point', hz + ' Hz、' + directions[band.trend])).join('')
      : marker(percent(band.minHz), percent(band.maxHz) - percent(band.minHz), '', description);
    return `<div class="band-row"><div>${link(paperId, paper.fields.citation)}<br><small>${range} · ${frequencyRoles[band.role] || '周波数範囲'}</small>
      <span class="tag ${band.trend}"> ${directions[band.trend]}</span></div><div class="track">${marks}</div>
      <p class="small band-detail"><strong>${escape(band.measure)}</strong>｜${escape(band.comparison)}<br>${escape(summary)} · ${escape(locator)}</p></div>`;
  }).join('');
  return `<div class="sheet"><div class="chart"><div class="ticks"><small>論文・傾向</small>
    <div class="band-axis" aria-label="周波数（Hz）">${scale}</div></div>${rows}</div></div>`;
}

function showDialog(title, html) {
  document.querySelector('#dialog-title').textContent = title;
  body.innerHTML = html;
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
}

function detail(id) {
  const paper = getPaper(id);
  const details = categories.map(([start,end,title,group]) => `<section class="detail-group ${group}"><h3>${title}</h3>
    <dl>${db.columns.slice(start,end).map(({key,label}) => {
      const value = paperValue(paper.fields, key);
      if ((value === '' || value == null || value === '—') && !paper.notes[key]) return '';
      const note = paper.notes[key];
      return `<dt>${escape(label)}</dt><dd>${visible(value)}${note
        ? `<details><summary>メモ</summary>${escape(note)}</details>` : ''}</dd>`;
    }).join('')}</dl></section>`).join('');
  const findings = db.findings.filter((f) => f.paperId === id).map((f) =>
    `<p><strong>${labels[f.stance]}</strong>　${escape(getClaim(f.claimId).text)}<br><small>${escape(f.summary)}</small></p>`).join('');
  showDialog(paper.fields.citation, `<p>${escape(paper.fields.title)}</p><div class="heading">
    <a target="_blank" rel="noreferrer" href="https://doi.org/${escape(id)}">原著を開く ↗</a>
    ${button('edit-paper','論文を編集',id,true)}</div>${findings}${details}`);
}

function showForm(title, fields, route, dataFrom, onSave) {
  showDialog(title, `<form class="form">${fields}<p class="wide error" role="alert"></p>
    <div class="wide"><button type="submit" class="primary">保存</button></div></form>`);
  const form = body.querySelector('form');
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const submit = form.querySelector('[type="submit"]');
    const error = form.querySelector('.error');
    submit.disabled = true;
    error.textContent = '';
    try {
      const values = Object.fromEntries(new FormData(form));
      const response = await fetch(route, { method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(dataFrom(values)) });
      const result = await response.json();
      if (!response.ok) throw Error(result.error);
      await reload();
      render();
      onSave(result.id);
    } catch (cause) {
      error.textContent = cause.message;
    } finally {
      submit.disabled = false;
    }
  });
}

function paperForm(id) {
  const fields = getPaper(id)?.fields || {};
  const controls = db.columns.map(({key,label}) => {
    if (key === 'swaySeparation') {
      return control(key, label, fields[key], 'text', 'list="sway-methods" placeholder="併用は「・」で区切る"')
        + `<datalist id="sway-methods">${options(swayMethods.map((method) => [method, method]))}</datalist>`;
    }
    return control(key, label, fields[key],
      ['year','participants'].includes(key) && (!fields[key] || Number.isFinite(Number(fields[key]))) ? 'number' : 'text',
      ['title','citation','doi'].includes(key) ? 'required' : '');
  }).join('');
  showForm(id ? '論文を編集' : '論文を追加', controls, '/api/papers', (values) => ({ id, fields: values }), detail);
}

function claimForm(id) {
  const claim = getClaim(id) || {};
  showForm(id ? '主張を編集' : '主張を追加',
    textarea('text','主張',claim.text,true) + textarea('scope','対象・比較の範囲',claim.scope),
    '/api/claims', (values) => ({ id, ...values }), () => dialog.close());
}

function findingForm(id) {
  if (!db.claims.length || !db.papers.length) {
    showDialog('根拠を追加','<p>先に論文と主張を登録してください。</p>');
    return;
  }
  const f = db.findings.find((finding) => finding.id === id) || {};
  const band = f.band || {};
  const controls = select('claimId','主張',db.claims.map((c) => [c.id,c.text]),f.claimId)
    + select('paperId','論文',db.papers.map((p) => [p.id,p.fields.citation]),f.paperId)
    + select('stance','主張との関係',Object.entries(labels),f.stance)
    + control('locator','根拠箇所（図番号など）',f.locator,'text','required')
    + textarea('summary','結果と解釈',f.summary,true)
    + '<h3 class="wide">周波数（任意）</h3>'
    + select('paradigm','外乱の種類',[['','—'], ...paradigms.map(p => [p,p])],band.paradigm)
    + select('role','周波数の種類',[['','—'], ...Object.entries(frequencyRoles)],band.role)
    + control('pointsHz','個別の周波数（Hz、カンマ区切り）',band.pointsHz?.join(', '))
    + control('minHz','下限（Hz）',band.minHz,'number','step="any" min="0"')
    + control('maxHz','上限（Hz）',band.maxHz,'number','step="any" min="0"')
    + select('trend','変化の方向',[['','—'], ...Object.entries(directions)],band.trend)
    + control('measure','評価指標',band.measure) + control('comparison','比較条件',band.comparison);
  showForm(id ? '根拠を編集' : '根拠を追加', controls, '/api/findings',
    ({ minHz,maxHz,pointsHz,trend,measure,comparison,paradigm,role,...fields }) => ({
      id,...fields,...(minHz || maxHz || pointsHz || trend || measure || comparison || paradigm || role
        ? { band: { minHz: Number(minHz), maxHz: Number(maxHz), trend, measure, comparison, paradigm, role,
          ...(pointsHz.trim() ? { pointsHz: pointsHz.trim().split(/[,、\s]+/).map(Number) } : {}) } }
        : {}),
    }), () => dialog.close());
}

const actions = { paper: detail, 'edit-paper': paperForm, 'edit-claim': claimForm, 'edit-finding': findingForm };
const views = { papers, claims, bands };
function render() {
  if (!db) return;
  const route = location.hash.slice(1);
  const view = Object.hasOwn(views, route) ? route : 'papers';
  document.title = viewNames[view] + ' | 姿勢制御 文献サーベイ';
  document.querySelectorAll('nav a').forEach((link) => {
    if (link.hash === '#' + view) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  views[view]();
}

document.addEventListener('click', (event) => {
  const element = event.target.closest('[data-action]');
  if (element) actions[element.dataset.action]?.(element.dataset.id);
});
document.querySelector('#close').addEventListener('click', () => dialog.close());
window.addEventListener('hashchange', render);
reload().then(() => {
  const source = db.source;
  document.querySelector('#sheet-link').href = 'https://docs.google.com/spreadsheets/d/' + source.spreadsheetId
    + '/edit#gid=' + source.sheetId;
  render();
}).catch((error) => { status.textContent = error.message; });
