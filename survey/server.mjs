import { createServer } from 'node:http';
import { readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { randomUUID } from 'node:crypto';

const paperFile = new URL('./data/papers.json', import.meta.url);
const evidenceFile = new URL('./data/evidence.json', import.meta.url);
const assets = new Map([
  ['/', ['index.html', 'text/html; charset=utf-8']],
  ['/app.js', ['app.js', 'application/javascript; charset=utf-8']],
  ['/style.css', ['style.css', 'text/css; charset=utf-8']],
]);
const read = (file) => JSON.parse(readFileSync(file, 'utf8'));
const stances = new Set(['support', 'challenge', 'qualify']);
const trends = new Set(['increase', 'decrease', 'similar', 'mixed', 'observed', 'notDetected']);
const frequencyRoles = new Set(['stimulus', 'harmonic', 'analysisBand', 'reportedRange']);

function save(file, data) {
  const temporary = new URL(file.href + '.tmp-' + randomUUID());
  writeFileSync(temporary, JSON.stringify(data, null, 2) + '\n', { flag: 'wx' });
  try {
    renameSync(temporary, file);
  } catch (error) {
    unlinkSync(temporary);
    throw error;
  }
}

class InputError extends Error {}

function required(value, label) {
  if (typeof value !== 'string' || !value.trim()) throw new InputError(label + 'を入力してください。');
  return value.trim();
}

function upsert(rows, record) {
  const index = rows.findIndex((row) => row.id === record.id);
  if (index === -1) rows.push(record);
  else rows[index] = record;
}

function editPaper(input) {
  const db = read(paperFile);
  const fields = {};
  for (const { key } of db.columns) {
    const value = input.fields?.[key];
    if (['year', 'participants'].includes(key) && value !== '' && value != null && value !== '未確認' && value !== '該当なし') {
      const number = Number(value);
      if (!Number.isInteger(number) || number < 0) throw new InputError('出版年と被験者数は整数で入力してください。');
      fields[key] = number;
    } else {
      fields[key] = typeof value === 'string' ? value.trim() : '';
    }
  }
  fields.title = required(fields.title, '論文名');
  fields.citation = required(fields.citation, '著者・年');
  const doi = fields.doi.match(/^(?:https?:\/\/doi\.org\/)?(10\.\d{4,9}\/[^\s]+)$/i)?.[1];
  if (!doi) throw new InputError('DOIを入力してください。');
  const id = doi.toLowerCase();
  const existing = db.papers.find((paper) => paper.id === id);
  if ((input.id && input.id !== id) || (!input.id && existing)) {
    throw new InputError('既存のDOIは変更できません。登録済みの論文は詳細画面から編集してください。');
  }
  if (input.fields.swaySeparation === undefined && existing?.fields.swaySeparation) {
    fields.swaySeparation = existing.fields.swaySeparation;
  }
  fields.doi = 'https://doi.org/' + doi;
  upsert(db.papers, { id, fields, notes: existing?.notes || {} });
  save(paperFile, db);
  return { id };
}

function editClaim(input) {
  const db = read(evidenceFile);
  const id = input.id || randomUUID();
  upsert(db.claims, { id, text: required(input.text, '主張'), scope: String(input.scope || '').trim() });
  save(evidenceFile, db);
  return { id };
}

function editFinding(input) {
  const db = read(evidenceFile);
  if (!read(paperFile).papers.some((p) => p.id === input.paperId)) throw new InputError('論文を選んでください。');
  if (!db.claims.some((c) => c.id === input.claimId)) throw new InputError('主張を選んでください。');
  if (!stances.has(input.stance)) throw new InputError('主張との関係を選んでください。');
  const id = input.id || randomUUID();
  const record = { id, paperId: input.paperId, claimId: input.claimId, stance: input.stance,
    summary: required(input.summary, '結果'), locator: required(input.locator, '根拠箇所') };
  if (input.band) {
    const { trend, paradigm, role } = input.band;
    let { minHz, maxHz } = input.band;
    let pointsHz;
    if (input.band.pointsHz !== undefined) {
      if (!Array.isArray(input.band.pointsHz) || !input.band.pointsHz.length
        || input.band.pointsHz.length > 100 || input.band.pointsHz.some((value) => !Number.isFinite(value) || value <= 0)) {
        throw new InputError('個別の周波数は正の数をカンマで区切って入力してください。');
      }
      pointsHz = [...new Set(input.band.pointsHz)].sort((a, b) => a - b);
      minHz = pointsHz[0];
      maxHz = pointsHz.at(-1);
    }
    if (!Number.isFinite(minHz) || !Number.isFinite(maxHz) || minHz <= 0 || maxHz < minHz || !trends.has(trend)) {
      throw new InputError('周波数は正の値で、下限以下にならない上限と傾向を入力してください。');
    }
    if (role && !frequencyRoles.has(role)) throw new InputError('周波数の種類を確認してください。');
    record.band = { minHz, maxHz, trend, measure: required(input.band.measure, '評価指標'),
      comparison: required(input.band.comparison, '比較条件'),
      ...(paradigm ? { paradigm: required(paradigm, '外乱の種類') } : {}),
      ...(role ? { role } : {}),
      ...(pointsHz ? { pointsHz } : {}) };
  }
  upsert(db.findings, record);
  save(evidenceFile, db);
  return { id };
}

const writers = new Map([
  ['/api/papers', editPaper],
  ['/api/claims', editClaim],
  ['/api/findings', editFinding],
]);

async function jsonBody(request) {
  if (!/^application\/json(?:;|$)/.test(request.headers['content-type'] || '')) {
    throw new InputError('JSONを送信してください。');
  }
  const pieces = [];
  let size = 0;
  for await (const piece of request) {
    size += piece.length;
    if (size > 128_000) throw new InputError('入力が大きすぎます。');
    pieces.push(piece);
  }
  try {
    const value = JSON.parse(Buffer.concat(pieces).toString('utf8'));
    if (value === null || typeof value !== 'object' || Array.isArray(value)) throw Error();
    return value;
  } catch {
    throw new InputError('入力を読み取れませんでした。');
  }
}

const port = Number(process.env.SURVEY_PORT || 4173);
createServer(async (request, response) => {
  const origin = 'http://127.0.0.1:' + port;
  const send = (status, value, type = 'application/json; charset=utf-8') => {
    response.writeHead(status, { 'Content-Type': type, 'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff',
      'Content-Security-Policy': "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'" });
    response.end(type.startsWith('application/json') ? JSON.stringify(value) : value);
  };
  try {
    if (request.headers.host !== '127.0.0.1:' + port && request.headers.host !== 'localhost:' + port) {
      return send(403, { error: 'ローカル接続を使用してください。' });
    }
    const path = new URL(request.url, origin).pathname;
    if (request.method === 'GET' && assets.has(path)) {
      const [name, type] = assets.get(path);
      return send(200, readFileSync(new URL('./public/' + name, import.meta.url)), type);
    }
    if (request.method === 'GET' && path === '/api/database') return send(200, { ...read(paperFile), ...read(evidenceFile) });
    if (request.method === 'PUT' && writers.has(path)) {
      if (request.headers.origin && request.headers.origin !== 'http://' + request.headers.host) {
        return send(403, { error: 'アプリの画面から保存してください。' });
      }
      return send(200, writers.get(path)(await jsonBody(request)));
    }
    send(404, { error: 'ページが見つかりません。' });
  } catch (error) {
    if (!(error instanceof InputError)) console.error(error);
    send(error instanceof InputError ? 400 : 500, { error: error instanceof InputError ? error.message : '保存先を読み書きできませんでした。' });
  }
}).listen(port, '127.0.0.1', () => console.log('http://127.0.0.1:' + port));
