import { readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { randomUUID } from 'node:crypto';

function parseCsv(input) {
  const text = input.replace(/^\uFEFF/, '');
  const rows = [];
  let row = [];
  let value = '';
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const ch = text[index];
    if (quoted) {
      if (ch !== '"') value += ch;
      else if (text[index + 1] === '"') {
        value += '"';
        index += 1;
      } else quoted = false;
    } else if (ch === '"' && value === '') {
      quoted = true;
    } else if (ch === ',' || ch === '\r' || ch === '\n') {
      row.push(value);
      value = '';
      if (ch !== ',') {
        if (ch === '\r' && text[index + 1] === '\n') index += 1;
        rows.push(row);
        row = [];
      }
    } else {
      value += ch;
    }
  }
  if (quoted) throw Error('CSVの引用符が閉じていません。');
  if (row.length || value) rows.push([...row, value]);
  return rows;
}

function importPapers(path) {
  const file = new URL('./data/papers.json', import.meta.url);
  const db = JSON.parse(readFileSync(file, 'utf8'));
  const incoming = parseCsv(readFileSync(path, 'utf8'));
  const headerAt = incoming.findIndex((row) => row[0] === '論文（著者・年）' && row[1] === '論文名');
  if (headerAt < 0) throw Error('「論文比較（縦並び）」タブのCSVを選んでください。');
  const header = incoming[headerAt];
  const swayLabel = db.columns.find(({ key }) => key === 'swaySeparation').label;
  const swayIndex = header.indexOf(swayLabel);
  const sheetColumns = header.map((label, index) => ({ label, index })).filter(({ index }) => index !== swayIndex);
  const requiredColumns = db.columns.filter(({ key }) => key !== 'swaySeparation');
  if (!requiredColumns.every(({ key, label }, index) => sheetColumns[index]?.label === (key === 'sceneGeometry' ? '画像' : label))) {
    throw Error('列名または列順が保存済みのスプレッドシートと一致しません。');
  }
  const byId = new Map(db.papers.map((p) => [p.id, p]));
  const seen = new Set();
  for (const [index, row] of incoming.slice(headerAt + 1).entries()) {
    if (!row[0]?.trim() && !row[1]?.trim()) continue;
    const fields = Object.fromEntries(requiredColumns.map(({ key }, column) => {
      const value = row[sheetColumns[column].index]?.trim() || '';
      if (['year','participants','links'].includes(key) && /^\d+$/.test(value)) return [key, Number(value)];
      return [key, value];
    }));
    const doi = fields.doi.match(/^(?:https?:\/\/doi\.org\/)?(10\.\d{4,9}\/[^\s]+)$/i)?.[1];
    if (!fields.citation || !fields.title || !doi) throw Error(`${headerAt + index + 2}行目の著者・年、論文名、DOIを確認してください。`);
    const id = doi.toLowerCase();
    if (seen.has(id)) throw Error(`CSVにDOIの重複があります（${id}）。`);
    seen.add(id);
    const existing = byId.get(id);
    const swaySeparation = swayIndex >= 0 ? (row[swayIndex]?.trim() || '') : existing?.fields.swaySeparation;
    if (swaySeparation !== undefined) fields.swaySeparation = swaySeparation;
    fields.doi = 'https://doi.org/' + doi;
    byId.set(id, { ...existing, id, fields, notes: existing?.notes || {} });
  }
  if (!seen.size) throw Error('取り込める論文がありません。');
  db.papers = [...byId.values()];
  const temporary = new URL(file.href + '.tmp-' + randomUUID());
  writeFileSync(temporary, JSON.stringify(db, null, 2) + '\n', { flag: 'wx' });
  try {
    renameSync(temporary, file);
  } catch (error) {
    unlinkSync(temporary);
    throw error;
  }
  console.log(`${seen.size}本を取り込み、合計${db.papers.length}本になりました。`);
}

try {
  if (!process.argv[2]) throw Error('使い方  node import-sheet.mjs <CSVファイル>');
  importPapers(process.argv[2]);
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
