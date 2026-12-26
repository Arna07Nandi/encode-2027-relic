import { el, clear, finite, fmt, clamp as clampPercent } from './ui_format.js';

const fixed = (value, digits = 3) => fmt(value, digits);
const SIGNALS = { spike: 'Spike', deletion: 'Deletion', topic_swap: 'Topic swap', clean: 'Clean' };
function signalLabel(reason) {
  if (!reason) return 'Clean';
  if (SIGNALS[reason]) return SIGNALS[reason];
  return String(reason).replace(/_/g, ' ').replace(/^./, (ch) => ch.toUpperCase());
}
function toggleRow(tr, detail) {
  const opening = detail.classList.contains('hidden');
  detail.classList.toggle('hidden', !opening);
  tr.setAttribute('aria-expanded', String(opening));
}

export function renderScout(trends) {
  const host = document.getElementById('scout-content');
  clear(host);
  const topics = Array.isArray(trends.top_topics) ? trends.top_topics : [];
  host.append(el('p', 'meta trend-head',
    `${trends.n_eligible_topics} topics scored · ${topics.length} rising · 4w counts posts in the last 4 weeks`));
  const list = el('ol', 'trends');
  const maxGrowth = Math.max(1, ...topics.map((item) => finite(item.predicted_growth) || 0));
  topics.forEach((topic, index) => {
    const row = el('li', 'trend');
    const bar = el('span', 't-bar');
    const fill = el('i');
    const width = Math.max(clampPercent(((finite(topic.predicted_growth) || 0) / maxGrowth) * 100), 2);
    fill.style.width = `${width}%`;
    bar.append(fill);
    const count = el('span', 't-count', `4w ${topic.prev_4w}`);
    count.title = `Posts in the 4 weeks before the plan date: ${topic.prev_4w}`;
    row.append(
      el('span', 'rank', String(index + 1).padStart(2, '0')),
      el('span', 't-name', topic.topic),
      bar,
      el('strong', 't-growth', `${fixed(topic.predicted_growth, 2)}×`),
      count,
    );
    list.append(row);
  });
  if (!topics.length) list.append(el('li', 'trend', 'No rising topics for this date.'));
  host.append(list);
}

function auditDetail(row) {
  const box = el('div', 'ev-block');
  const ev = row.evidence;
  if (ev && Array.isArray(ev.cards) && ev.cards.length) {
    if (ev.summary) box.append(el('p', 'ev-sum', ev.summary));
    const list = el('ul', 'ev-list');
    for (const item of ev.cards) {
      const li = el('li');
      li.append(el('span', 'ev-type', signalLabel(item.type)), document.createTextNode(item.evidence));
      list.append(li);
    }
    box.append(list);
  } else {
    box.append(el('p', 'ev-sum', 'No evidence card returned for this creator.'));
  }
  const probs = el('p', 'probs');
  probs.append(
    el('span', '', `Spike ${fixed(row.spike_probability)}`),
    el('span', '', `Deletion ${fixed(row.deletion_probability)}`),
    el('span', '', `Topic swap ${fixed(row.topic_swap_probability)}`),
  );
  if (row.altered) {
    probs.append(el('span', '', `Altered ${signalLabel(row.alteration_type || 'yes')}`));
  }
  box.append(probs);
  return box;
}

export function renderAudit(audit) {
  const host = document.getElementById('auditor-content');
  clear(host);
  const rows = Array.isArray(audit.creators) ? audit.creators : [];
  const p90raw = finite(audit.clean_risk_p90);
  const p90 = p90raw === null ? Infinity : p90raw;
  let summary = `${audit.n_creators} screened · ${audit.n_flagged} flagged`;
  if (audit.demo_altered) summary += ` · ${audit.n_altered} altered`;
  host.append(el('p', 'meta summary-line', summary));
  const wrap = el('div', 'table-wrap');
  const table = el('table', 'roster audit');
  const thead = el('thead');
  const headRow = el('tr');
  for (const label of ['Creator', 'Risk Score', 'Primary Signal', 'Evidence']) headRow.append(el('th', '', label));
  thead.append(headRow);
  const tbody = el('tbody');
  for (const row of rows) {
    const tr = el('tr', 'r-row');
    tr.tabIndex = 0;
    tr.setAttribute('aria-expanded', 'false');
    const nameCell = el('td');
    const title = row.title && row.title !== row.creator_id ? row.title : 'Untitled creator';
    const name = el('span', 'r-name', title);
    name.append(el('i', 'chev', '›'));
    nameCell.append(name);
    const risk = finite(row.risk_score);
    const tone = row.flagged ? 'danger' : (risk !== null && risk >= p90 ? 'warn' : 'safe');
    const signalCell = el('td');
    const badge = el('span', 'status');
    badge.append(el('i', `dot ${tone}`), document.createTextNode(signalLabel(row.primary_reason)));
    signalCell.append(badge);
    const ev = row.evidence;
    const hasEvidence = ev && Array.isArray(ev.cards) && ev.cards.length > 0;
    const preview = hasEvidence ? (ev.summary || ev.cards[0].evidence || '—') : 'No evidence returned';
    const previewCell = el('td');
    const previewText = el('span', 'ev-prev', preview);
    previewText.title = preview;
    previewCell.append(previewText);
    tr.append(nameCell, el('td', 'num', fixed(row.risk_score)), signalCell, previewCell);
    const detail = el('tr', 'r-detail hidden');
    const cell = el('td');
    cell.colSpan = 4;
    cell.append(auditDetail(row));
    detail.append(cell);
    const flip = () => toggleRow(tr, detail);
    tr.addEventListener('click', flip);
    tr.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        flip();
      }
    });
    tbody.append(tr, detail);
  }
  if (!rows.length) {
    const tr = el('tr');
    tr.append(el('td', 'meta', 'No creators in this pool.'));
    tbody.append(tr);
  }
  table.append(thead, tbody);
  wrap.append(table);
  host.append(wrap);
}
