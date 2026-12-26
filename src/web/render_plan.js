import { el, clear, finite, fmt, inrText, signed, pct, clamp, compact } from './ui_format.js';

function renderMetrics(plan) {
  const host = document.getElementById('plan-kpis');
  clear(host);
  const items = [
    ['Spend', inrText(plan.total_spend), ` / ${inrText(plan.budget)}`, `${plan.n_violations} violations`],
    ['Expected Views', compact(plan.expected_views), '', `${signed(plan.expected_lift_pct)}% vs most-followed`],
    ['80% Downside Floor', compact(plan.expected_downside_views), '', 'CQR calibrated'],
    ['Allocation', `${plan.backed_creators} creators`, '', `${plan.mega_creators} mega`],
  ];
  for (const [label, main, rest, sub] of items) {
    const value = el('span', 'm-value', main);
    if (rest) value.append(el('em', '', rest));
    const box = el('div', 'metric');
    box.append(el('span', 'm-label', label), value, el('span', 'm-sub', sub));
    host.append(box);
  }
}

function renderMemo(plan) {
  const host = document.getElementById('plan-memo');
  clear(host);
  const memo = plan.memo || {};
  const details = el('details', 'memo');
  const summary = el('summary');
  const badge = el('span', 'verified');
  badge.append(
    el('i', `dot ${memo.grounded ? 'safe' : 'danger'}`),
    document.createTextNode(memo.grounded ? 'Numeric grounding verified' : 'Grounding review needed'),
  );
  summary.append(el('span', '', 'Executive Memo'), badge);
  details.append(summary, el('pre', 'memo-text', memo.text || ''));
  host.append(details);
}

function statusOf(row, p90) {
  if (row.flagged) return ['danger', 'Flagged'];
  const risk = finite(row.risk_score);
  return risk !== null && risk >= p90 ? ['warn', 'Elevated'] : ['safe', 'Safe'];
}

function forecastCell(row, maxExpected) {
  const expected = Math.max(0, finite(row.expected_views) || 0);
  const floor = Math.max(0, finite(row.downside_views) || 0);
  const nums = el('div', 'fc-nums');
  nums.append(el('b', '', compact(floor)), el('span', '', '—'), el('b', '', compact(expected)));
  const track = el('div', 'track');
  const fill = el('i');
  fill.style.width = `${Math.max(clamp((expected / maxExpected) * 100), 1.5)}%`;
  track.append(fill);
  if (floor > 0) {
    const mark = el('u');
    mark.style.left = `${clamp((floor / maxExpected) * 100)}%`;
    track.append(mark);
  }
  const cell = el('td', 'r-forecast');
  cell.append(nums, track);
  return cell;
}

function deliveryCell(row) {
  const probs = Array.isArray(row.p_delivery) ? row.p_delivery : [];
  const cell = el('td', 'col-delivery num', probs.length ? probs.map(pct).join(' · ') : '—');
  if (probs.length) cell.title = probs.map((p, i) => `P${i + 1} ${fmt(p, 3)}`).join(', ');
  return cell;
}

function drawerFor(row, p90) {
  const box = el('div', 'drawer');
  const add = (label, value) => {
    const item = el('div');
    item.append(el('span', 'd-label', label), el('span', 'd-val', value));
    box.append(item);
  };
  add('CQR 80% lift bounds (log)', `[${fmt(row.cqr_80_low, 3)}, ${fmt(row.cqr_80_high, 3)}]`);
  add('Brief relevance', fmt(row.brief_relevance ?? row.relevance, 3));
  add('Risk score', `${fmt(row.risk_score, 3)} · p90 ${fmt(p90, 3)}`);
  const ev = el('div', 'd-wide');
  ev.append(el('span', 'd-label', 'Auditor evidence'));
  const evidence = row.auditor_evidence;
  if (evidence && Array.isArray(evidence.cards) && evidence.cards.length) {
    if (evidence.summary) ev.append(el('p', 'd-val', evidence.summary));
    const list = el('ul', 'd-ev');
    evidence.cards.forEach((item) => list.append(el('li', '', `${item.type}: ${item.evidence}`)));
    ev.append(list);
  } else {
    ev.append(el('p', 'd-val', 'No evidence card returned for this creator.'));
  }
  box.append(ev);
  return box;
}

function wireRow(tr, detail) {
  const flip = () => {
    const opening = detail.classList.contains('hidden');
    detail.classList.toggle('hidden', !opening);
    tr.setAttribute('aria-expanded', String(opening));
  };
  tr.addEventListener('click', flip);
  tr.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      flip();
    }
  });
}

export function renderPlan(plan) {
  renderMetrics(plan);
  renderMemo(plan);
  const host = document.getElementById('plan-breakdown');
  clear(host);
  const rows = (plan.breakdown || plan.creators || []).filter((row) => Number(row.posts) > 0);
  const head = el('div', 'roster-head');
  head.append(
    el('h2', 'sec-title', 'Creator roster'),
    el('span', 'meta', `${plan.backed_creators} funded · ${plan.n_eligible_creators} eligible`),
  );
  host.append(head);
  if (!rows.length) {
    host.append(el('p', 'meta', 'No creator allocations in this plan.'));
    return;
  }
  const p90raw = finite((plan.auditor || {}).clean_risk_p90);
  const p90 = p90raw === null ? Infinity : p90raw;
  const maxExpected = Math.max(1, ...rows.map((row) => finite(row.expected_views) || 0));
  const allocations = plan.allocations || {};
  const table = el('table', 'roster');
  const thead = el('thead');
  const headRow = el('tr');
  headRow.append(
    el('th', '', 'Creator'), el('th', 'col-posts', 'Posts'), el('th', 'col-spend', 'Spend'),
    el('th', '', 'Forecast (Floor — Expected)'), el('th', 'col-delivery', 'Delivery'),
    el('th', '', 'Status'),
  );
  thead.append(headRow);
  const tbody = el('tbody');
  for (const row of rows) {
    const tr = el('tr', 'r-row');
    tr.tabIndex = 0;
    tr.setAttribute('aria-expanded', 'false');
    const nameCell = el('td');
    const name = el('span', 'r-name', row.title && row.title !== row.creator_id ? row.title : 'Untitled creator');
    name.append(el('i', 'chev', '›'));
    nameCell.append(name, el('span', 'r-sub', [row.domain, row.subscriber_band].filter(Boolean).join(' · ') || '—'));
    const alloc = finite(allocations[row.creator_id]);
    const spend = alloc !== null ? alloc : (finite(row.price_per_post) || 0) * (finite(row.posts) || 0);
    const [tone, label] = statusOf(row, p90);
    const statusCell = el('td');
    const badge = el('span', 'status');
    badge.append(el('i', `dot ${tone}`), document.createTextNode(label));
    statusCell.append(badge);
    tr.append(
      nameCell, el('td', 'col-posts num', row.posts), el('td', 'col-spend num', inrText(spend)),
      forecastCell(row, maxExpected), deliveryCell(row), statusCell,
    );
    const detail = el('tr', 'r-detail hidden');
    const cell = el('td');
    cell.colSpan = 6;
    cell.append(drawerFor(row, p90));
    detail.append(cell);
    wireRow(tr, detail);
    tbody.append(tr, detail);
  }
  table.append(thead, tbody);
  const wrap = el('div', 'table-wrap');
  wrap.append(table);
  host.append(wrap);
}
