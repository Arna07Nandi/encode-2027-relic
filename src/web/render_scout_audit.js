function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function clear(node) {
  if (node) node.replaceChildren();
}

function fmt(value, digits = 3) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : '—';
}

function clampPercent(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return 0;
  return Math.max(0, Math.min(100, number));
}

function metaBar(items) {
  const bar = el('div', 'baseline-card');
  for (const [label, value] of items) {
    const span = el('span');
    span.append(el('strong', '', `${label}: `), document.createTextNode(String(value)));
    bar.append(span);
  }
  return bar;
}

export function renderScout(trends) {
  const host = document.getElementById('scout-content');
  clear(host);
  host.append(metaBar([
    ['Plan date', trends.plan_date],
    ['Eligible topics', trends.n_eligible_topics],
    ['Top rising topics', trends.top_topics.length],
  ]));
  const list = el('div', 'topic-list');
  const maxGrowth = Math.max(
    1,
    ...trends.top_topics.map((item) => Number(item.predicted_growth) || 0),
  );
  for (const topic of trends.top_topics) {
    const card = el('article', 'card topic-card');
    const identity = el('div');
    identity.append(el('p', 'topic-name', topic.topic));
    const bar = el('div', 'topic-bar');
    const span = el('span');
    span.style.width = `${Math.max(clampPercent((Number(topic.predicted_growth) / maxGrowth) * 100), 2)}%`;
    bar.append(span);
    const nums = el('div', 'topic-nums');
    nums.append(
      el('strong', '', `${fmt(topic.predicted_growth)}×`),
      el('span', '', `log growth ${fmt(topic.predicted_log_growth)}`),
      el('span', '', `prior 4w ${topic.prev_4w} · prior 8w-to-4w ${topic.prev_8w_to_4w}`),
    );
    card.append(identity, bar, nums);
    list.append(card);
  }
  host.append(list);
}

function renderRiskTable(audit) {
  const card = el('div', 'card table-card');
  const table = el('table', 'risk-table');
  const head = el('thead');
  const headRow = el('tr');
  for (const label of ['Creator', 'Risk', 'Primary reason', 'Flagged', 'Altered', 'Signals']) {
    headRow.append(el('th', '', label));
  }
  head.append(headRow);
  const body = el('tbody');
  for (const row of audit.creators) {
    const tr = el('tr');
    const creatorCell = el('td');
    creatorCell.append(
      el('strong', '', row.title || row.creator_id),
      el('div', 'creator-id', row.creator_id),
    );
    const reason = el('span', `risk-reason${row.flagged ? ' flagged' : ''}`, row.primary_reason);
    const signals = row.signal_scores || {};
    const signalCell = el('td', '',
      `spike ${fmt(signals.spike_score)} · deletion ${fmt(signals.deletion_score)} · topic_swap ${fmt(signals.topic_swap_score)}`);
    tr.append(
      creatorCell,
      el('td', '', fmt(row.risk_score)),
      el('td'),
      el('td', '', row.flagged ? 'Yes' : 'No'),
      el('td', '', row.altered ? (row.alteration_type || 'Altered') : 'No'),
      signalCell,
    );
    tr.children[2].append(reason);
    body.append(tr);
  }
  table.append(head, body);
  card.append(table);
  return card;
}

function renderEvidence(audit) {
  const section = el('div');
  const cards = el('div', 'evidence-grid');
  if (!audit.evidence_cards.length) {
    cards.append(el('div', 'card evidence-card', 'No elevated creator evidence cards in this pool.'));
    section.append(cards);
    return section;
  }
  const titles = new Map(
    (audit.creators || []).map((row) => [row.creator_id, row.title || row.creator_id]),
  );
  for (const cardData of audit.evidence_cards) {
    const card = el('article', 'card evidence-card');
    const head = el('div', 'card-head');
    const title = el('div');
    title.append(
      el('p', 'eyebrow', cardData.primary_reason),
      el('h3', '', titles.get(cardData.creator_id) || cardData.creator_id),
      el('p', 'creator-id', cardData.creator_id),
    );
    head.append(title, el('span', 'pill terracotta', `Risk ${fmt(cardData.risk_score)}`));
    card.append(head, el('p', 'summary', cardData.summary));
    const inner = el('div', 'evidence-grid');
    for (const item of cardData.cards) {
      const row = el('div', 'evidence-item');
      const evHead = el('div', 'ev-head');
      evHead.append(el('span', 'ev-type', item.type));
      if (item.probability !== null && item.probability !== undefined) {
        evHead.append(el('span', 'pill plain', `p ${fmt(item.probability)}`));
      }
      row.append(evHead, el('p', 'ev-text', item.evidence));
      inner.append(row);
    }
    card.append(inner);
    cards.append(card);
  }
  section.append(cards);
  return section;
}

export function renderAudit(audit) {
  const host = document.getElementById('auditor-content');
  clear(host);
  host.append(metaBar([
    ['Plan date', audit.plan_date],
    ['Creators', audit.n_creators],
    ['Flagged', audit.n_flagged],
    ['Altered', audit.n_altered],
    ['Clean risk p90', fmt(audit.clean_risk_p90)],
    ['Pool', audit.demo_altered ? 'Synthetic altered draw' : 'Clean pool'],
  ]));
  host.append(renderRiskTable(audit));
  const heading = el('div', 'section-head');
  const titleBox = el('div');
  titleBox.append(
    el('p', 'eyebrow', 'Evidence cards'),
    el('h2', '', 'Concrete observed signals'),
  );
  heading.append(titleBox);
  host.append(heading, renderEvidence(audit));
}
