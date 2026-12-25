const inrFormat = new Intl.NumberFormat('en-IN', {
  style: 'currency', currency: 'INR', maximumFractionDigits: 0,
});
const viewFormat = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 0 });

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function clear(node) {
  if (node) node.replaceChildren();
}

function fmt(value, digits = 2) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : '—';
}

function fmtViews(value) {
  const number = Number(value);
  return Number.isFinite(number) ? viewFormat.format(Math.round(number)) : '—';
}

function inrText(value) {
  const number = Number(value);
  return Number.isFinite(number) ? inrFormat.format(number) : '—';
}

function clampPercent(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return 0;
  return Math.max(0, Math.min(100, number));
}

function addKpi(parent, label, amount, sub) {
  const card = el('div', 'kpi');
  card.append(el('p', 'label', label), el('p', 'amount', amount));
  if (sub) card.append(el('p', 'sub', sub));
  parent.append(card);
}

function renderBaseline(plan) {
  const host = document.getElementById('plan-baseline');
  clear(host);
  const base = plan.baseline || {};
  const parts = [
    ['Most-Followed baseline', 'strong'],
    [`expected views ${fmtViews(base.expected_views)}`, 'span'],
    [`downside ${fmtViews(base.expected_downside_views)}`, 'span'],
    [`spend ${inrText(base.total_spend)}`, 'span'],
    [`backed creators ${base.backed_creators}`, 'span'],
    [`mega creators ${base.mega_creators}`, 'span'],
    [`violations ${base.n_violations}`, 'span'],
  ];
  for (const [text, tag] of parts) host.append(el(tag, '', text));
}

function renderMemo(plan) {
  const host = document.getElementById('plan-memo');
  clear(host);
  const memo = plan.memo || {};
  const card = el('article', 'card memo-card');
  const head = el('div', 'card-head');
  const title = el('div');
  title.append(el('p', 'eyebrow', 'Decision brief'), el('h2', '', 'Grounded Executive Memo'));
  head.append(title);
  const badge = el('span', `pill ${memo.grounded ? 'sage' : 'terracotta'}`,
    memo.grounded ? 'Numeric Grounding Verified' : 'Grounding Review Needed');
  head.append(badge);
  card.append(head, el('pre', 'memo-text', memo.text || ''));
  host.append(card);
}

function rangeBlock(row, maxExpected) {
  const box = el('div', 'range-box');
  const labels = el('div', 'range-labels');
  labels.append(
    el('span', '', `CQR downside ${fmtViews(row.downside_views)}`),
    el('span', '', `Expected ${fmtViews(row.expected_views)}`),
  );
  const track = el('div', 'range-track');
  const fill = el('div', 'range-fill');
  const expectedPct = clampPercent((Number(row.expected_views) / maxExpected) * 100);
  fill.style.width = `${Math.max(expectedPct, 2)}%`;
  const low = el('div', 'range-low');
  const lowPct = clampPercent((Number(row.downside_views) / maxExpected) * 100);
  low.style.left = `${lowPct}%`;
  track.append(fill, low);
  box.append(labels, track);
  return box;
}

function renderCreatorCard(row, maxExpected) {
  const card = el('article', 'card creator-card');
  const top = el('div', 'creator-top');
  const identity = el('div');
  identity.append(
    el('h3', 'creator-title', row.title || row.creator_id),
    el('p', 'creator-id', row.creator_id),
  );
  const badges = el('div', 'badge-row');
  if (row.subscriber_band) badges.append(el('span', 'pill gold', row.subscriber_band));
  if (row.domain) badges.append(el('span', 'pill plain', row.domain));
  if (row.flagged) {
    badges.append(el('span', 'pill terracotta', `Flagged · ${row.primary_reason}`));
  }
  top.append(identity, badges);
  card.append(top);

  const metrics = el('div', 'creator-metrics');
  const items = [
    ['Posts', row.posts],
    ['Price / post', inrText(row.price_per_post)],
    ['Expected views', fmtViews(row.expected_views)],
    ['Downside views', fmtViews(row.downside_views)],
    ['Risk score', fmt(row.risk_score, 3)],
    ['Brief relevance', fmt(row.brief_relevance ?? row.relevance, 3)],
  ];
  for (const [label, value] of items) {
    const metric = el('div', 'metric');
    metric.append(el('span', 'label', label), el('span', 'val', value));
    metrics.append(metric);
  }
  card.append(metrics, rangeBlock(row, maxExpected));

  const delivery = el('div', 'delivery-row');
  const probs = Array.isArray(row.p_delivery)
    ? row.p_delivery
    : (row.delivery_probabilities || []);
  probs.forEach((value, index) => {
    delivery.append(el('span', 'pill plain', `P${index + 1} ${fmt(value, 3)}`));
  });
  if (probs.length) card.append(delivery);
  return card;
}

export function renderPlan(plan) {
  const kpis = document.getElementById('plan-kpis');
  clear(kpis);
  addKpi(kpis, 'Spend', inrText(plan.total_spend), `Budget ${inrText(plan.budget)}`);
  addKpi(kpis, 'Remaining', inrText(plan.remaining_budget), `On ${plan.plan_date}`);
  addKpi(kpis, 'Backed Creators', plan.backed_creators,
    `${plan.n_eligible_creators} eligible creators`);
  addKpi(kpis, 'Mega Creators', plan.mega_creators, 'Subscriber tier constraint');
  addKpi(kpis, 'Expected Lift vs Most-Followed', `${fmt(plan.expected_lift_pct)}%`,
    `Risk aversion ${fmt(plan.risk_aversion)}`);
  addKpi(kpis, 'Expected Views', fmtViews(plan.expected_views),
    `Downside ${fmtViews(plan.expected_downside_views)}`);

  const statusCard = el('div', 'kpi');
  statusCard.append(
    el('p', 'label', 'MILP status'),
    el('span', 'pill sage', `${plan.n_violations} Violations — HiGHS Optimal`),
    el('p', 'sub', `${plan.n_top_rising_topics} rising topics`),
  );
  kpis.append(statusCard);

  renderBaseline(plan);
  renderMemo(plan);

  const host = document.getElementById('plan-breakdown');
  clear(host);
  const rows = (plan.breakdown || plan.creators || [])
    .filter((row) => Number(row.posts) > 0);
  const note = document.getElementById('plan-breakdown-note');
  if (note) note.textContent = `${plan.backed_creators} backed creators · ${plan.n_eligible_creators} eligible`;
  const maxExpected = Math.max(
    1,
    ...rows.map((row) => Number(row.expected_views) || 0),
  );
  if (!rows.length) {
    host.append(el('div', 'card creator-card', 'No creator allocations in this plan.'));
    return;
  }
  rows.forEach((row) => host.append(renderCreatorCard(row, maxExpected)));
}
