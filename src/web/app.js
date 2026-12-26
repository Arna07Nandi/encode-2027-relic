import { getHealth, postAudit, postPlan, postTrends } from './api_client.js';
import { renderPlan } from './render_plan.js';
import { renderAudit, renderScout } from './render_scout_audit.js';

const $ = (id) => document.getElementById(id);
const inr0 = new Intl.NumberFormat('en-IN', {
  style: 'currency', currency: 'INR', maximumFractionDigits: 0,
});
const state = { auditMode: 'clean', planSeq: 0, scoutSeq: 0, auditSeq: 0, tab: 'plan' };

function showLoading(prefix, active) {
  $(`${prefix}-loading`).classList.toggle('hidden', !active);
}
function showError(prefix, message) {
  const box = $(`${prefix}-error`);
  if (!message) {
    box.classList.add('hidden');
    box.textContent = '';
    return;
  }
  box.textContent = message;
  box.classList.remove('hidden');
}
function showContent(prefix, visible) {
  $(`${prefix}-content`).classList.toggle('hidden', !visible);
}
function budgetLabel() {
  const value = $('budget').value;
  $('budget-output').textContent = inr0.format(Number(value));
  document.querySelectorAll('.bud[data-budget]').forEach((button) => {
    const on = button.dataset.budget === value;
    button.classList.toggle('on', on);
    button.setAttribute('aria-pressed', String(on));
  });
}
function riskLabel() {
  $('risk-output').textContent = Number($('risk-aversion').value).toFixed(2);
}
function domainValue() {
  const value = $('domain').value;
  return value === 'all' ? null : value;
}
function planPayload() {
  return {
    brief_text: $('brief-text').value.trim(),
    budget: Number($('budget').value),
    plan_date: $('plan-date').value || null,
    domain: domainValue(),
    risk_aversion: Number($('risk-aversion').value),
    use_auditor: $('use-auditor').checked,
    use_trend_boost: $('use-trend-boost').checked,
  };
}

async function runPlan() {
  if (!$('brief-text').value.trim()) {
    showError('plan', 'Enter a campaign brief to optimize.');
    return;
  }
  const seq = ++state.planSeq;
  showError('plan', '');
  showLoading('plan', true);
  try {
    const data = await postPlan(planPayload());
    if (seq !== state.planSeq) return;
    renderPlan(data);
    showContent('plan', true);
  } catch (error) {
    if (seq !== state.planSeq) return;
    showContent('plan', false);
    showError('plan', `Plan request failed: ${error.message}`);
  } finally {
    if (seq === state.planSeq) showLoading('plan', false);
  }
}

async function refreshScout() {
  const seq = ++state.scoutSeq;
  showError('scout', '');
  showLoading('scout', true);
  try {
    const data = await postTrends({ plan_date: $('plan-date').value || null });
    if (seq !== state.scoutSeq) return;
    renderScout(data);
    showContent('scout', true);
  } catch (error) {
    if (seq !== state.scoutSeq) return;
    showContent('scout', false);
    showError('scout', `Trends request failed: ${error.message}`);
  } finally {
    if (seq === state.scoutSeq) showLoading('scout', false);
  }
}

async function refreshAudit() {
  const seq = ++state.auditSeq;
  showError('auditor', '');
  showLoading('auditor', true);
  try {
    const data = await postAudit({
      plan_date: $('plan-date').value || null,
      domain: domainValue(),
      demo_altered: state.auditMode === 'demo',
    });
    if (seq !== state.auditSeq) return;
    renderAudit(data);
    showContent('auditor', true);
  } catch (error) {
    if (seq !== state.auditSeq) return;
    showContent('auditor', false);
    showError('auditor', `Audit request failed: ${error.message}`);
  } finally {
    if (seq === state.auditSeq) showLoading('auditor', false);
  }
}

function activateTab(tab) {
  state.tab = tab;
  document.querySelectorAll('.tab').forEach((button) => {
    const active = button.dataset.tab === tab;
    button.classList.toggle('active', active);
    button.setAttribute('aria-selected', String(active));
  });
  document.querySelectorAll('.tab-panel').forEach((panel) => {
    panel.classList.toggle('active', panel.id === `panel-${tab}`);
  });
  if (tab === 'scout') refreshScout();
  if (tab === 'auditor') refreshAudit();
  window.scrollTo(0, 0);
}

function debounce(callback, delay = 320) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => callback(...args), delay);
  };
}
const runPlanSoon = debounce(runPlan);

function wireControls() {
  document.querySelectorAll('.tab').forEach((button) => {
    button.addEventListener('click', () => activateTab(button.dataset.tab));
  });
  $('command').addEventListener('submit', (event) => {
    event.preventDefault();
    runPlan();
  });
  document.querySelectorAll('.preset').forEach((button) => {
    button.addEventListener('click', () => {
      $('brief-text').value = button.dataset.brief;
      runPlan();
    });
  });
  $('budget').addEventListener('input', () => { budgetLabel(); runPlanSoon(); });
  document.querySelectorAll('.bud[data-budget]').forEach((button) => {
    button.addEventListener('click', () => {
      $('budget').value = button.dataset.budget;
      budgetLabel();
      runPlan();
    });
  });
  $('risk-aversion').addEventListener('input', () => { riskLabel(); runPlanSoon(); });
  $('plan-date').addEventListener('change', () => {
    runPlan();
    if (state.tab === 'scout') refreshScout();
    if (state.tab === 'auditor') refreshAudit();
  });
  $('domain').addEventListener('change', () => {
    runPlan();
    if (state.tab === 'auditor') refreshAudit();
  });
  $('use-auditor').addEventListener('change', runPlan);
  $('use-trend-boost').addEventListener('change', runPlan);
  $('refresh-scout').addEventListener('click', refreshScout);
  document.querySelectorAll('.segment').forEach((button) => {
    button.addEventListener('click', () => {
      state.auditMode = button.dataset.auditMode;
      document.querySelectorAll('.segment').forEach((item) => {
        const active = item === button;
        item.classList.toggle('active', active);
        item.setAttribute('aria-pressed', String(active));
      });
      refreshAudit();
    });
  });
}

async function init() {
  wireControls();
  budgetLabel();
  riskLabel();
  try {
    const health = await getHealth();
    const dates = (health.manifest && health.manifest.tuning_plan_dates) || [];
    const select = $('plan-date');
    select.replaceChildren(...dates.map((value) => {
      const option = document.createElement('option');
      option.value = value;
      option.textContent = value.slice(0, 10);
      return option;
    }));
    if (dates.length) select.value = dates[dates.length - 1];
  } catch (error) {
    showError('plan', `Health request failed: ${error.message}`);
  }
  runPlan();
}

init();
