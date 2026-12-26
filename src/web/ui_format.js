const inr = new Intl.NumberFormat('en-IN', {
  style: 'currency', currency: 'INR', maximumFractionDigits: 0,
});
const num = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 0 });

export function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}
export const clear = (node) => { if (node) node.replaceChildren(); };
export const finite = (v) => (v !== null && v !== '' && Number.isFinite(Number(v)) ? Number(v) : null);
export const fmt = (v, d = 2) => { const n = finite(v); return n === null ? '—' : n.toFixed(d); };
export const inrText = (v) => { const n = finite(v); return n === null ? '—' : inr.format(n); };
export const signed = (v, d = 0) => { const n = finite(v); return n === null ? '—' : `${n >= 0 ? '+' : ''}${n.toFixed(d)}`; };
export const pct = (v) => { const n = finite(v); return n === null ? '—' : `${Math.round(n * 100)}%`; };
export const clamp = (v) => { const n = finite(v); return n === null ? 0 : Math.max(0, Math.min(100, n)); };

export function compact(v) {
  const n = finite(v);
  if (n === null) return '—';
  const abs = Math.abs(n);
  if (abs >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (abs >= 1e3) return `${Math.round(n / 1e3)}K`;
  return num.format(Math.round(n));
}
