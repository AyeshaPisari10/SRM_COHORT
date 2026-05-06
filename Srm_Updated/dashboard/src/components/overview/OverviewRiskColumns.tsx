import { lazy, Suspense, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import axios from 'axios'
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { aggregateComponentAverages } from './aggregateComponents'
import {
  avgScore,
  buildCountryAggregates,
  levelDistribution,
  pillarLevelDistributionFinGeo,
} from './insightDashboardUtils'
import {
  narrativeDependency,
  narrativeFinancial,
  narrativeGeo,
  narrativePerformance,
} from './pillarInsights'
import type { SupplierRow } from '../../types/overview'

const RiskMap = lazy(() => import('../RiskMap'))

const ACCENT = {
  geo: '#2563eb',
  op: '#059669',
  dep: '#7c3aed',
  fin: '#d97706',
} as const

function scoreFmt(n: number | null | undefined): string {
  if (n == null || Number.isNaN(n)) return '—'
  return n.toFixed(1)
}

function modelWeight(m: Record<string, unknown> | undefined): string {
  const w = m && typeof m === 'object' ? (m as { overall_weight?: number }).overall_weight : undefined
  if (w == null || Number.isNaN(Number(w))) return '—'
  return `${Math.round(Number(w) * 100)}%`
}

const PILLAR_BOX =
  'flex min-h-0 flex-col overflow-hidden rounded-2xl border border-slate-200/90 bg-white p-4 shadow-[0_2px_14px_rgba(15,23,42,0.06)]'

/* ── Shared sub-components ────────────────────────────────── */

function KpiBarRow({ label, value, accent }: { label: string; value: number | null | undefined; accent: string }) {
  const pct = value != null ? Math.min(100, Math.max(0, value)) : 0
  return (
    <div className="flex items-center gap-2 text-[11px]">
      <span className="w-[72px] shrink-0 truncate text-slate-600">{label}</span>
      <div className="flex-1 h-[6px] rounded-full bg-slate-100 overflow-hidden">
        <div className="h-full rounded-full transition-all" style={{ width: `${pct}%`, backgroundColor: accent }} />
      </div>
      <span className="w-[32px] text-right font-semibold tabular-nums text-slate-800">{scoreFmt(value)}</span>
    </div>
  )
}

function PillarLink({ to }: { to: string }) {
  return (
    <Link
      to={to}
      className="mt-2 block text-center text-[11px] font-semibold text-blue-600 hover:text-blue-800 hover:underline underline-offset-2"
    >
      View deep-dive analysis →
    </Link>
  )
}

type RiskNarrativeData = {
  executive_summary: string
  key_findings: string[]
  recommendations: string[]
  risk_outlook: string
  source: string
}

function PillarInsight({ children, pillar }: { children: ReactNode; pillar?: string }) {
  const [aiData, setAiData] = useState<RiskNarrativeData | null>(null)
  const [loading, setLoading] = useState(false)
  const [expanded, setExpanded] = useState(false)
  const [loadFailed, setLoadFailed] = useState(false)

  useEffect(() => {
    setAiData(null)
    setExpanded(false)
    setLoadFailed(false)
  }, [pillar])

  useEffect(() => {
    if (!pillar || !expanded) return
    if (aiData?.executive_summary) return
    let cancel = false
    setLoading(true)
    setLoadFailed(false)
    axios
      .post<RiskNarrativeData>('/api/ai/synthesize/risk', { pillar })
      .then((r) => {
        if (!cancel) {
          setAiData(r.data)
          setLoadFailed(!r.data?.executive_summary)
        }
      })
      .catch(() => {
        if (!cancel) {
          setAiData(null)
          setLoadFailed(true)
        }
      })
      .finally(() => {
        if (!cancel) setLoading(false)
      })
    return () => {
      cancel = true
    }
  }, [pillar, expanded, aiData])

  return (
    <div className="mt-3 rounded-lg border border-sky-200/70 bg-gradient-to-br from-sky-50/95 to-white px-3 py-2.5">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <p className="text-[9px] font-bold uppercase tracking-wider text-sky-700">Narrative</p>
        <div className="flex items-center gap-2">
          {loading ? <span className="text-[9px] text-slate-400">Generating…</span> : null}
          {!expanded ? (
            <button
              type="button"
              onClick={() => setExpanded(true)}
              className="rounded-lg border border-sky-300/80 bg-white px-2.5 py-1 text-[9px] font-bold uppercase tracking-wide text-sky-800 shadow-sm hover:bg-sky-50"
            >
              Show full narrative
            </button>
          ) : (
            <button
              type="button"
              onClick={() => setExpanded(false)}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[9px] font-semibold text-slate-600 hover:bg-slate-50"
            >
              Hide
            </button>
          )}
        </div>
      </div>

      {!expanded ? (
        <p className="text-[9px] leading-snug text-slate-500">
          Click <span className="font-semibold text-slate-600">Show full narrative</span> for an AI executive summary, findings, and actions. Numbers above stay visible without an extra API call.
        </p>
      ) : loading ? (
        <div className="text-[10px] leading-snug text-slate-500">Loading narrative…</div>
      ) : aiData?.executive_summary ? (
        <div className="space-y-2">
          <p className="text-[11px] leading-relaxed text-slate-800">{aiData.executive_summary}</p>
          {aiData.key_findings.length > 0 && (
            <ul className="list-disc space-y-1 pl-4 text-[10px] leading-snug text-slate-700">
              {aiData.key_findings.map((f, i) => (
                <li key={i}>{f}</li>
              ))}
            </ul>
          )}
          {aiData.recommendations.length > 0 && (
            <div>
              <p className="mb-1 text-[8px] font-bold uppercase tracking-wider text-emerald-700">Suggested actions</p>
              <ol className="list-decimal space-y-1 pl-4 text-[10px] leading-snug text-slate-700">
                {aiData.recommendations.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
              </ol>
            </div>
          )}
          {aiData.risk_outlook ? (
            <p className="text-[10px] italic text-slate-500 border-t border-sky-100/80 pt-2">{aiData.risk_outlook}</p>
          ) : null}
          <p className="text-[8px] text-slate-400">
            {aiData.source === 'llm_synthesizer' ? 'AI-generated from current portfolio stats' : 'Summary (offline fallback)'}
          </p>
        </div>
      ) : loadFailed ? (
        <div className="space-y-2">
          <p className="text-[10px] text-slate-600">AI narrative unavailable. Quick snapshot:</p>
          <div className="text-[10px] leading-snug text-slate-800">{children}</div>
        </div>
      ) : (
        <div className="text-[10px] leading-snug text-slate-500">No narrative returned.</div>
      )}
    </div>
  )
}

function PillarSummaryVisual({
  avgScore: avg,
  dist,
  color,
  label,
  topKpis,
}: {
  avgScore: number | null
  dist: { LOW: number; MEDIUM: number; HIGH: number; CRITICAL: number }
  color: string
  label: string
  topKpis: { label: string; value?: number | null }[]
}) {
  const total = dist.LOW + dist.MEDIUM + dist.HIGH + dist.CRITICAL
  const pctLow = total ? Math.round((dist.LOW / total) * 100) : 0
  const pctMed = total ? Math.round((dist.MEDIUM / total) * 100) : 0
  const pctHigh = total ? Math.round((dist.HIGH / total) * 100) : 0
  const pctCrit = total ? Math.round((dist.CRITICAL / total) * 100) : 0
  const highestKpi = topKpis.reduce<{ label: string; value: number } | null>((best, k) => {
    if (k.value == null) return best
    if (!best || k.value > best.value) return { label: k.label, value: k.value }
    return best
  }, null)

  return (
    <div className="mb-3 rounded-xl border border-slate-200/80 bg-gradient-to-br from-slate-50 to-white p-3">
      <div className="flex items-center gap-3">
        <div className="relative h-16 w-16 shrink-0">
          <svg viewBox="0 0 36 36" className="h-16 w-16 -rotate-90">
            <circle cx="18" cy="18" r="14" fill="none" stroke="#e2e8f0" strokeWidth="3.5" />
            <circle
              cx="18" cy="18" r="14" fill="none"
              stroke={color}
              strokeWidth="3.5"
              strokeDasharray={`${Math.min(100, (avg ?? 0))} ${100 - Math.min(100, (avg ?? 0))}`}
              strokeLinecap="round"
              style={{ transition: 'stroke-dasharray 0.6s ease' }}
            />
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span className="text-sm font-bold tabular-nums" style={{ color }}>{scoreFmt(avg)}</span>
            <span className="text-[7px] text-slate-400">/100</span>
          </div>
        </div>
        <div className="min-w-0 flex-1">
          <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">{label} avg</p>
          <div className="mt-1.5 flex h-2 w-full overflow-hidden rounded-full bg-slate-100">
            <div style={{ width: `${pctLow}%` }} className="bg-emerald-400" title={`LOW ${pctLow}%`} />
            <div style={{ width: `${pctMed}%` }} className="bg-slate-400" title={`MEDIUM ${pctMed}%`} />
            <div style={{ width: `${pctHigh}%` }} className="bg-amber-400" title={`HIGH ${pctHigh}%`} />
            <div style={{ width: `${pctCrit}%` }} className="bg-rose-500" title={`CRITICAL ${pctCrit}%`} />
          </div>
          <div className="mt-1 flex justify-between text-[8px] text-slate-500">
            <span>{dist.LOW} Low</span>
            <span>{dist.MEDIUM} Med</span>
            <span>{dist.HIGH} High</span>
            <span className="font-semibold text-rose-600">{dist.CRITICAL} Crit</span>
          </div>
          {highestKpi ? (
            <p className="mt-1.5 text-[10px] text-slate-600">
              Top driver: <span className="font-semibold">{highestKpi.label}</span> ({highestKpi.value.toFixed(1)})
            </p>
          ) : null}
        </div>
      </div>
    </div>
  )
}

type AltSnip = {
  supplier_id: string
  supplier_name?: string
  country?: string
  pipeline_final_score?: number
}

/** Sub-KPI columns shown under each top supplier row (matches assistant / deep-dive metrics). */
export type TopSupplierSubKpiSpec = {
  comp: keyof SupplierRow
  keys: { key: string; label: string }[]
}

export const TOP_SUPPLIER_SUBKPI_BY_PILLAR: Record<string, TopSupplierSubKpiSpec> = {
  operational: {
    comp: 'perf_components',
    keys: [
      { key: 'delivery_risk', label: 'Del' },
      { key: 'quality_risk', label: 'Qual' },
      { key: 'fill_rate_risk', label: 'Fill' },
      { key: 'rejection_risk', label: 'Rej' },
    ],
  },
  financial: {
    comp: 'fin_components',
    keys: [
      { key: 'debt_risk', label: 'Debt' },
      { key: 'liquidity_risk', label: 'Liq' },
      { key: 'profitability_risk', label: 'Prof' },
      { key: 'volatility_risk', label: 'Vol' },
      { key: 'market_trend_risk', label: 'Mkt' },
      { key: 'news_sentiment_risk', label: 'News' },
    ],
  },
  geopolitical: {
    comp: 'geo_components',
    keys: [
      { key: 'weather_severity_risk', label: 'Wx' },
      { key: 'earthquake_risk', label: 'Eq' },
      { key: 'disaster_alert_risk', label: 'Dis' },
      { key: 'news_sentiment_risk', label: 'Conflict' },
    ],
  },
  dependency: {
    comp: 'dep_components',
    keys: [
      { key: 'spend_concentration_risk', label: 'Spend' },
      { key: 'material_single_source_risk', label: '1-src' },
      { key: 'geographic_concentration_risk', label: 'Geo' },
      { key: 'spend_volatility_risk', label: 'Vol' },
      { key: 'lead_time_risk', label: 'LT' },
    ],
  },
}

export function formatSubKpiLine(r: SupplierRow, spec: TopSupplierSubKpiSpec | undefined): string | null {
  if (!spec) return null
  const comp = r[spec.comp] as Record<string, unknown> | undefined
  if (!comp || typeof comp !== 'object') return null
  const parts: string[] = []
  for (const { key, label } of spec.keys) {
    const v = comp[key]
    const s =
      typeof v === 'number' && !Number.isNaN(v) ? v.toFixed(1) : '—'
    parts.push(`${label} ${s}`)
  }
  return parts.join(' · ')
}

function TopSuppliersList({
  rows,
  scoreKey,
  levelKey,
  color,
  title,
  fetchAlternates = false,
  subKpiSpec,
  /** When true (e.g. geo pillar), badge shows CRITICAL for this “worst suppliers in view” strip — independent of cohort bands. */
  showTopAsCritical = false,
}: {
  rows: SupplierRow[]
  scoreKey: keyof SupplierRow
  levelKey: keyof SupplierRow
  color: string
  title: string
  fetchAlternates?: boolean
  /** When set, show component sub-scores for this pillar under each supplier. */
  subKpiSpec?: TopSupplierSubKpiSpec
  showTopAsCritical?: boolean
}) {
  const sorted = useMemo(() => {
    return [...rows]
      .filter((r) => {
        const v = r[scoreKey]
        return v != null && typeof v === 'number' && !Number.isNaN(v)
      })
      .sort((a, b) => {
        const va = Number(a[scoreKey] ?? 0)
        const vb = Number(b[scoreKey] ?? 0)
        return vb - va
      })
      .slice(0, 3)
  }, [rows, scoreKey])

  const [altMap, setAltMap] = useState<Record<string, AltSnip[] | undefined>>({})

  useEffect(() => {
    if (!fetchAlternates || sorted.length === 0) {
      setAltMap({})
      return
    }
    let cancel = false
    const cohort = sorted
    Promise.all(
      cohort.map((r) => {
        const sid = r.supplier_id
        return axios
          .get<{ alternates?: Array<Record<string, unknown>> }>(
            `/api/supplier/${encodeURIComponent(sid)}/alternates?full_pipeline=1&live_cap=0&explain=0&limit=80`,
            { timeout: 120_000 },
          )
          .then((res) => {
            const raw = res.data.alternates ?? []
            const snips: AltSnip[] = raw.slice(0, 2).map((a) => ({
              supplier_id: String(a.supplier_id ?? ''),
              supplier_name: a.supplier_name != null ? String(a.supplier_name) : undefined,
              country: a.country != null ? String(a.country) : undefined,
              pipeline_final_score:
                typeof a.pipeline_final_score === 'number' ? a.pipeline_final_score : undefined,
            }))
            return { sid, snips }
          })
          .catch(() => ({ sid, snips: [] as AltSnip[] }))
      }),
    ).then((pairs) => {
      if (cancel) return
      const m: Record<string, AltSnip[] | undefined> = {}
      for (const { sid, snips } of pairs) m[sid] = snips
      setAltMap(m)
    })
    return () => {
      cancel = true
    }
  }, [fetchAlternates, sorted])

  return (
    <div className="mt-2 rounded-xl border border-slate-100 bg-slate-50/80 p-3">
      <p className="text-[9px] font-bold uppercase tracking-wider text-slate-500 mb-2">{title}</p>
      {sorted.length === 0 ? (
        <p className="text-[11px] text-slate-400">No supplier data.</p>
      ) : (
        <div className="space-y-2">
          {sorted.map((r, i) => {
            const score = Number(r[scoreKey] ?? 0)
            const stored = String(r[levelKey] ?? '').toUpperCase()
            const level = showTopAsCritical ? 'CRITICAL' : stored
            const levelCls =
              level === 'CRITICAL'
                ? 'bg-rose-100 text-rose-800'
                : level === 'HIGH'
                  ? 'bg-amber-100 text-amber-800'
                  : level === 'MEDIUM'
                    ? 'bg-slate-100 text-slate-700'
                    : 'bg-emerald-50 text-emerald-800'
            const alts = altMap[r.supplier_id]
            return (
              <div key={r.supplier_id} className="rounded-lg bg-white/60 border border-slate-100/90 px-2 py-2">
                <div
                  className="flex items-center gap-2"
                  title={`${r.supplier_name || ''} (${r.supplier_id})`}
                >
                  <span className="text-[10px] font-bold text-slate-400 w-4">{i + 1}</span>
                  <div className="min-w-0 flex-1">
                    <p className="text-[11px] font-semibold text-slate-800 leading-tight break-words">
                      {r.supplier_name || r.supplier_id}
                    </p>
                    <p className="text-[10px] font-mono text-slate-400">{r.supplier_id}</p>
                  </div>
                  <span
                    className={`shrink-0 rounded px-1.5 py-0.5 text-[9px] font-bold ${levelCls}`}
                    title={
                      showTopAsCritical
                        ? 'Worst suppliers in this view for this pillar — shown as CRITICAL in this list (cohort badge may differ)'
                        : undefined
                    }
                  >
                    {level}
                  </span>
                  <span
                    className="shrink-0 text-[11px] font-bold tabular-nums"
                    style={{ color }}
                    title="Portfolio score (0–100) for this pillar — higher means more risk. Alternate “confidence %” applies only to substitute rankings in the Alternates panel."
                  >
                    {score.toFixed(1)}
                  </span>
                </div>
                {(() => {
                  const subLine = formatSubKpiLine(r, subKpiSpec)
                  return subLine ? (
                    <p className="mt-1 ml-6 text-[9px] leading-snug text-slate-600 tabular-nums" title="Sub-KPI scores (0–100)">
                      {subLine}
                    </p>
                  ) : null
                })()}
                {fetchAlternates ? (
                  <div className="mt-2 ml-6 border-l-2 border-slate-200 pl-2 space-y-1">
                    <p className="text-[8px] font-bold uppercase tracking-wider text-slate-400">Top alternates</p>
                    {alts === undefined ? (
                      <p className="text-[10px] text-slate-400">Loading…</p>
                    ) : alts.length === 0 ? (
                      <p className="text-[10px] text-slate-400">No ranked alternates</p>
                    ) : (
                      alts.map((a) => (
                        <div key={a.supplier_id} className="text-[10px] text-slate-700 leading-snug">
                          <span className="font-mono font-semibold text-slate-800">{a.supplier_id}</span>
                          {a.supplier_name ? ` · ${a.supplier_name}` : ''}
                          {a.country ? ` · ${a.country}` : ''}
                          {a.pipeline_final_score != null ? (
                            <span className="text-slate-500"> · score {a.pipeline_final_score.toFixed(2)}</span>
                          ) : null}
                        </div>
                      ))
                    )}
                  </div>
                ) : null}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

/* ── FocalSupplierTrendChart (kept but not rendered) ──────── */

type SnapshotMetric = 'overall_score' | 'performance_score' | 'financial_score' | 'geo_score' | 'dependency_score'

const METRIC_OPTIONS: { key: SnapshotMetric; label: string }[] = [
  { key: 'performance_score', label: 'Operational' },
  { key: 'financial_score', label: 'Financial' },
  { key: 'geo_score', label: 'Geopolitical' },
  { key: 'dependency_score', label: 'Dependency' },
  { key: 'overall_score', label: 'Overall' },
]

const METRIC_LABEL: Record<SnapshotMetric, string> = {
  performance_score: 'Operational',
  financial_score: 'Financial',
  geo_score: 'Geopolitical',
  dependency_score: 'Dependency',
  overall_score: 'Overall',
}

function FocalSupplierTrendChart({
  supplierId,
  accent,
  metric,
  onMetric,
  hideMetricSelect,
}: {
  supplierId: string | null
  accent: string
  metric: SnapshotMetric
  onMetric?: (m: SnapshotMetric) => void
  hideMetricSelect?: boolean
}) {
  const [points, setPoints] = useState<
    {
      captured_at?: string
      overall_score?: number | null
      performance_score?: number | null
      financial_score?: number | null
      geo_score?: number | null
      dependency_score?: number | null
    }[]
  >([])

  useEffect(() => {
    if (!supplierId) {
      setPoints([])
      return
    }
    let cancel = false
    axios
      .post<{ result?: { points?: typeof points } }>('/api/metrics/query', {
        query: 'supplier_snapshot_series',
        params: { supplier_id: supplierId, limit: 56 },
      })
      .then((r) => {
        if (!cancel) setPoints(r.data.result?.points ?? [])
      })
      .catch(() => {
        if (!cancel) setPoints([])
      })
    return () => {
      cancel = true
    }
  }, [supplierId])

  const chartData = useMemo(() => {
    const chrono = [...points].reverse()
    return chrono.map((p) => ({
      t: (p.captured_at || '').slice(5, 16).replace('T', ' '),
      v: (p[metric] ?? null) as number | null,
    }))
  }, [points, metric])

  const hasData = chartData.some((d) => d.v != null && !Number.isNaN(Number(d.v)))

  return (
    <div className="mt-2 space-y-2">
      {hideMetricSelect ? (
        <p className="text-[9px] font-bold uppercase tracking-wider text-slate-500">
          Supplier trend · {METRIC_LABEL[metric]} (snapshots)
        </p>
      ) : (
        <label className="flex flex-col gap-1">
          <span className="text-[9px] font-bold uppercase tracking-wider text-slate-500">Trend metric</span>
          <select
            value={metric}
            onChange={(e) => onMetric?.(e.target.value as SnapshotMetric)}
            className="h-9 w-full rounded-lg border border-slate-200 bg-white px-2 text-[11px] font-medium text-slate-800"
          >
            {METRIC_OPTIONS.map((o) => (
              <option key={o.key} value={o.key}>
                {o.label}
              </option>
            ))}
          </select>
        </label>
      )}
      <div className="h-[160px] w-full">
        {supplierId && hasData ? (
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 4, right: 8, left: -18, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="t" tick={{ fontSize: 8 }} interval="preserveStartEnd" />
              <YAxis domain={[0, 100]} tick={{ fontSize: 8 }} width={28} />
              <Tooltip />
              <Line type="monotone" dataKey="v" name="Score" stroke={accent} strokeWidth={2} dot={false} connectNulls />
            </LineChart>
          </ResponsiveContainer>
        ) : (
          <div className="flex h-full items-center justify-center rounded-lg bg-slate-50 px-2 text-center text-[10px] text-slate-500">
            {supplierId
              ? 'No snapshot history for this supplier yet — run Refresh data to store points.'
              : 'Select a supplier in filters to see trends.'}
          </div>
        )}
      </div>
    </div>
  )
}

// Suppress unused-variable lint — kept for future use
void FocalSupplierTrendChart
void METRIC_OPTIONS
void METRIC_LABEL

/* ── Portfolio trend chart ────────────────────────────────── */

type TrendMetricKey = 'avg_overall' | 'avg_performance' | 'avg_financial' | 'avg_geo' | 'avg_dependency'

/** Sync with analytics/config/po_analytics_rules.json → performance_score.risk_levels.CRITICAL.min */
const OPERATIONAL_CRITICAL_MIN = 32

function PortfolioTrendChart({
  metricKey,
  accent,
  refreshKey,
  compareMetricKey,
  compareName,
  primaryName,
  referenceLineY,
  referenceLineLabel,
  subtitle,
}: {
  metricKey: TrendMetricKey
  accent: string
  refreshKey?: number
  /** Second line from the same snapshot series (e.g. avg overall vs avg operational). */
  compareMetricKey?: TrendMetricKey
  compareName?: string
  primaryName?: string
  referenceLineY?: number
  referenceLineLabel?: string
  subtitle?: string
}) {
  const [points, setPoints] = useState<Record<string, unknown>[]>([])

  useEffect(() => {
    let cancel = false
    axios
      .post<{ result?: { points?: Record<string, unknown>[] } }>('/api/metrics/query', {
        query: 'snapshot_portfolio_trend',
        params: { limit: 30 },
      })
      .then((r) => {
        if (!cancel) setPoints(r.data.result?.points ?? [])
      })
      .catch(() => {
        if (!cancel) setPoints([])
      })
    return () => { cancel = true }
  }, [refreshKey])

  const chartData = useMemo(() => {
    return [...points].reverse().map((p) => {
      const row: Record<string, string | number | null> = {
        t: String(p.captured_at || '').slice(5, 16).replace('T', ' '),
        v: typeof p[metricKey] === 'number' ? Number((p[metricKey] as number).toFixed(1)) : null,
      }
      if (compareMetricKey) {
        row.v2 = typeof p[compareMetricKey] === 'number' ? Number((p[compareMetricKey] as number).toFixed(1)) : null
      }
      return row
    })
  }, [points, metricKey, compareMetricKey])

  const hasData = chartData.some((d) => d.v != null || (compareMetricKey && d.v2 != null))

  const title = subtitle ?? 'Portfolio trend'

  return (
    <div className="mt-2">
      <p className="mb-1 text-[9px] font-bold uppercase tracking-wider text-slate-500">{title}</p>
      <div className="h-[120px] w-full">
        {hasData ? (
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 4, right: 4, left: -18, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="t" tick={{ fontSize: 7 }} interval="preserveStartEnd" />
              <YAxis domain={[0, 100]} tick={{ fontSize: 8 }} width={28} />
              <Tooltip />
              {referenceLineY != null ? (
                <ReferenceLine
                  y={referenceLineY}
                  stroke="#fda4af"
                  strokeDasharray="4 4"
                  label={{ value: referenceLineLabel ?? '', fill: '#be123c', fontSize: 8 }}
                />
              ) : null}
              <Line
                type="monotone"
                dataKey="v"
                name={primaryName ?? 'Avg score'}
                stroke={accent}
                strokeWidth={2}
                dot={false}
                connectNulls
              />
              {compareMetricKey ? (
                <Line
                  type="monotone"
                  dataKey="v2"
                  name={compareName ?? 'Compare'}
                  stroke="#94a3b8"
                  strokeWidth={1.5}
                  strokeDasharray="4 3"
                  dot={false}
                  connectNulls
                />
              ) : null}
              <Legend wrapperStyle={{ fontSize: 9 }} />
            </LineChart>
          </ResponsiveContainer>
        ) : (
          <div className="flex h-full items-center justify-center rounded-lg bg-slate-50 px-2 text-center text-[10px] text-slate-500">
            No portfolio snapshots yet — click Refresh data to store points over time.
          </div>
        )}
      </div>
    </div>
  )
}

type PoMonthlyPoint = {
  period: string
  avg_delivery_delay_days: number | null
  avg_quality_score: number | null
  avg_fill_rate_pct: number | null
  avg_rejection_rate_pct: number | null
  po_line_count: number
  /** Distinct po_number in month (falls back to line count if column missing). */
  po_order_count?: number
  /** Sum of po_value for rows in month. */
  total_po_value?: number | null
}

const poTrendMonthInputCls =
  'rounded-md border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-800 max-w-[11rem]'

/** Monthly rollups from Processed_data/po_data.csv; From/To filter applied on Apply. */
function PoOperationalMonthlyTrendChart({ refreshKey }: { refreshKey?: number }) {
  const [draftStart, setDraftStart] = useState('')
  const [draftEnd, setDraftEnd] = useState('')
  const [applied, setApplied] = useState({ start: '', end: '', requestId: 0 })
  const [periodBounds, setPeriodBounds] = useState<{ min?: string | null; max?: string | null } | null>(null)
  const [payload, setPayload] = useState<{
    points: PoMonthlyPoint[]
    note?: string
    bucket?: string
  }>({ points: [] })

  const chartRemountKey = `${applied.start}|${applied.end}|${applied.requestId}|${refreshKey ?? 0}`
  const poFetchGen = useRef(0)

  useEffect(() => {
    poFetchGen.current += 1
    const gen = poFetchGen.current
    let cancel = false
    const params: Record<string, unknown> = {
      limit_months: 24,
      window_months: 1,
    }
    const ps = applied.start.trim()
    const pe = applied.end.trim()
    if (ps) params.period_start = ps
    if (pe) params.period_end = pe

    const qs = new URLSearchParams()
    qs.set('_rev', String(applied.requestId))
    if (ps) qs.set('period_start', ps)
    if (pe) qs.set('period_end', pe)
    const url = `/api/metrics/query?${qs}`

    axios
      .post<{
        result?: {
          points?: PoMonthlyPoint[]
          note?: string
          bucket?: string
          filter_meta?: { period_bounds?: { min?: string | null; max?: string | null } }
        }
      }>(
        url,
        {
          query: 'po_operational_monthly_trend',
          params,
        },
        {
          headers: { 'Cache-Control': 'no-cache', Pragma: 'no-cache' },
        },
      )
      .then((r) => {
        if (cancel || poFetchGen.current !== gen) return
        const res = r.data.result
        setPayload({
          points: (res?.points as PoMonthlyPoint[]) ?? [],
          note: res?.note,
          bucket: res?.bucket,
        })
        const b = res?.filter_meta?.period_bounds
        if (b) setPeriodBounds(b)
      })
      .catch(() => {
        if (!cancel && poFetchGen.current === gen) setPayload({ points: [] })
      })
    return () => {
      cancel = true
    }
  }, [refreshKey, applied.start, applied.end, applied.requestId])

  const chartData = useMemo(() => payload.points, [payload.points])
  const hasData = chartData.length > 0
  const hasVolume = useMemo(
    () =>
      chartData.some(
        (p) =>
          (typeof p.po_order_count === 'number' && p.po_order_count > 0) ||
          (typeof p.total_po_value === 'number' && p.total_po_value > 0),
      ),
    [chartData],
  )
  const fmtCompact = useMemo(
    () => new Intl.NumberFormat(undefined, { notation: 'compact', maximumFractionDigits: 1 }),
    [],
  )

  return (
    <div className="mt-2">
      <div className="mb-2 flex flex-wrap items-end justify-between gap-2 rounded-lg border border-slate-200/80 bg-slate-50/80 px-2 py-2">
        <p className="text-[9px] font-bold uppercase tracking-wider text-slate-500">PO history trend</p>
        <div className="flex flex-wrap items-end gap-2">
          <label className="flex flex-col gap-0.5 text-[9px] font-semibold text-slate-600">
            <span className="text-slate-500">From</span>
            <input
              type="month"
              value={draftStart}
              onChange={(e) => setDraftStart(e.target.value)}
              min={periodBounds?.min ?? undefined}
              max={periodBounds?.max ?? undefined}
              className={poTrendMonthInputCls}
            />
          </label>
          <label className="flex flex-col gap-0.5 text-[9px] font-semibold text-slate-600">
            <span className="text-slate-500">To</span>
            <input
              type="month"
              value={draftEnd}
              onChange={(e) => setDraftEnd(e.target.value)}
              min={periodBounds?.min ?? undefined}
              max={periodBounds?.max ?? undefined}
              className={poTrendMonthInputCls}
            />
          </label>
          <button
            type="button"
            onClick={() => {
              const start = draftStart.trim()
              const end = draftEnd.trim()
              setApplied((prev) => ({
                start,
                end,
                requestId: prev.requestId + 1,
              }))
            }}
            className="rounded-lg bg-emerald-600 px-3 py-1.5 text-[11px] font-semibold text-white shadow-sm hover:bg-emerald-700"
          >
            Apply
          </button>
        </div>
      </div>
      <div className="h-[200px] w-full">
        {hasData ? (
          <ResponsiveContainer key={`po-kpi-${chartRemountKey}`} width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 4, right: 8, left: -14, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="period" tick={{ fontSize: 8 }} interval="preserveStartEnd" />
              <YAxis
                yAxisId="delay"
                tick={{ fontSize: 8 }}
                width={36}
                label={{ value: 'Days', angle: -90, position: 'insideLeft', fontSize: 9, fill: '#64748b' }}
              />
              <YAxis
                yAxisId="pct"
                orientation="right"
                domain={[0, 100]}
                tick={{ fontSize: 8 }}
                width={32}
                label={{
                  value: '% / score',
                  angle: 90,
                  position: 'insideRight',
                  fontSize: 9,
                  fill: '#64748b',
                }}
              />
              <Tooltip
                contentStyle={{ fontSize: 10 }}
                labelFormatter={(label) => `Month ${label}`}
                content={({ active, payload, label }) => {
                  if (!active || !payload?.length) return null
                  const row = payload[0]?.payload as PoMonthlyPoint | undefined
                  return (
                    <div className="rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-[10px] shadow-md">
                      <div className="font-semibold text-slate-800">Month {label}</div>
                      <ul className="mt-1 space-y-0.5">
                        {payload.map((p) => (
                          <li key={String(p.name)} className="text-slate-600">
                            <span className="font-medium text-slate-700">{p.name}:</span>{' '}
                            {p.value != null && p.value !== '' ? Number(p.value).toFixed(2) : '—'}
                          </li>
                        ))}
                      </ul>
                      {row?.po_line_count != null ? (
                        <p className="mt-1 border-t border-slate-100 pt-1 text-slate-500">
                          PO lines: {row.po_line_count}
                          {row.po_order_count != null ? ` · Distinct POs: ${row.po_order_count}` : null}
                          {row.total_po_value != null
                            ? ` · Value: ${new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 }).format(row.total_po_value)}`
                            : null}
                        </p>
                      ) : null}
                    </div>
                  )
                }}
              />
              <Legend wrapperStyle={{ fontSize: 9 }} />
              <Line
                yAxisId="delay"
                type="monotone"
                dataKey="avg_delivery_delay_days"
                name="Avg delay (days)"
                stroke="#059669"
                strokeWidth={2}
                dot={false}
                connectNulls
              />
              <Line
                yAxisId="pct"
                type="monotone"
                dataKey="avg_quality_score"
                name="Avg quality"
                stroke="#2563eb"
                strokeWidth={1.5}
                dot={false}
                connectNulls
              />
              <Line
                yAxisId="pct"
                type="monotone"
                dataKey="avg_fill_rate_pct"
                name="Avg fill %"
                stroke="#0891b2"
                strokeWidth={1.5}
                strokeDasharray="4 3"
                dot={false}
                connectNulls
              />
              <Line
                yAxisId="pct"
                type="monotone"
                dataKey="avg_rejection_rate_pct"
                name="Avg rejection %"
                stroke="#dc2626"
                strokeWidth={1.5}
                strokeDasharray="3 3"
                dot={false}
                connectNulls
              />
            </ComposedChart>
          </ResponsiveContainer>
        ) : (
          <div className="flex h-full items-center justify-center rounded-lg bg-slate-50 px-2 text-center text-[10px] text-slate-500">
            {payload.note?.trim() || 'No PO trend data for this window.'}
          </div>
        )}
      </div>
      {hasData && hasVolume ? (
        <div className="mt-2">
          <p className="mb-0.5 text-[9px] font-bold uppercase tracking-wider text-slate-500">PO volume & value</p>
          <div className="h-[130px] w-full">
            <ResponsiveContainer key={`po-vol-${chartRemountKey}`} width="100%" height="100%">
              <ComposedChart data={chartData} margin={{ top: 2, right: 6, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="period" tick={{ fontSize: 8 }} interval="preserveStartEnd" />
                <YAxis
                  yAxisId="value"
                  tick={{ fontSize: 8 }}
                  width={40}
                  tickFormatter={(v) => fmtCompact.format(Number(v))}
                  label={{ value: 'PO value', angle: -90, position: 'insideLeft', fontSize: 8, fill: '#64748b' }}
                />
                <YAxis
                  yAxisId="orders"
                  orientation="right"
                  tick={{ fontSize: 8 }}
                  width={28}
                  allowDecimals={false}
                  label={{ value: 'Orders', angle: 90, position: 'insideRight', fontSize: 8, fill: '#64748b' }}
                />
                <Tooltip
                  contentStyle={{ fontSize: 10 }}
                  labelFormatter={(label) => `Month ${label}`}
                  formatter={(value, name) => {
                    if (name === 'Total PO value' && value != null && value !== '')
                      return [
                        new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 }).format(Number(value)),
                        String(name),
                      ]
                    return [value as number | string, String(name)]
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 9 }} />
                <Bar
                  yAxisId="orders"
                  dataKey="po_order_count"
                  name="Distinct POs (count)"
                  fill="#94a3b8"
                  radius={[3, 3, 0, 0]}
                  maxBarSize={28}
                />
                <Line
                  yAxisId="value"
                  type="monotone"
                  dataKey="total_po_value"
                  name="Total PO value"
                  stroke="#7c3aed"
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      ) : null}
    </div>
  )
}

/* ── Main component ───────────────────────────────────────── */

export default function OverviewRiskColumns({
  filtered,
  methodology,
  focalSupplierId: _focalSupplierId,
  rowById: _rowById,
  trendRefreshKey,
}: {
  filtered: SupplierRow[]
  methodology: Record<string, unknown> | null
  focalSupplierId: string | null
  rowById: Map<string, SupplierRow>
  trendRefreshKey?: number
}) {
  void _focalSupplierId
  void _rowById

  const [geoMapCountry, setGeoMapCountry] = useState('')
  const [geoMapMaterialClass, setGeoMapMaterialClass] = useState('')
  const [geoMapSubclass, setGeoMapSubclass] = useState('')
  const [geoMapRiskLevel, setGeoMapRiskLevel] = useState('')

  const geoMapFilterOptions = useMemo(() => {
    const countries = new Set<string>()
    const materialClasses = new Set<string>()
    const subclasses = new Set<string>()
    for (const r of filtered) {
      const c = (r.country || '').trim()
      if (c) countries.add(c)
      for (const x of r.material_classes || []) {
        const s = String(x).trim()
        if (s) materialClasses.add(s)
      }
      for (const x of r.material_subclasses || []) {
        const s = String(x).trim()
        if (s) subclasses.add(s)
      }
    }
    return {
      countries: [...countries].sort(),
      materialClasses: [...materialClasses].sort(),
      subclasses: [...subclasses].sort(),
    }
  }, [filtered])

  const rowsForGeoMap = useMemo(() => {
    let rows = filtered
    if (geoMapCountry) rows = rows.filter((r) => (r.country || '').trim() === geoMapCountry)
    if (geoMapMaterialClass) {
      rows = rows.filter((r) =>
        (r.material_classes || []).some((x) => String(x).trim() === geoMapMaterialClass),
      )
    }
    if (geoMapSubclass) {
      rows = rows.filter((r) =>
        (r.material_subclasses || []).some((x) => String(x).trim() === geoMapSubclass),
      )
    }
    if (geoMapRiskLevel) {
      const want = geoMapRiskLevel.toUpperCase()
      rows = rows.filter((r) => String(r.geopolitical_risk_level || '').trim().toUpperCase() === want)
    }
    return rows
  }, [filtered, geoMapCountry, geoMapMaterialClass, geoMapSubclass, geoMapRiskLevel])

  const countryAgg = useMemo(() => buildCountryAggregates(rowsForGeoMap), [rowsForGeoMap])

  const perf = methodology?.performance as Record<string, unknown> | undefined
  const fin = methodology?.financial as Record<string, unknown> | undefined
  const geo = methodology?.geopolitical as Record<string, unknown> | undefined
  const dep = methodology?.dependency as Record<string, unknown> | undefined

  const distGeo = pillarLevelDistributionFinGeo(filtered, 'geopolitical_risk_level', 'geopolitical_risk_score', 'geopolitical')
  const distPerf = levelDistribution(filtered, 'performance_risk_level')
  const distDep = levelDistribution(filtered, 'dependency_risk_level')
  const distFin = pillarLevelDistributionFinGeo(filtered, 'financial_risk_level', 'financial_risk_score', 'financial')

  const perfKpis = useMemo(
    () =>
      aggregateComponentAverages(filtered, 'perf_components', [
        { key: 'delivery_risk', label: 'Delivery' },
        { key: 'quality_risk', label: 'Quality' },
        { key: 'fill_rate_risk', label: 'Fill rate' },
        { key: 'rejection_risk', label: 'Rejection' },
      ]),
    [filtered],
  )
  const depKpis = useMemo(
    () =>
      aggregateComponentAverages(filtered, 'dep_components', [
        { key: 'spend_concentration_risk', label: 'Spend conc.' },
        { key: 'material_single_source_risk', label: 'Single src.' },
        { key: 'geographic_concentration_risk', label: 'Geo conc.' },
        { key: 'spend_volatility_risk', label: 'Volatility' },
        { key: 'lead_time_risk', label: 'Lead time' },
      ]),
    [filtered],
  )
  const finKpis = useMemo(
    () =>
      aggregateComponentAverages(filtered, 'fin_components', [
        { key: 'debt_risk', label: 'Debt' },
        { key: 'liquidity_risk', label: 'Liquidity' },
        { key: 'profitability_risk', label: 'Profitability' },
        { key: 'volatility_risk', label: 'Volatility' },
        { key: 'market_trend_risk', label: 'Market trend' },
        { key: 'news_sentiment_risk', label: 'News sentiment' },
      ]),
    [filtered],
  )
  const geoKpis = useMemo(
    () =>
      aggregateComponentAverages(filtered, 'geo_components', [
        { key: 'weather_severity_risk', label: 'Weather' },
        { key: 'earthquake_risk', label: 'Earthquake' },
        { key: 'disaster_alert_risk', label: 'Disasters' },
        { key: 'news_sentiment_risk', label: 'Conflict' },
      ]),
    [filtered],
  )

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-4 xl:gap-3 2xl:gap-4">
      {/* ── Geopolitical ─────────────────────────────────── */}
      <div className={PILLAR_BOX} style={{ borderTopWidth: 3, borderTopColor: ACCENT.geo }}>
        <div className="mb-2 flex items-start gap-2">
          <span
            className="mt-1 h-8 w-1 shrink-0 rounded-full"
            style={{ backgroundColor: ACCENT.geo }}
            aria-hidden
          />
          <div className="min-w-0 flex-1">
            <h3 className="text-sm font-bold uppercase tracking-wide text-slate-800">Geopolitical risk</h3>
            <p className="mt-0.5 text-[10px] leading-snug text-slate-600">
              Measures country disruption exposure: severe weather, earthquakes, disaster alerts, and conflict-related news
              rolled into one score.
            </p>
            <p className="text-[10px] text-slate-500">Model weight {modelWeight(geo)}</p>
          </div>
        </div>

        <PillarSummaryVisual
          avgScore={avgScore(filtered, 'geopolitical_risk_score')}
          dist={distGeo}
          color={ACCENT.geo}
          label="Geopolitical"
          topKpis={geoKpis}
        />

        <p className="mb-1.5 text-[9px] font-bold uppercase tracking-wider text-slate-500">KPIs</p>
        <div className="mb-2 space-y-1.5">
          {geoKpis.length ? (
            geoKpis.map((k) => (
              <KpiBarRow key={k.key} label={k.label} value={k.value} accent={ACCENT.geo} />
            ))
          ) : (
            <p className="text-[11px] text-slate-400">No geo sub-scores in batch data.</p>
          )}
        </div>

        <div className="mb-2 flex flex-wrap items-end gap-2">
          <label className="flex flex-col gap-0.5 text-[9px] font-semibold uppercase tracking-wide text-slate-500">
            Map · Country
            <select
              value={geoMapCountry}
              onChange={(e) => setGeoMapCountry(e.target.value)}
              className="max-w-[140px] rounded-md border border-slate-200 bg-white px-2 py-1 text-[11px] font-normal normal-case text-slate-800"
            >
              <option value="">All (current filters)</option>
              {geoMapFilterOptions.countries.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>
          <label className="flex flex-col gap-0.5 text-[9px] font-semibold uppercase tracking-wide text-slate-500">
            Map · Material class
            <select
              value={geoMapMaterialClass}
              onChange={(e) => setGeoMapMaterialClass(e.target.value)}
              className="max-w-[160px] rounded-md border border-slate-200 bg-white px-2 py-1 text-[11px] font-normal normal-case text-slate-800"
            >
              <option value="">All (current filters)</option>
              {geoMapFilterOptions.materialClasses.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>
          <label className="flex flex-col gap-0.5 text-[9px] font-semibold uppercase tracking-wide text-slate-500">
            Map · Category
            <select
              value={geoMapSubclass}
              onChange={(e) => setGeoMapSubclass(e.target.value)}
              className="max-w-[180px] rounded-md border border-slate-200 bg-white px-2 py-1 text-[11px] font-normal normal-case text-slate-800"
              title="Material subclass / category from supplier–material metadata"
            >
              <option value="">All (current filters)</option>
              {geoMapFilterOptions.subclasses.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>
          <label className="flex flex-col gap-0.5 text-[9px] font-semibold uppercase tracking-wide text-slate-500">
            Map · Geo level
            <select
              value={geoMapRiskLevel}
              onChange={(e) => setGeoMapRiskLevel(e.target.value)}
              className="max-w-[120px] rounded-md border border-slate-200 bg-white px-2 py-1 text-[11px] font-normal normal-case text-slate-800"
              title="Filter map aggregation to suppliers at this geopolitical risk level"
            >
              <option value="">All levels</option>
              <option value="LOW">LOW</option>
              <option value="MEDIUM">MEDIUM</option>
              <option value="HIGH">HIGH</option>
              <option value="CRITICAL">CRITICAL</option>
            </select>
          </label>
          {(geoMapCountry || geoMapMaterialClass || geoMapSubclass || geoMapRiskLevel) && (
            <button
              type="button"
              onClick={() => {
                setGeoMapCountry('')
                setGeoMapMaterialClass('')
                setGeoMapSubclass('')
                setGeoMapRiskLevel('')
              }}
              className="rounded-md border border-slate-200 bg-slate-50 px-2 py-1 text-[10px] font-semibold text-slate-600 hover:bg-slate-100"
            >
              Reset map filters
            </button>
          )}
        </div>
        <p className="mb-1.5 text-[8px] leading-snug text-slate-400">
          Map aggregates suppliers in the current overview filters, then optionally narrows by country, material class,
          category (subclass), or geopolitical risk level (LOW/MEDIUM/HIGH/CRITICAL).
        </p>

        <div className="h-[220px] w-full overflow-hidden rounded-xl border border-slate-100 bg-slate-50">
          <Suspense
            fallback={<div className="flex h-full items-center justify-center text-sm text-slate-400">Loading map…</div>}
          >
            <RiskMap data={countryAgg} highlight={geoMapCountry} mapMetric="geopolitical" height={220} />
          </Suspense>
        </div>

        <TopSuppliersList
          rows={filtered}
          scoreKey="geopolitical_risk_score"
          levelKey="geopolitical_risk_level"
          color={ACCENT.geo}
          title="Top geopolitical risk"
          fetchAlternates
          subKpiSpec={TOP_SUPPLIER_SUBKPI_BY_PILLAR.geopolitical}
          showTopAsCritical
        />

        <PortfolioTrendChart metricKey="avg_geo" accent={ACCENT.geo} refreshKey={trendRefreshKey} />
        <PillarInsight pillar="geopolitical">{narrativeGeo(filtered)}</PillarInsight>
        <PillarLink to="/analysis?pillar=geopolitical" />
      </div>

      {/* ── Operational ──────────────────────────────────── */}
      <div className={PILLAR_BOX} style={{ borderTopWidth: 3, borderTopColor: ACCENT.op }}>
        <div className="mb-2 flex items-start gap-2">
          <span
            className="mt-1 h-8 w-1 shrink-0 rounded-full"
            style={{ backgroundColor: ACCENT.op }}
            aria-hidden
          />
          <div className="min-w-0 flex-1">
            <h3 className="text-sm font-bold uppercase tracking-wide text-slate-800">Operational risk</h3>
            <p className="mt-0.5 text-[10px] leading-snug text-slate-600">
              Measures PO execution: delivery delays, quality, fill rate, and rejections from your purchase history.
            </p>
            <p className="text-[10px] text-slate-500">Model weight {modelWeight(perf)}</p>
          </div>
        </div>

        <PillarSummaryVisual
          avgScore={avgScore(filtered, 'performance_risk_score')}
          dist={distPerf}
          color={ACCENT.op}
          label="Operational"
          topKpis={perfKpis}
        />

        <p className="mb-1.5 text-[9px] font-bold uppercase tracking-wider text-slate-500">KPIs</p>
        <div className="mb-2 space-y-1.5">
          {perfKpis.length ? (
            perfKpis.map((k) => (
              <KpiBarRow key={k.key} label={k.label} value={k.value} accent={ACCENT.op} />
            ))
          ) : (
            <p className="text-[11px] text-slate-400">No PO sub-scores.</p>
          )}
        </div>

        <PoOperationalMonthlyTrendChart refreshKey={trendRefreshKey} />

        <TopSuppliersList
          rows={filtered}
          scoreKey="performance_risk_score"
          levelKey="performance_risk_level"
          color={ACCENT.op}
          title="Top operational risk"
          fetchAlternates
          subKpiSpec={TOP_SUPPLIER_SUBKPI_BY_PILLAR.operational}
        />

        <PortfolioTrendChart
          metricKey="avg_performance"
          accent={ACCENT.op}
          refreshKey={trendRefreshKey}
          compareMetricKey="avg_overall"
          primaryName="Avg operational"
          compareName="Avg overall"
          referenceLineY={OPERATIONAL_CRITICAL_MIN}
          referenceLineLabel={`Op. CRIT ≥${OPERATIONAL_CRITICAL_MIN}`}
          subtitle="Portfolio trend · operational vs overall"
        />
        <PillarInsight pillar="operational">{narrativePerformance(filtered)}</PillarInsight>
        <PillarLink to="/analysis?pillar=operational" />
      </div>

      {/* ── Financial ────────────────────────────────────── */}
      <div className={PILLAR_BOX} style={{ borderTopWidth: 3, borderTopColor: ACCENT.fin }}>
        <div className="mb-2 flex items-start gap-2">
          <span
            className="mt-1 h-8 w-1 shrink-0 rounded-full"
            style={{ backgroundColor: ACCENT.fin }}
            aria-hidden
          />
          <div className="min-w-0 flex-1">
            <h3 className="text-sm font-bold uppercase tracking-wide text-slate-800">Financial risk</h3>
            <p className="mt-0.5 text-[10px] leading-snug text-slate-600">
              Measures market-linked fundamentals (debt, liquidity, profitability, volatility, trend) and optional news
              when live data runs.
            </p>
            <p className="text-[10px] text-slate-500">Model weight {modelWeight(fin)}</p>
          </div>
        </div>

        <PillarSummaryVisual
          avgScore={avgScore(filtered, 'financial_risk_score')}
          dist={distFin}
          color={ACCENT.fin}
          label="Financial"
          topKpis={finKpis}
        />

        <p className="mb-1.5 text-[9px] font-bold uppercase tracking-wider text-slate-500">KPIs</p>
        <div className="mb-2 space-y-1.5">
          {finKpis.length ? (
            finKpis.map((k) => (
              <KpiBarRow key={k.key} label={k.label} value={k.value} accent={ACCENT.fin} />
            ))
          ) : (
            <p className="text-[11px] text-slate-400">No financial sub-scores in batch data.</p>
          )}
        </div>

        <TopSuppliersList
          rows={filtered}
          scoreKey="financial_risk_score"
          levelKey="financial_risk_level"
          color={ACCENT.fin}
          title="Top financial risk"
          fetchAlternates
          subKpiSpec={TOP_SUPPLIER_SUBKPI_BY_PILLAR.financial}
        />

        <PortfolioTrendChart metricKey="avg_financial" accent={ACCENT.fin} refreshKey={trendRefreshKey} />
        <PillarInsight pillar="financial">{narrativeFinancial(filtered)}</PillarInsight>
        <PillarLink to="/analysis?pillar=financial" />
      </div>

      {/* ── Dependency ───────────────────────────────────── */}
      <div className={PILLAR_BOX} style={{ borderTopWidth: 3, borderTopColor: ACCENT.dep }}>
        <div className="mb-2 flex items-start gap-2">
          <span
            className="mt-1 h-8 w-1 shrink-0 rounded-full"
            style={{ backgroundColor: ACCENT.dep }}
            aria-hidden
          />
          <div className="min-w-0 flex-1">
            <h3 className="text-sm font-bold uppercase tracking-wide text-slate-800">Dependency risk</h3>
            <p className="mt-0.5 text-[10px] leading-snug text-slate-600">
              Measures spend concentration, single-source materials, geography of spend, volatility, and lead time—how
              hard it would be to replace or rebalance the supplier.
            </p>
            <p className="text-[10px] text-slate-500">Model weight {modelWeight(dep)}</p>
          </div>
        </div>

        <PillarSummaryVisual
          avgScore={avgScore(filtered, 'dependency_risk_score')}
          dist={distDep}
          color={ACCENT.dep}
          label="Dependency"
          topKpis={depKpis}
        />

        <p className="mb-1.5 text-[9px] font-bold uppercase tracking-wider text-slate-500">KPIs</p>
        <div className="mb-2 space-y-1.5">
          {depKpis.map((k) => (
            <KpiBarRow key={k.key} label={k.label} value={k.value} accent={ACCENT.dep} />
          ))}
        </div>

        <TopSuppliersList
          rows={filtered}
          scoreKey="dependency_risk_score"
          levelKey="dependency_risk_level"
          color={ACCENT.dep}
          title="Most dependent suppliers"
          fetchAlternates
          subKpiSpec={TOP_SUPPLIER_SUBKPI_BY_PILLAR.dependency}
        />

        <PortfolioTrendChart metricKey="avg_dependency" accent={ACCENT.dep} refreshKey={trendRefreshKey} />
        <PillarInsight pillar="dependency">{narrativeDependency(filtered)}</PillarInsight>
        <PillarLink to="/analysis?pillar=dependency" />
      </div>
    </div>
  )
}
