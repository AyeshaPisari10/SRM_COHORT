import type { CountryAggRow, RiskDist, SupplierRow } from '../../types/overview'

export function normalizeLevel(raw: unknown): keyof RiskDist | '' {
  if (raw == null || raw === '') return ''
  const s = String(raw).trim().toUpperCase()
  if (s === 'LOW' || s === 'MEDIUM' || s === 'HIGH' || s === 'CRITICAL') return s
  return ''
}

/** Fallback only when `financial_risk_level` is missing. With cohort_percentile, API sends levels; absolute bands in financial_proxy_map.json. */
const FIN_BANDS: { k: keyof RiskDist; lo: number; hi: number }[] = [
  { k: 'LOW', lo: 0, hi: 35 },
  { k: 'MEDIUM', lo: 35, hi: 52 },
  { k: 'HIGH', lo: 52, hi: 68 },
  { k: 'CRITICAL', lo: 68, hi: 100.001 },
]

/** Fallback when `geopolitical_risk_level` is missing. Cohort mode uses server-assigned levels + meta.cohort_risk_bands. */
const GEO_BANDS: { k: keyof RiskDist; lo: number; hi: number }[] = [
  { k: 'LOW', lo: 0, hi: 20 },
  { k: 'MEDIUM', lo: 20, hi: 35 },
  { k: 'HIGH', lo: 35, hi: 55 },
  { k: 'CRITICAL', lo: 55, hi: 100.001 },
]

function levelFromScoreBands(score: number, bands: { k: keyof RiskDist; lo: number; hi: number }[]): keyof RiskDist {
  for (const b of bands) {
    if (score >= b.lo && score < b.hi) return b.k
  }
  return 'CRITICAL'
}

/**
 * Financial / geopolitical: use stored level when valid; otherwise derive from score
 * (covers DATA_UNAVAILABLE and empty labels so counts sum to cohort size).
 */
export function effectiveFinGeoLevel(
  row: SupplierRow,
  levelKey: keyof SupplierRow,
  scoreKey: keyof SupplierRow,
  pillar: 'financial' | 'geopolitical',
): keyof RiskDist | null {
  const lv = normalizeLevel(row[levelKey])
  if (lv) return lv
  const v = row[scoreKey]
  const s = typeof v === 'number' && !Number.isNaN(v) ? v : null
  if (s == null) return null
  return levelFromScoreBands(s, pillar === 'financial' ? FIN_BANDS : GEO_BANDS)
}

export function pillarLevelDistributionFinGeo(
  rows: SupplierRow[],
  levelKey: keyof SupplierRow,
  scoreKey: keyof SupplierRow,
  pillar: 'financial' | 'geopolitical',
): RiskDist {
  const d: RiskDist = { LOW: 0, MEDIUM: 0, HIGH: 0, CRITICAL: 0 }
  for (const r of rows) {
    const lv = effectiveFinGeoLevel(r, levelKey, scoreKey, pillar)
    if (lv) d[lv]++
  }
  return d
}

export function avgScore(rows: SupplierRow[], key: keyof SupplierRow): number | null {
  const nums: number[] = []
  for (const r of rows) {
    const v = r[key]
    if (typeof v === 'number' && !Number.isNaN(v)) nums.push(v)
  }
  if (!nums.length) return null
  return nums.reduce((a, b) => a + b, 0) / nums.length
}

export function levelDistribution(rows: SupplierRow[], levelKey: keyof SupplierRow): RiskDist {
  const d: RiskDist = { LOW: 0, MEDIUM: 0, HIGH: 0, CRITICAL: 0 }
  for (const r of rows) {
    const lv = normalizeLevel(r[levelKey])
    if (lv in d) d[lv as keyof RiskDist]++
  }
  return d
}

/**
 * Rank suppliers in this cohort by overall_risk_score (desc): top criticalTopN → CRITICAL,
 * next highNextN → HIGH, remainder split evenly between LOW and MEDIUM.
 */
export function cohortRankLevelDistribution(
  rows: SupplierRow[],
  criticalTopN = 5,
  highNextN = 5,
): RiskDist {
  const empty: RiskDist = { LOW: 0, MEDIUM: 0, HIGH: 0, CRITICAL: 0 }
  const scored = rows
    .map((r) => {
      const s = r.overall_risk_score
      return typeof s === 'number' && !Number.isNaN(s) ? { score: s } : null
    })
    .filter((x): x is { score: number } => x != null)
    .sort((a, b) => b.score - a.score)
  const n = scored.length
  if (n === 0) return empty
  const cn = Math.min(Math.max(0, criticalTopN), n)
  const hn = Math.min(Math.max(0, highNextN), Math.max(0, n - cn))
  const rest = n - cn - hn
  const lowCount = Math.floor(rest / 2)
  const medCount = rest - lowCount
  return { CRITICAL: cn, HIGH: hn, MEDIUM: medCount, LOW: lowCount }
}

export function highCriticalPct(rows: SupplierRow[], levelKey: keyof SupplierRow): number {
  if (!rows.length) return 0
  let n = 0
  for (const r of rows) {
    const lv = normalizeLevel(r[levelKey])
    if (lv === 'HIGH' || lv === 'CRITICAL') n++
  }
  return (100 * n) / rows.length
}

/** 0 = Low, 1 = Medium, 2 = High — from 0–100 score */
export function scoreTertile(score: number | null | undefined): number {
  if (score == null || Number.isNaN(score)) return 1
  if (score < 33.34) return 0
  if (score < 66.67) return 1
  return 2
}

const TERTILE_LABELS = ['Low', 'Medium', 'High'] as const

export function tertileLabel(i: number): string {
  return TERTILE_LABELS[Math.min(2, Math.max(0, i))] ?? 'Medium'
}

export function dominantLevel(dist: RiskDist): keyof RiskDist {
  let best: keyof RiskDist = 'LOW'
  let n = -1
  for (const k of ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW'] as const) {
    if (dist[k] > n) {
      n = dist[k]
      best = k
    }
  }
  return best
}

export function buildCountryAggregates(rows: SupplierRow[]): CountryAggRow[] {
  const by: Record<string, SupplierRow[]> = {}
  for (const r of rows) {
    const c = (r.country || 'Unknown').trim() || 'Unknown'
    if (!by[c]) by[c] = []
    by[c].push(r)
  }
  return Object.entries(by).map(([country, list]) => {
    const avg = (key: keyof SupplierRow) => avgScore(list, key)
    const dom = (levelKey: keyof SupplierRow) => dominantLevel(levelDistribution(list, levelKey))
    return {
      country,
      suppliers: list.length,
      avgPerf: avg('performance_risk_score'),
      avgDep: avg('dependency_risk_score'),
      avgOverall: avg('overall_risk_score'),
      avgFinancial: avg('financial_risk_score'),
      avgGeo: avg('geopolitical_risk_score'),
      levelPerf: dom('performance_risk_level'),
      levelDep: dom('dependency_risk_level'),
      levelOverall: dom('overall_risk_level'),
      levelFinancial: dom('financial_risk_level'),
      levelGeo: dom('geopolitical_risk_level'),
    }
  })
}

export function topCountriesByAvgOverall(rows: SupplierRow[], take = 3): { country: string; avg: number }[] {
  const m: Record<string, { sum: number; n: number }> = {}
  for (const r of rows) {
    const c = r.country || 'Unknown'
    const o = r.overall_risk_score
    if (typeof o !== 'number' || Number.isNaN(o)) continue
    if (!m[c]) m[c] = { sum: 0, n: 0 }
    m[c].sum += o
    m[c].n++
  }
  return Object.entries(m)
    .map(([country, v]) => ({ country, avg: v.n ? v.sum / v.n : 0 }))
    .sort((a, b) => b.avg - a.avg)
    .slice(0, take)
}

/** Highest mean geopolitical risk score by country (for geo pillar). */
export function topCountriesByAvgGeo(rows: SupplierRow[], take = 3): { country: string; avg: number }[] {
  const m: Record<string, { sum: number; n: number }> = {}
  for (const r of rows) {
    const c = r.country || 'Unknown'
    const o = r.geopolitical_risk_score
    if (typeof o !== 'number' || Number.isNaN(o)) continue
    if (!m[c]) m[c] = { sum: 0, n: 0 }
    m[c].sum += o
    m[c].n++
  }
  return Object.entries(m)
    .map(([country, v]) => ({ country, avg: v.n ? v.sum / v.n : 0 }))
    .sort((a, b) => b.avg - a.avg)
    .slice(0, take)
}

export function distinctCountryCount(rows: SupplierRow[]): number {
  return new Set(rows.map((r) => (r.country || '').trim() || 'Unknown')).size
}
