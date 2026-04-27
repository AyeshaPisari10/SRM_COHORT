/** Supplier row returned by GET /api/overview (subset of fields used in UI). */
export interface SupplierRow {
  supplier_id: string
  supplier_name?: string
  country?: string
  performance_risk_score?: number | null
  performance_risk_level?: string
  financial_risk_score?: number | null
  financial_risk_level?: string
  geopolitical_risk_score?: number | null
  geopolitical_risk_level?: string
  dependency_risk_score?: number | null
  dependency_risk_level?: string
  overall_risk_score?: number | null
  overall_risk_level?: string
  perf_components?: Record<string, number | null | undefined>
  dep_components?: Record<string, number | null | undefined>
  fin_components?: Record<string, number | null | undefined>
  geo_components?: Record<string, number | null | undefined>
  material_codes?: string[]
  material_classes?: string[]
  material_subclasses?: string[]
  /** Present when supplier_master includes latitude/longitude (or lat/lon). */
  latitude?: number | null
  longitude?: number | null
  spend_share_pct?: number | null
}

export interface OverviewMeta {
  overview_generated_at?: string
  /** Snapshot of cohort min/max score per level + target_fractions (when cohort assignment is on). */
  cohort_risk_bands?: Record<string, unknown>
  refresh_scope?: string
  /** Count of suppliers for which live financial + geo were applied (when live_fin_geo=1). */
  live_fin_geo_applied?: number
  /** Parallel worker pool size for live I/O (when live fin/geo ran). */
  live_fetch_workers?: number
  /** Suppliers in live scope for this response. */
  live_fin_geo_scope_suppliers?: number
  /** Distinct countries for which geo was fetched once (deduped). */
  live_geo_country_fetches?: number
  /** Suppliers without country on file — geo fetched by supplier_id. */
  live_geo_supplier_fallback_fetches?: number
}

export interface OverviewSummary {
  total_suppliers?: number
  total_countries?: number
  total_materials?: number
  countries?: string[]
  material_classes?: string[]
  material_subclasses?: string[]
  /** Rows in supplier_master.csv before UNKNOWN country / invalid vendor_mco drops */
  suppliers_loaded_from_master_file?: number
  /** Suppliers removed during RiskEngine cleaning (not repaired) */
  suppliers_removed_for_data_quality?: number
}

export interface OverviewResponse {
  suppliers: SupplierRow[]
  summary: OverviewSummary
  meta?: OverviewMeta
}

export interface CascadeSupplierOption {
  supplier_id: string
  supplier_name?: string
  country?: string
}

export interface CascadeResponse {
  suppliers?: CascadeSupplierOption[]
  countries?: string[]
  material_codes?: string[]
  material_classes?: string[]
  material_subclasses?: string[]
}

/** Point from GET /api/store/snapshots/trend */
export interface PortfolioTrendPoint {
  captured_at: string
  source?: string
  supplier_count?: number
  avg_overall?: number | null
  avg_performance?: number | null
  avg_financial?: number | null
  avg_geo?: number | null
  avg_dependency?: number | null
}

/** Live /api/risk response shape varies by risk_type — keep loose. */
export type LiveRiskResult = Record<string, unknown> & {
  error?: string
  fetched_at?: string
  overall_risk_score?: number
  overall_risk_level?: string
  supplier_id?: string
  country?: string
  composite_score?: number
  risk_level?: string
  ticker?: string
  components?: Record<string, number | null>
  financial_components?: Record<string, number | null>
  performance?: { performance_risk_score?: number }
  financial?: { financial_risk_score?: number }
  geopolitical?: { geopolitical_risk_score?: number }
  dependency?: { dependency_risk_score?: number }
}

export interface KpiComponentRow {
  key: string
  label: string
  value?: number | null
}

export type RiskDist = Record<'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL', number>

/** Row from POST /api/store/snapshots/cohort-trend */
export interface CohortTrendBatchPoint {
  captured_at: string
  supplier_count?: number
  avg_overall?: number | null
  cohort_rank_distribution?: RiskDist
}

export type MapMetricId = 'overall' | 'performance' | 'financial' | 'geopolitical' | 'dependency'

export interface CountryAggRow {
  country: string
  suppliers: number
  avgPerf: number | null
  avgDep: number | null
  avgOverall: number | null
  avgFinancial: number | null
  avgGeo: number | null
  levelPerf: string
  levelDep: string
  levelOverall: string
  levelFinancial: string
  levelGeo: string
}
