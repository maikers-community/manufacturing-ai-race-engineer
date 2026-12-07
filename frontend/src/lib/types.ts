export type Gap = { seconds: number } | { laps: number } | null;

export interface ChannelSpec {
  name: string;
  unit: string;
  group: string;
  label: string;
  warn_low: number | null;
  warn_high: number | null;
  alarm_low: number | null;
  alarm_high: number | null;
}

export interface Weather {
  air_temp_c: number;
  track_temp_c: number;
  humidity_pct: number;
  pressure_hpa: number;
  wind_speed_kph: number;
  wind_direction_deg: number;
  rain_intensity: number;
  raining: boolean;
}

export interface Frame {
  t: number;
  status: "running" | "pit" | "finished" | "retired" | "failed";
  lap: number;
  lap_distance_m: number;
  lap_fraction: number;
  sector: number;
  in_pit: boolean;
  pit_phase: string | null;
  driver: string;
  stint: number;
  stint_lap: number;
  tyre_age_laps: number;
  tyre_compound: string;
  weather: Weather;
  failure: { type: string; mode: string; t: number } | null;
  channels: Record<string, number>;
}

export interface Standing {
  position: number;
  class_position: number;
  car: string;
  class: string;
  team: string;
  manufacturer: string;
  laps: number;
  status: string;
  in_pit: boolean;
  gap_to_leader: Gap;
  gap_to_class_leader: Gap;
  interval: Gap;
  last_lap_s: number | null;
  pit_stops: number;
  driver: string;
  stint_laps: number;
  lap_progress: number;
  track_distance_m: number | null;
}

export interface RaceState {
  t: number;
  flag: string;
  flag_name: string;
  weather: Weather;
  focus: Standing | null;
  standings: Standing[];
}

export interface RaceEvent {
  t: number;
  type: string;
  car: string | null;
  message: string;
  data: Record<string, unknown>;
}

export interface FaultTruth {
  type: string;
  label: string;
  component: string;
  active: boolean;
  progress: number;
  severity: number;
  causes_failure: boolean;
  failure_time_s: number | null;
  time_to_failure_s: number | null;
  failed: boolean;
}

export interface Scenario {
  id: string;
  name: string;
  description: string;
  dataset_id: string;
  focus_car: string;
  seed: number;
  start_at_s: number;
  faults: { type: string; onset_s: number; time_to_failure_s: number; label: string }[];
}

export interface SessionInfo {
  scenario: Scenario;
  dataset: { id: string; name: string };
  track: { id: string; name: string; length_m: number; sector_bounds_m: number[] };
  duration_s: number;
  race_start_utc: number;
  focus_car: { car: string; class: string; team: string; manufacturer: string };
  cars: number;
  flag_periods: { t: number; flag: string; name: string }[];
}

export interface SessionStatus {
  session_id: number;
  scenario_id: string;
  t: number;
  playing: boolean;
  speed: number;
  duration_s: number;
  finished: boolean;
}

export type StreamMessage =
  | { type: "idle" }
  | ({ type: "session"; info: SessionInfo } & SessionStatus)
  | ({
      type: "tick";
      frame: Frame;
      events: RaceEvent[];
      race?: RaceState;
      truth?: FaultTruth[];
    } & SessionStatus);

// ---------------------------------------------------------------- Phase 2

export interface TrackInfo {
  id: string;
  name: string;
  length_m: number;
  sector_bounds_m: number[];
  centerline: [number, number, number, number][]; // x, y, dist_m, ref speed kph
  labels: { name: string; dist_m: number }[];
  pit_lane: [number, number][][];
  attribution: string | null;
}

export interface LapSummary {
  lap: number;
  t_end: number;
  lap_time_s: number;
  sectors_s: number[] | null;
  pit_time_s: number;
  in_pit_at_line: boolean;
  flag: string;
  driver: string;
  stint: number;
  stint_lap: number;
  tyre_compound: string;
  tyre_age_laps: number;
  tyres_changed: boolean;
  pace: number;
  energy_used_pct: number;
  channels: Record<string, number>;
}

export interface LapTimes {
  t: number;
  class: string | null;
  cars: Record<
    string,
    {
      team: string;
      class: string;
      manufacturer: string;
      laps: number[];
      t_end: number[];
      lap_time_s: number[];
      pit: boolean[];
      flag: string[];
    }
  >;
}

export interface WeatherHistory {
  t: number[];
  air_temp_c: number[];
  track_temp_c: number[];
  humidity_pct: number[];
  rain_intensity: number[];
}

/* ------------------------------------------------ predictive maintenance */

export type HealthStatus = "ok" | "watch" | "warning" | "critical";

export interface HealthDiagnosis {
  fault: string;
  component: string;
  description: string;
  failure_mode: string;
  causes_failure: boolean;
  probability: number;
  explained: number;
  severity: number;
}

export interface HealthPrognosis {
  fault: string;
  failure_mode: string;
  predicted_failure_t: number;
  predicted_failure_low_t: number;
  predicted_failure_high_t: number;
  ttf_s: number;
  ttf_low_s: number;
  ttf_high_s: number;
  onset_estimate_t: number;
  severity: number;
  based_on_laps: number;
}

export interface HealthHistoryRow {
  lap: number;
  t: number;
  scored: boolean;
  score: number | null;
  status: HealthStatus;
  top_fault: string | null;
  top_probability: number | null;
  predicted_failure_t: number | null;
  predicted_failure_low_t: number | null;
  predicted_failure_high_t: number | null;
  classic: "ok" | "warn" | "alarm";
}

export interface HealthAssessment {
  t: number;
  model: { trained_on: string | null; watch_threshold: number; alert_threshold: number };
  car_failed: boolean;
  status: HealthStatus;
  lap: number | null;
  lap_t_end?: number;
  scored_laps: number;
  last_lap_scored?: boolean;
  last_lap_reason?: string | null;
  anomaly: { score: number; watch: number; alert: number };
  contributors: { channel: string; label: string; unit: string; actual: number; expected: number; z: number }[];
  diagnosis: HealthDiagnosis[];
  unknown_probability: number;
  prognosis: HealthPrognosis | null;
  episode: { start_t: number | null; first_warning_t: number | null; first_critical_t: number | null } | null;
  classic: { level: "ok" | "warn" | "alarm"; channels: string[]; first_warn_t: number | null; first_alarm_t: number | null };
  history: HealthHistoryRow[] | null;
}

// ---------------------------------------------------------------- Phase 4: strategy
export type StrategyAction = "BOX_NOW" | "BOX_EARLY" | "STAY_OUT" | "NONE";

export interface StrategyOption {
  id: string; // "plan" | "box_0" | "box_1" ...
  label: string;
  box_lap: number | null;
  delta_s: { mean: number; p10: number; p50: number; p90: number }; // + = better than the plan
  p_better: number;
  p_worse: number;
  expected_position: number;
  p_position_gain: number;
  p_position_loss: number;
  position_dist: Record<string, number>;
  first_stop_flag_share: { green: number; FCY: number; SC: number };
  stops_mean: number;
}

export interface RivalPrediction {
  car: string;
  team: string;
  manufacturer: string;
  position: number;
  status: string;
  in_pit: boolean;
  laps: number;
  progress: number;
  pace_s: number;
  stint_laps: number;
  energy_used: number;
  budget: number;
  pit_stops: number;
  tyre_age_laps: number;
  compound: string;
  next_pit_lap: number | null;
  next_pit_lap_lo: number | null;
  next_pit_lap_hi: number | null;
  next_pit_t: number | null;
  gap_s: number | null;
}

export interface PitLossSummary {
  median: number;
  p10: number;
  p90: number;
  n: number;
}

export interface StrategyAssessment {
  t: number;
  as_of_t: number;
  model: { priors_from: string; class: string; samples: number; energy_source: string };
  situation: {
    flag: string;
    flag_kind: "green" | "SC" | "FCY" | "other";
    neutralisation: {
      current: "SC" | "FCY" | null;
      current_since_s: number | null;
      expected_remaining_s: number | null;
      rate_per_hour: { SC: number; FCY: number };
      observed: { SC: number; FCY: number };
      green_hours: number;
      prob_within: Record<string, { SC: number; FCY: number; any: number }>;
    };
    rain: {
      raining_now: boolean;
      issued_t: number;
      p_rain_within: Record<string, number>;
      curve: { lead_s: number; p: number }[];
      source: string;
    };
    pit_loss_s: { green: PitLossSummary; SC: PitLossSummary; FCY: PitLossSummary };
    class_green_lap_s: number;
  };
  outlook: { lead_s: number; t: number; p_neutral_by: number; p_rain: number | null }[];
  rivals: RivalPrediction[];
  focus: {
    car: string;
    status: string;
    laps?: number;
    class_position?: number;
    pace_s?: number;
    stint_laps?: number;
    tyre_age_laps?: number;
    compound?: string;
    energy_pct?: number;
    per_lap_pct?: number;
    laps_left?: number;
    max_extra_laps?: number;
  };
  horizon_s?: number;
  race_end_in_horizon?: boolean;
  options: StrategyOption[];
  recommendation: {
    action: StrategyAction;
    option_id?: string;
    headline: string;
    confidence: number | null;
    reasons: string[];
    advisory?: string;
  };
  assumptions: string[];
  compute_ms: number;
}

// --------------------------------------------------------- Phase 5: combined decision
export interface DecisionRepair {
  kind: "repair" | "inspect" | "sensor_check";
  fault: string | null;
  component: string | null;
  label: string;
  extra_s: number;
  at: string; // "this lap" | "lap 105" | "this stop"
  lap: number | null;
}

export interface DecisionOption {
  id: string; // "plan" | "box_k" | "no_repair"
  label: string;
  box_lap: number | null;
  stop_t: number | null;
  strategy_delta_s: number;
  strategy_p10_s: number;
  strategy_p90_s: number;
  p_better: number | null;
  repair_s: number;
  p_fail_before_stop: number;
  risk_s: number;
  expected_s: number;
}

export interface TechnicalIssue {
  kind: "none" | "watch" | "failure" | "failure_pending" | "sensor" | "unknown";
  status: HealthStatus;
  score?: number | null;
  fault?: string;
  component?: string | null;
  failure_mode?: string | null;
  probability?: number;
  unknown_probability?: number;
  predicted_failure_t?: number;
  predicted_failure_low_t?: number;
  predicted_failure_high_t?: number;
}

export interface DecisionLogEntry {
  id: number;
  t: number;
  key: string;
  verdict: "approved" | "rejected";
  note: string | null;
  action: StrategyAction;
  box_lap: number | null;
  repair: DecisionRepair | null;
  headline: string;
  driver: "technical" | "strategy";
  agrees_with_strategy: boolean;
  recorded_at_unix: number;
}

export interface CombinedDecision {
  t: number;
  as_of_t: number;
  strategy_as_of_t: number | null;
  key: string;
  action: StrategyAction;
  box_lap: number | null;
  repair: DecisionRepair | null;
  headline: string;
  reasons: string[];
  options: DecisionOption[];
  chosen_option: string | null;
  confidence: number | null;
  driver: "technical" | "strategy";
  agrees_with_strategy: boolean;
  requires_approval: boolean;
  technical: TechnicalIssue;
  strategy: { action: StrategyAction; option_id: string | null; headline: string; confidence: number | null };
  assumptions: string[];
  advisory: string;
  health_available: boolean;
  approval: DecisionLogEntry | null;
}

export interface AgentReadiness {
  enabled: boolean;
  model: string;
}

export interface EngineerSource {
  id: string;
  label: string;
}

export interface EngineerReply {
  answer: string;
  feedback_id: string;
  sources: EngineerSource[];
  tools_used: string[];
  as_of_seconds: number;
  model: string;
}

export interface EngineerFeedbackSummary {
  total: number;
  helpful: number;
  unhelpful: number;
  helpfulness_rate: number | null;
}
