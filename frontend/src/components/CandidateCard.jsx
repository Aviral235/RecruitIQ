import { useState } from "react";
import {
  Brain, Activity, ChevronDown, ChevronUp,
  CheckCircle2, XCircle, AlertTriangle, ShieldCheck,
  ShieldAlert, ShieldX, Shield, Percent,
} from "lucide-react";

/* ── Constants ──────────────────────────────────────────────────────────── */

export const TIERS = {
  strong_fit:      { label: "Strong Fit",      color: "text-emerald-700 bg-emerald-50 border-emerald-200" },
  good_fit:        { label: "Good Fit",         color: "text-amber-700 bg-amber-50 border-amber-200" },
  fair_fit:        { label: "Fair Fit",         color: "text-orange-700 bg-orange-50 border-orange-200" },
  not_recommended: { label: "Not Recommended",  color: "text-gray-500 bg-gray-100 border-gray-200" },
};

const CONFIDENCE_CONFIG = {
  HIGH:       { label: "HIGH CONFIDENCE",  Icon: ShieldCheck, cls: "text-emerald-700 bg-emerald-50 border-emerald-300" },
  MEDIUM:     { label: "MEDIUM",           Icon: Shield,      cls: "text-amber-700 bg-amber-50 border-amber-300"    },
  LOW:        { label: "LOW",              Icon: ShieldAlert,  cls: "text-orange-700 bg-orange-50 border-orange-300" },
  DISQUALIFY: { label: "DISQUALIFY",       Icon: ShieldX,     cls: "text-red-700 bg-red-50 border-red-400"          },
};

const SCORE_LABELS = {
  semantic_fit:       "Semantic Fit",
  skills_depth:       "Skills Depth",
  experience_career:  "Experience & Career",
  engagement_signals: "Engagement Signals",
  platform_activity:  "Platform Activity",
};

const SCORE_MAXES = {
  semantic_fit: 30, skills_depth: 25, experience_career: 20,
  engagement_signals: 15, platform_activity: 10,
};

/* ── Helpers ────────────────────────────────────────────────────────────── */

function parseCandidate(c) {
  const profile = c.profile || {};
  const sig     = c.redrob_signals || {};
  const skills  = (c.skills || [])
    .map((s) => (typeof s === "object" ? s.name || "" : String(s)))
    .filter(Boolean);

  return {
    id:            c.candidate_id || c.id || "",
    name:          profile.anonymized_name || c.name || "Anonymous",
    title:         profile.current_title || c.current_role || "N/A",
    company:       profile.current_company || c.company || "N/A",
    location:      profile.location || c.location || "N/A",
    years:         profile.years_of_experience ?? c.years_experience ?? 0,
    headline:      profile.headline || "",
    skills,
    openToWork:    sig.open_to_work_flag ?? true,
    completeness:  sig.profile_completeness_score ?? 70,
    responseRate:  sig.recruiter_response_rate ?? 0,
    noticeDays:    sig.notice_period_days ?? 30,
    github:        sig.github_activity_score ?? -1,
    savedBy:       sig.saved_by_recruiters_30d ?? 0,
    connections:   sig.connection_count ?? 0,
    interviewRate: sig.interview_completion_rate ?? 0,
    verifiedEmail: sig.verified_email ?? false,
    verifiedPhone: sig.verified_phone ?? false,
    willRelocate:  sig.willing_to_relocate ?? false,
    workMode:      sig.preferred_work_mode ?? "flexible",
    assessments:   sig.skill_assessment_scores || {},
    score:         c.score || 0,
    totalScore:    c.total_score || 0,
    tier:          c.tier || "fair_fit",
    justification: c.justification || c.reasoning || "",
    keyStrengths:  c.key_strengths || [],
    keyGaps:       c.key_gaps || [],
    scores:        c.scores || {},
    rank:          c.rank || 0,
    explainability: c.explainability || null,
  };
}

/* ── Sub-components ─────────────────────────────────────────────────────── */

function SignalPill({ label, value, good }) {
  return (
    <span className={`text-xs px-2 py-0.5 rounded-full font-mono ${
      good ? "text-emerald-600 bg-emerald-50" : "text-gray-500 bg-gray-100"
    }`}>
      {label}: {value}
    </span>
  );
}

function ScoreBreakdown({ scores }) {
  if (!scores || Object.keys(scores).length === 0) return null;
  return (
    <div>
      <div className="riq-section-label">Score Breakdown</div>
      <div className="grid grid-cols-1 gap-2">
        {Object.entries(scores).map(([key, val]) => {
          const max = SCORE_MAXES[key] || 25;
          const pct = Math.min(100, (val / max) * 100);
          return (
            <div key={key} className="bg-gray-50 rounded-lg px-3 py-2">
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs text-gray-600">
                  {SCORE_LABELS[key] || key.replace(/_/g, " ")}
                </span>
                <span className="text-xs font-semibold text-gray-700">
                  {typeof val === "number" ? val.toFixed(1) : val}/{max}
                </span>
              </div>
              <div className="h-1 bg-gray-200 rounded-full overflow-hidden">
                <div
                  className="h-full bg-indigo-400 rounded-full transition-all duration-700"
                  style={{ width: `${pct}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function PlatformSignals({ d }) {
  return (
    <div>
      <div className="riq-section-label flex items-center gap-1">
        <Activity size={10} /> Platform Signals
      </div>
      <div className="flex flex-wrap gap-1.5">
        <SignalPill label="Completeness"   value={`${d.completeness.toFixed(0)}%`}          good={d.completeness >= 70} />
        <SignalPill label="Response Rate"  value={`${(d.responseRate * 100).toFixed(0)}%`}  good={d.responseRate >= 0.5} />
        <SignalPill label="Notice"         value={`${d.noticeDays}d`}                        good={d.noticeDays <= 30} />
        <SignalPill label="Interview Rate" value={`${(d.interviewRate * 100).toFixed(0)}%`} good={d.interviewRate >= 0.7} />
        {d.github >= 0 && (
          <SignalPill label="GitHub" value={`${d.github.toFixed(1)}/10`} good={d.github >= 7} />
        )}
        <SignalPill label="Saved"        value={d.savedBy}     good={d.savedBy >= 3} />
        <SignalPill label="Connections"  value={d.connections} good={d.connections >= 300} />
        <SignalPill label="Work Mode"    value={d.workMode}    good={true} />
        {d.willRelocate && <SignalPill label="Relocate"  value="Yes"      good={true} />}
        {d.verifiedEmail && <SignalPill label="Email"    value="Verified" good={true} />}
        {d.verifiedPhone && <SignalPill label="Phone"    value="Verified" good={true} />}
      </div>
    </div>
  );
}

function AssessmentScores({ assessments }) {
  if (!assessments || Object.keys(assessments).length === 0) return null;
  return (
    <div>
      <div className="riq-section-label">Skill Assessment Scores</div>
      <div className="flex flex-wrap gap-2">
        {Object.entries(assessments).map(([skill, score]) => (
          <div key={skill} className="bg-purple-50 border border-purple-100 rounded-lg px-2.5 py-1.5">
            <div className="text-xs text-purple-700 font-medium">{skill}</div>
            <div className="text-sm font-bold text-purple-900">{score}/100</div>
          </div>
        ))}
      </div>
    </div>
  );
}

function StrengthsGaps({ strengths, gaps }) {
  if (strengths.length === 0 && gaps.length === 0) return null;
  return (
    <div className="grid grid-cols-2 gap-3">
      {strengths.length > 0 && (
        <div>
          <div className="text-xs font-semibold text-emerald-600 uppercase tracking-wider mb-1.5">
            Strengths
          </div>
          {strengths.map((s, i) => (
            <div key={i} className="text-xs text-gray-600 flex items-start gap-1.5 mb-1">
              <CheckCircle2 size={10} className="text-emerald-500 mt-0.5 shrink-0" /> {s}
            </div>
          ))}
        </div>
      )}
      {gaps.length > 0 && (
        <div>
          <div className="text-xs font-semibold text-red-500 uppercase tracking-wider mb-1.5">
            Gaps
          </div>
          {gaps.map((g, i) => (
            <div key={i} className="text-xs text-gray-600 flex items-start gap-1.5 mb-1">
              <XCircle size={10} className="text-red-400 mt-0.5 shrink-0" /> {g}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/** Renders the deterministic explainability card from pipeline/explainer.py */
function ExplainabilityPanel({ ex }) {
  if (!ex) return null;

  const conf   = CONFIDENCE_CONFIG[ex.hire_confidence] || CONFIDENCE_CONFIG.LOW;
  const ConfIcon = conf.Icon;
  const expDelta = ex.experience_delta_years;

  return (
    <div className="border border-indigo-100 rounded-xl overflow-hidden">
      {/* Header bar */}
      <div className="bg-indigo-50 px-4 py-2.5 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Brain size={12} className="text-indigo-500" />
          <span className="text-xs font-mono font-semibold text-indigo-600 uppercase tracking-wider">
            Explainability Audit
          </span>
        </div>
        {/* Hire confidence badge */}
        <span className={`flex items-center gap-1 text-xs font-bold px-2.5 py-1 rounded-full border ${conf.cls}`}>
          <ConfIcon size={10} />
          {conf.label}
        </span>
      </div>

      <div className="px-4 py-3 space-y-3 bg-white">
        {/* Coverage bar */}
        <div>
          <div className="flex items-center justify-between mb-1">
            <span className="text-xs text-gray-500 flex items-center gap-1">
              <Percent size={9} /> Skill Coverage
            </span>
            <span className="text-xs font-semibold text-gray-700">
              {ex.skill_coverage_pct?.toFixed(0) ?? 0}%
            </span>
          </div>
          <div className="h-1.5 bg-gray-100 rounded-full overflow-hidden">
            <div
              className="h-full rounded-full transition-all duration-700"
              style={{
                width: `${ex.skill_coverage_pct ?? 0}%`,
                background: ex.skill_coverage_pct >= 60 ? "#10b981"
                           : ex.skill_coverage_pct >= 35 ? "#f59e0b" : "#f97316",
              }}
            />
          </div>
        </div>

        {/* Experience delta */}
        <div className="flex items-center gap-2">
          <span className="text-xs text-gray-500">Experience delta:</span>
          <span className={`text-xs font-bold font-mono ${
            expDelta >= 0 ? "text-emerald-600" : "text-red-500"
          }`}>
            {expDelta >= 0 ? "+" : ""}{expDelta?.toFixed(1)} yrs vs JD requirement
          </span>
        </div>

        {/* Skills met */}
        {ex.hard_skills_met?.length > 0 && (
          <div>
            <div className="text-xs font-semibold text-emerald-600 uppercase tracking-wider mb-1.5">
              ✓ Hard Skills Met
            </div>
            <div className="flex flex-wrap gap-1">
              {ex.hard_skills_met.map((s) => (
                <span key={s} className="text-xs bg-emerald-50 text-emerald-700 border border-emerald-200 px-2 py-0.5 rounded-md font-mono">
                  {s}
                </span>
              ))}
            </div>
          </div>
        )}

        {/* Soft matches */}
        {ex.soft_matches?.length > 0 && (
          <div>
            <div className="text-xs font-semibold text-amber-600 uppercase tracking-wider mb-1.5">
              ~ Soft Matches
            </div>
            <div className="flex flex-wrap gap-1">
              {ex.soft_matches.map((s) => (
                <span key={s} className="text-xs bg-amber-50 text-amber-700 border border-amber-200 px-2 py-0.5 rounded-md font-mono">
                  {s}
                </span>
              ))}
            </div>
          </div>
        )}

        {/* Missing criticals */}
        {ex.missing_criticals?.length > 0 && (
          <div>
            <div className="text-xs font-semibold text-red-500 uppercase tracking-wider mb-1.5">
              ✗ Missing Criticals
            </div>
            <div className="flex flex-wrap gap-1">
              {ex.missing_criticals.map((s) => (
                <span key={s} className="text-xs bg-red-50 text-red-600 border border-red-200 px-2 py-0.5 rounded-md font-mono">
                  {s}
                </span>
              ))}
            </div>
          </div>
        )}

        {/* Assessment verified */}
        {ex.assessment_verified && Object.keys(ex.assessment_verified).length > 0 && (
          <div>
            <div className="text-xs font-semibold text-purple-600 uppercase tracking-wider mb-1.5">
              ◎ Platform-Verified Skills
            </div>
            <div className="flex flex-wrap gap-1.5">
              {Object.entries(ex.assessment_verified).map(([skill, score]) => (
                <span key={skill} className="text-xs bg-purple-50 text-purple-700 border border-purple-200 px-2 py-0.5 rounded-md font-mono">
                  {skill}: {score}/100
                </span>
              ))}
            </div>
          </div>
        )}

        {/* Red flags */}
        {ex.red_flags?.length > 0 && (
          <div>
            <div className="text-xs font-semibold text-red-700 uppercase tracking-wider mb-1.5 flex items-center gap-1">
              <AlertTriangle size={10} /> Red Flags
            </div>
            <div className="space-y-1">
              {ex.red_flags.map((flag, i) => (
                <div key={i} className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg px-2.5 py-1.5 font-mono">
                  {flag}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

/* ── Main CandidateCard ─────────────────────────────────────────────────── */

/**
 * Collapsible card showing a ranked candidate's summary and (when expanded)
 * the full 5-dimension score breakdown, platform signals, AI reasoning,
 * and the deterministic explainability audit card.
 */
export default function CandidateCard({ candidate, rank }) {
  const [expanded, setExpanded] = useState(false);
  const d = parseCandidate(candidate);
  const t = TIERS[d.tier] || TIERS.fair_fit;

  const scoreColor =
    d.score >= 0.80 ? "#10b981" :
    d.score >= 0.65 ? "#f59e0b" : "#f97316";

  const rankBg =
    rank === 1 ? "bg-yellow-400 text-yellow-900" :
    rank === 2 ? "bg-gray-300 text-gray-700"     :
    rank === 3 ? "bg-orange-300 text-orange-800"  :
    "bg-slate-800 text-slate-300";

  return (
    <div
      className={`bg-white rounded-xl border transition-all duration-200 overflow-hidden
        ${expanded
          ? "border-indigo-300 shadow-md"
          : "border-gray-200 hover:border-gray-300 hover:shadow-sm"}`}
    >
      {/* ── Collapsed header ──────────────────────────────────── */}
      <div
        className="p-5 cursor-pointer"
        onClick={() => setExpanded((v) => !v)}
      >
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-start gap-3 flex-1 min-w-0">
            {/* Rank badge */}
            <div
              className={`w-8 h-8 rounded-lg flex items-center justify-center
                          text-xs font-bold shrink-0 ${rankBg}`}
            >
              #{rank}
            </div>

            {/* Name / role */}
            <div className="min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="font-semibold text-gray-900">{d.name}</span>
                <span className={`text-xs font-medium px-2 py-0.5 rounded-full border ${t.color}`}>
                  {t.label}
                </span>
                {d.openToWork && (
                  <span className="text-xs px-2 py-0.5 rounded-full bg-green-50 text-green-700 border border-green-200">
                    Open to Work
                  </span>
                )}
                {/* Hire confidence mini-badge in collapsed view */}
                {d.explainability?.hire_confidence && (
                  <span className={`text-xs px-2 py-0.5 rounded-full border font-mono
                    ${CONFIDENCE_CONFIG[d.explainability.hire_confidence]?.cls || ""}`}>
                    {d.explainability.hire_confidence}
                  </span>
                )}
              </div>
              <div className="text-sm text-gray-500 mt-0.5">
                {d.title} · {d.company}
              </div>
              <div className="text-xs text-gray-400 mt-0.5">
                {d.location} · {Number(d.years).toFixed(1)} yrs exp
              </div>
            </div>
          </div>

          {/* Score + chevron */}
          <div className="flex items-center gap-3 shrink-0">
            <div className="text-right">
              <div className="text-2xl font-bold" style={{ color: scoreColor }}>
                {(d.score * 100).toFixed(1)}
              </div>
              <div className="text-xs text-gray-400">/100</div>
            </div>
            {expanded
              ? <ChevronUp   size={16} className="text-gray-400" />
              : <ChevronDown size={16} className="text-gray-400" />}
          </div>
        </div>

        {/* Score bar */}
        <div className="h-1.5 bg-gray-100 rounded-full overflow-hidden mt-3">
          <div
            className="h-full rounded-full transition-all duration-700"
            style={{ width: `${d.score * 100}%`, background: scoreColor }}
          />
        </div>

        {/* Skill tags */}
        {d.skills.length > 0 && (
          <div className="flex flex-wrap gap-1.5 mt-3">
            {d.skills.slice(0, 5).map((s) => (
              <span
                key={s}
                className="text-xs bg-indigo-50 text-indigo-700 px-2 py-0.5 rounded-md font-mono"
              >
                {s}
              </span>
            ))}
            {d.skills.length > 5 && (
              <span className="text-xs text-gray-400 px-1">
                +{d.skills.length - 5} more
              </span>
            )}
          </div>
        )}
      </div>

      {/* ── Expanded detail ───────────────────────────────────── */}
      {expanded && (
        <div className="border-t border-gray-100 px-5 pb-5 pt-4 space-y-4">
          {/* AI reasoning */}
          {d.justification && (
            <div className="bg-indigo-50 border-l-4 border-indigo-400 rounded-r-lg p-3">
              <div className="text-xs font-mono text-indigo-500 uppercase tracking-wider mb-1.5 flex items-center gap-1">
                <Brain size={10} /> Recruiter Reasoning
              </div>
              <p className="text-sm text-gray-700 leading-relaxed">
                {d.justification}
              </p>
            </div>
          )}

          {/* Deterministic explainability audit card */}
          <ExplainabilityPanel ex={d.explainability} />

          <ScoreBreakdown scores={d.scores} />
          <PlatformSignals d={d} />
          <AssessmentScores assessments={d.assessments} />
          <StrengthsGaps strengths={d.keyStrengths} gaps={d.keyGaps} />
        </div>
      )}
    </div>
  );
}
