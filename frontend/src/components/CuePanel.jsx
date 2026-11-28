// "Why" panel: the cues behind a reveal, strongest first.
const TIER = { A: 'Moving source', B: 'Map feature', C: 'Check' }

export default function CuePanel({ round, compact = false }) {
  if (!round) return <p className="muted">No reveal yet. The first one arrives when a plane passes or the timer fires.</p>
  if (round.status !== 'done') return <p className="muted">Reveal {round.index}: {round.status}…</p>
  const cues = round.cues || []
  const used = cues.filter((c) => c.spatial && c.strength > 0.02)
  const info = cues.filter((c) => !(c.spatial && c.strength > 0.02) && c.confidence > 0.05)
  return (
    <div className="cues">
      <div className="cue-head">
        <b>Reveal {round.index}</b> · {round.reason === 'plane' ? '✈ plane-triggered' : round.reason}
        {round.radius50_m != null && <> · 50% within <b>{Math.round(round.radius50_m)} m</b></>}
      </div>
      {round.hotspots && round.hotspots.length > 1 && (
        <p className="small hotspots">Most likely spots: {round.hotspots.map((h, i) => (
          <span key={i} className="hs">#{i + 1} {Math.round(h.share * 100)}%</span>))}</p>
      )}
      {used.length === 0 && <p className="muted">No location cues found in this clip: the cloud only spread.</p>}
      {used.map((c) => (
        <div key={c.key} className="cue">
          <div className="cue-top">
            <span className={`tier tier-${c.tier}`}>{c.tier}</span>
            <span className="cue-label">{c.label}</span>
            <span className="bar"><span style={{ width: `${Math.round(c.strength * 100)}%` }} /></span>
          </div>
          {!compact && <div className="cue-expl">{c.explanation}</div>}
        </div>
      ))}
      {!compact && info.length > 0 && (
        <details className="info">
          <summary>{info.length} other observation(s)</summary>
          {info.map((c) => (
            <div key={c.key} className="cue-expl"><b>{TIER[c.tier]}:</b> {c.label}: {c.explanation}</div>
          ))}
        </details>
      )}
    </div>
  )
}
