const STAGES = ['prompt + candidates', 'forward pass, logits', 'softmax over candidate set', 'L1 permute + ensemble', 'L2 calibrate', 'abstain gate']

// Looping illustration of the decide() pipeline described in the repo README. Values are illustrative unless noted.
export default function Pipeline() {
  return (
    <div className="col up" style={{ gap: 24 }}>
      <p className="mut sm" style={{ margin: 0 }}>
        L0: single readout pass · L1: multiple prompt/permutation passes · L2: fitted post-hoc calibrator when loaded.
        All charts below are illustrative visualizations (non-live).
      </p>
      <div className="stages">
        {STAGES.map((s, i) => (
          <div key={s} className="st m" style={{ animationDelay: `${i * 2}s` }}><b>0{i + 1}</b>{s}</div>
        ))}
      </div>
      <div className="grid2">
        <div className="card col">
          <h3>Layer trajectory (illustrative)</h3><p className="mut sm">Illustrative confidence curve across 32 layers (non-live).</p>
          <svg viewBox="0 0 520 130" width="100%" height="130" role="img" aria-label="Confidence rising across 32 transformer layers">
            <line x1="0" y1="20" x2="520" y2="20" stroke="#555" strokeDasharray="4 4" />
            <polyline className="draw" fill="none" stroke="#fff" strokeWidth="2" points="0,118 100,114 190,108 260,98 330,70 370,38 420,24 520,20" />
            <line x1="350" y1="0" x2="350" y2="130" stroke="#333" />
          </svg>
        </div>
        <div className="card col">
          <h3>L1 option-order debiasing (illustrative)</h3><p className="mut sm">Illustrative multi-pass permutation pooling (non-live).</p>
          {[['perm 1', 0.88], ['perm 2', 0.97], ['perm 3', 0.92], ['pooled', 0.92]].map(([l, v], i) => (
            <div key={l} className="mini m" style={{ color: i === 3 ? '#fff' : '#888' }}>
              <span>{l}</span><div className="track"><i className="gr" style={{ width: `${v * 100}%`, animationDelay: `${i * 0.5}s` }} /></div><span>{v.toFixed(2)}</span>
            </div>
          ))}
        </div>
        <div className="card col">
          <h3>L2 calibration (illustrative)</h3><p className="mut sm">Illustrative reliability curve. Repo mock benchmark: ECE 0.4112 to 0.2604 (not real-model performance).</p>
          <svg viewBox="0 0 520 130" width="100%" height="130" role="img" aria-label="Raw reliability curve versus calibrated curve">
            <line x1="40" y1="120" x2="160" y2="10" stroke="#333" />
            <polyline className="raw" fill="none" stroke="#888" strokeDasharray="4 4" strokeWidth="2" points="40,120 70,112 100,95 130,60 160,20" />
            <polyline className="cal" fill="none" stroke="#fff" strokeWidth="2" points="40,120 70,100 100,70 130,40 160,12" />
            <text x="190" y="50" fill="#888" fontSize="12" fontFamily="JetBrains Mono">dashed raw</text>
            <text x="190" y="72" fill="#fff" fontSize="12" fontFamily="JetBrains Mono">solid calibrated</text>
          </svg>
        </div>
        <div className="card col">
          <h3>Abstain gate</h3><p className="mut sm">min_confidence 0.85. Below the line, abstention is a valid output.</p>
          {[['confident', 0.94, 'ANS', '#fff'], ['ambiguous', 0.61, 'ABS', '#888']].map(([l, v, tag, col], i) => (
            <div key={l} className="mini m" style={{ color: col }}>
              <span>{l}</span>
              <div className="track" style={{ position: 'relative' }}>
                <i className="gr" style={{ width: `${v * 100}%`, background: col, animationDelay: `${i * 0.5}s` }} />
                <span className="thr" />
              </div>
              <span className="ok">{tag}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
