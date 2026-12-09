import { useEffect, useState } from 'react'

export default function CountUp({ to, dur = 900, dec = 4 }) {
  const [v, setV] = useState(0)
  useEffect(() => {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { setV(to); return }
    let r, s
    const f = (t) => { s ??= t; const k = Math.min(1, (t - s) / dur); setV(to * (1 - (1 - k) ** 3)); if (k < 1) r = requestAnimationFrame(f) }
    r = requestAnimationFrame(f)
    return () => cancelAnimationFrame(r)
  }, [to, dur])
  return <>{(v ?? 0).toFixed(dec)}</>
}
