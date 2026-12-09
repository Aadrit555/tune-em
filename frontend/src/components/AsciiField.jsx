import { useEffect, useRef } from 'react'

const RAMP = ' .:-=+*#%@'
const CW = 7.2, CH = 12

// Dense ASCII softmax terrain. Four moving peaks, the right one dominant.
export default function AsciiField() {
  const ref = useRef(null)
  useEffect(() => {
    const c = ref.current, x = c.getContext('2d')
    const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches
    let raf, last = 0
    const size = () => {
      const d = devicePixelRatio || 1
      c.width = innerWidth * d; c.height = innerHeight * d
      x.setTransform(d, 0, 0, d, 0, 0)
    }
    const draw = (ms) => {
      const t = ms / 1000, W = innerWidth, H = innerHeight
      const cols = Math.ceil(W / CW), rows = Math.ceil(H / CH)
      const P = [
        [0.74 + 0.04 * Math.sin(t / 3), 0.5 + 0.04 * Math.cos(t / 4), 1, 190, 170],
        [0.18 + 0.02 * Math.sin(t / 5), 0.62 + 0.03 * Math.cos(t / 3), 0.42, 150, 130],
        [0.42 + 0.03 * Math.cos(t / 4), 0.28 + 0.03 * Math.sin(t / 5), 0.34, 140, 120],
        [0.5 + 0.02 * Math.sin(t / 6), 0.8 + 0.02 * Math.cos(t / 4), 0.3, 160, 110],
      ]
      x.clearRect(0, 0, W, H)
      x.font = "12px 'JetBrains Mono', monospace"
      x.fillStyle = '#232323'; x.textBaseline = 'top'
      for (let r = 0; r < rows; r++) {
        let s = ''
        const y = r * CH
        for (let q = 0; q < cols; q++) {
          const px = q * CW
          let f = 0.06 * Math.sin(px / 38 + y / 55 + t / 6) + 0.05 * Math.sin(y / 21 - px / 90)
          for (const [cx, cy, h, sx, sy] of P) f += h * Math.exp(-(((px - cx * W) / sx) ** 2 + ((y - cy * H) / sy) ** 2))
          f = Math.max(0, Math.min(0.999, f))
          s += RAMP[(f * RAMP.length) | 0]
        }
        x.fillText(s, 0, y)
      }
    }
    const loop = (ms) => {
      if (ms - last > 90 && !document.hidden) { last = ms; draw(ms) }
      raf = requestAnimationFrame(loop)
    }
    const onResize = () => { size(); draw(performance.now()) }
    size(); draw(0)
    if (!reduce) raf = requestAnimationFrame(loop)
    addEventListener('resize', onResize)
    return () => {
      cancelAnimationFrame(raf)
      removeEventListener('resize', onResize)
    }
  }, [])
  return <canvas ref={ref} className="ascii" aria-hidden="true" />
}
