import { useEffect, useState } from 'react'

const G = '@#%*+=-:.01'

export default function Scramble({ text }) {
  const [s, setS] = useState(text)
  useEffect(() => {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { setS(text); return }
    let i = 0
    const id = setInterval(() => {
      i++
      setS(text.split('').map((ch, k) => (k < i || ch === ' ' ? ch : G[(Math.random() * G.length) | 0])).join(''))
      if (i > text.length) clearInterval(id)
    }, 35)
    return () => clearInterval(id)
  }, [text])
  return (<><span className="sr">{text}</span><span aria-hidden="true">{s}</span></>)
}
