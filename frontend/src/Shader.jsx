import { useEffect, useRef } from 'react'

// Ambient WebGL background, ported verbatim from the Stitch design
// (ANIMATION_1): two drifting orbs — violet #7C3AED and blue #3B82F6 — over
// base #0A0F1E, plus a faint dot grid.
//
// I argued against WebGL earlier and this is the exception, for three reasons:
// it is ~60 lines with no dependency, it degrades to a plain background when
// getContext fails rather than breaking the page, and it is the design's own
// shader rather than something invented. It also stops on
// prefers-reduced-motion.
const FRAG = `precision highp float;
varying vec2 v_texCoord;
uniform float u_time;

void main() {
  vec2 uv = v_texCoord;
  vec3 color = vec3(0.039, 0.059, 0.118);           // #0A0F1E

  vec2 o1 = vec2(0.3 + 0.1 * sin(u_time * 0.10), 0.7 + 0.1 * cos(u_time * 0.15));
  color += (1.0 - smoothstep(0.0, 0.8, distance(uv, o1))) * vec3(0.486, 0.227, 0.929) * 0.15;

  vec2 o2 = vec2(0.7 + 0.1 * cos(u_time * 0.12), 0.3 + 0.1 * sin(u_time * 0.08));
  color += (1.0 - smoothstep(0.0, 0.7, distance(uv, o2))) * vec3(0.231, 0.510, 0.965) * 0.12;

  vec2 g = fract(uv * 40.0) - 0.5;
  color += smoothstep(0.1, 0.05, length(g)) * 0.04;

  gl_FragColor = vec4(color, 1.0);
}`

const VERT = `attribute vec2 a_position;
varying vec2 v_texCoord;
void main() {
  v_texCoord = a_position * 0.5 + 0.5;
  gl_Position = vec4(a_position, 0.0, 1.0);
}`

export default function Shader() {
  const ref = useRef(null)

  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl')
    if (!gl) return                    // no WebGL: the CSS background stands in

    const size = () => {
      const w = canvas.clientWidth || 1280
      const h = canvas.clientHeight || 720
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h }
    }
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(size) : null
    ro?.observe(canvas)
    size()

    const compile = (type, src) => {
      const s = gl.createShader(type)
      gl.shaderSource(s, src); gl.compileShader(s)
      return s
    }
    const prog = gl.createProgram()
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VERT))
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FRAG))
    gl.linkProgram(prog); gl.useProgram(prog)

    const buf = gl.createBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER, buf)
    gl.bufferData(gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW)
    const pos = gl.getAttribLocation(prog, 'a_position')
    gl.enableVertexAttribArray(pos)
    gl.vertexAttribPointer(pos, 2, gl.FLOAT, false, 0, 0)
    const uTime = gl.getUniformLocation(prog, 'u_time')

    const still = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    let raf
    const draw = (t) => {
      gl.viewport(0, 0, canvas.width, canvas.height)
      gl.uniform1f(uTime, still ? 0 : t * 0.001)
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
      if (!still) raf = requestAnimationFrame(draw)
    }
    draw(0)

    return () => { cancelAnimationFrame(raf); ro?.disconnect() }
  }, [])

  return <canvas ref={ref} className="shader" aria-hidden="true" />
}

export function ShieldLogo({ size = 28 }) {
  // The Stitch shield mark, inlined so it needs no network request.
  return (
    <svg width={size} height={size} viewBox="0 0 400 400" fill="none"
         xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <defs>
        <linearGradient id="shield_grad" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#7C3AED" />
          <stop offset="100%" stopColor="#3B82F6" />
        </linearGradient>
      </defs>
      <path d="M200 40C140 40 100 80 80 140C80 260 200 360 200 360C200 360 320 260 320 140C300 80 260 40 200 40Z"
            fill="url(#shield_grad)" />
      <circle cx="200" cy="180" r="60" stroke="white" strokeWidth="20" fill="none" opacity="0.9" />
      <line x1="245" y1="225" x2="280" y2="260" stroke="white" strokeWidth="20"
            strokeLinecap="round" opacity="0.9" />
    </svg>
  )
}
