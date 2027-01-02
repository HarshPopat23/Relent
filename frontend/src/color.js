/** Colors in the player. The tables come from core/color.py, and the finished video uses the same ones.
 * So the player and the finished video show the same picture. */
import { useEffect, useState } from 'react';
import { getJson, postJson } from './api.js';
import { tableAt } from './colorMath.js';

const ACTIVE = new Set(['waiting', 'running', 'cancelling']);

/** True when a piece of this edit has a color look. */
export const hasColor = (timeline) => Boolean(timeline?.clips?.some((clip) => ('color' in clip ? clip.color : timeline.color)));

/** Ask until the server has read the pictures. here: () => false stops it. onJob gets every state of the job. */
export async function askColors(id, path, body, here, onJob = () => {}) {
  for (let turn = 0; turn < 3; turn += 1) {
    const answer = await postJson(`/api/projects/${encodeURIComponent(id)}/${path}`, body);
    if (!here() || !answer.job_id) return answer;
    let job;
    do {
      await new Promise((resolve) => { setTimeout(resolve, 500); });
      if (!here()) return null;
      job = await getJson(`/api/jobs/${encodeURIComponent(answer.job_id)}`);
      if (!here()) return null;
      onJob(job);
    } while (ACTIVE.has(job.status));
    if (job.status === 'failed') throw new Error(job.error || 'Relent could not read the colors.');
  }
  return null;
}

/** The tables of this edit, or null until the server has them. */
export function useColorPlan(result) {
  const id = result?.id;
  const revision = result?.revision;
  const needed = Boolean(id && hasColor(result.timeline));
  const [found, setFound] = useState(null);
  useEffect(() => {
    if (!needed) return undefined;
    let stopped = false;
    const timer = setTimeout(() => {
      askColors(id, 'color-plan', {}, () => !stopped)
        .then((answer) => { if (!stopped && answer?.plan) setFound({ id, revision, plan: answer.plan }); })
        // Without a plan the player shows the picture as it was. The finished video tells what is wrong.
        .catch(() => {});
    }, 200);
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [id, revision, needed]);
  // While a new plan is made, the old one stays. Otherwise the picture would flash at every change.
  return needed && found?.id === id ? { ...found.plan, ready: found.revision === revision } : null;
}

const SHAPE = `#version 300 es
in vec2 spot; out vec2 at;
void main() { at = vec2(spot.x, 1.0 - spot.y); gl_Position = vec4(spot * 2.0 - 1.0, 0.0, 1.0); }`;
// The same way between the points of the table as "tetrahedral" in FFmpeg.
const PAINT = `#version 300 es
precision highp float; precision highp sampler3D;
uniform sampler2D picture; uniform sampler3D colors; uniform float last; uniform bool plain; in vec2 at; out vec4 result;
vec3 point(ivec3 place) { return texelFetch(colors, place, 0).rgb; }
void main() {
  vec3 seen = clamp(texture(picture, at).rgb, 0.0, 1.0);
  if (plain) { result = vec4(seen, 1.0); return; }
  vec3 spot = seen * last;
  ivec3 low = ivec3(min(floor(spot), last - 1.0)); vec3 d = spot - vec3(low);
  vec3 a = point(low), b = point(low + 1), one, two; vec3 e;
  ivec3 x = ivec3(1, 0, 0), y = ivec3(0, 1, 0), z = ivec3(0, 0, 1), first, second;
  if (d.r >= d.g) {
    if (d.g >= d.b) { first = x; second = x + y; e = d.rgb; }
    else if (d.r >= d.b) { first = x; second = x + z; e = d.rbg; }
    else { first = z; second = z + x; e = d.brg; }
  } else if (d.b > d.g) { first = z; second = z + y; e = d.bgr; }
  else if (d.b > d.r) { first = y; second = y + z; e = d.gbr; }
  else { first = y; second = y + x; e = d.grb; }
  one = point(low + first); two = point(low + second);
  result = vec4((1.0 - e.x) * a + (e.x - e.y) * one + (e.y - e.z) * two + e.z * b, 1.0);
}`;

/** Draws a video with a table on a canvas. null when this browser cannot do it. */
export function makePainter(canvas) {
  const gl = canvas.getContext('webgl2', { alpha: true, antialias: false, premultipliedAlpha: true });
  if (!gl) return null;
  const program = gl.createProgram();
  for (const [kind, text] of [[gl.VERTEX_SHADER, SHAPE], [gl.FRAGMENT_SHADER, PAINT]]) {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader, text);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.bindAttribLocation(program, 0, 'spot');
  gl.vertexAttribPointer(gl.getAttribLocation(program, 'spot'), 2, gl.FLOAT, false, 0, 0);
  gl.uniform1i(gl.getUniformLocation(program, 'picture'), 0);
  gl.uniform1i(gl.getUniformLocation(program, 'colors'), 1);
  const last = gl.getUniformLocation(program, 'last');
  const plain = gl.getUniformLocation(program, 'plain');
  const smooth = (target, way) => {
    gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, way);
    gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, way);
    gl.texParameteri(target, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(target, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  };
  const picture = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, picture);
  smooth(gl.TEXTURE_2D, gl.LINEAR);
  let tables = [];
  return {
    /** tables: the text of each table, points: along each side. */
    load(texts, points) {
      tables.forEach((table) => gl.deleteTexture(table));
      gl.activeTexture(gl.TEXTURE1);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.uniform1f(last, points - 1);
      tables = texts.map((text) => {
        const table = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_3D, table);
        smooth(gl.TEXTURE_3D, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
        const values = Uint8Array.from(atob(text), (letter) => letter.charCodeAt(0));
        gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGB8, points, points, points, 0, gl.RGB, gl.UNSIGNED_BYTE, values);
        return table;
      });
    },
    /** number: which table. null shows the picture as it is. */
    paint(video, number) {
      // While the video jumps to the next piece the last picture stays. So a piece without color is
      // painted too: through an empty canvas the next piece would be seen for a moment without its color.
      if (video.readyState < 2 || !video.videoWidth) return;
      const table = tables[number];
      gl.uniform1i(plain, table ? 0 : 1);
      const part = Math.min(1, 1920 / Math.max(video.videoWidth, video.videoHeight));
      const [width, height] = [Math.round(video.videoWidth * part), Math.round(video.videoHeight * part)];
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      gl.viewport(0, 0, width, height);
      gl.activeTexture(gl.TEXTURE0);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
      gl.activeTexture(gl.TEXTURE1);
      if (table) gl.bindTexture(gl.TEXTURE_3D, table);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    },
  };
}

export { tableAt };
