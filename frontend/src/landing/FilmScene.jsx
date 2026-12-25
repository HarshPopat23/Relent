import { useEffect, useMemo, useRef } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { CanvasTexture, SRGBColorSpace, Vector3 } from 'three';
import { FRAME_COUNT, framePose, ramp } from './story';

const TINTS = ['#2F6B73', '#8A5A3C', '#3D4F7C', '#6E7F3A', '#7A3F52', '#4A5560'];

function canvasTexture(width, height, draw) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  draw(canvas.getContext('2d'), width, height);
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

/** One film frame: sprocket holes, edge number and a simple speaker shot. */
function drawFrame(ctx, w, h, index) {
  ctx.fillStyle = '#15181B';
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = '#EDF1F2';
  for (let i = 0; i < 5; i += 1) {
    for (const y of [10, h - 26]) {
      ctx.beginPath();
      ctx.roundRect(14 + i * 50, y, 24, 16, 4);
      ctx.fill();
    }
  }
  const top = 38;
  const tall = h - 76;
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(8, top, w - 16, tall, 5);
  ctx.clip();
  const light = ctx.createLinearGradient(0, top, w, top + tall);
  light.addColorStop(0, '#F3E6CF');
  light.addColorStop(1, TINTS[index % TINTS.length]);
  ctx.fillStyle = light;
  ctx.fillRect(0, top, w, tall);
  const cx = w * (0.36 + (index % 3) * 0.14);
  const size = 24 + (index % 4) * 7;
  ctx.fillStyle = 'rgba(21, 24, 27, 0.86)';
  ctx.beginPath();
  ctx.arc(cx, top + tall * 0.44, size, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.ellipse(cx, top + tall + size * 0.5, size * 2.1, size * 2.1, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

/** The red grease-pencil ring an editor draws round a frame to keep. */
function drawMark(ctx, w, h) {
  ctx.strokeStyle = '#E23B1E';
  ctx.lineWidth = 11;
  ctx.lineCap = 'round';
  ctx.beginPath();
  for (let i = 0; i <= 70; i += 1) {
    const a = -0.6 + (i / 70) * Math.PI * 2.16;
    const r = 1 + Math.sin(a * 2.3) * 0.03 + i * 0.0009;
    ctx.lineTo(w / 2 + Math.cos(a) * w * 0.43 * r, h / 2 + Math.sin(a) * h * 0.42 * r);
  }
  ctx.stroke();
}

function Frames({ progress }) {
  const groups = useRef([]);
  const current = useRef(progress.current);
  const { size, camera, invalidate } = useThree();
  const point = useMemo(() => new Vector3(), []);
  const pictures = useMemo(
    () => Array.from({ length: 12 }, (_, i) => canvasTexture(256, 236, (c, w, h) => drawFrame(c, w, h, i))),
    [],
  );
  const mark = useMemo(() => canvasTexture(256, 256, drawMark), []);
  useEffect(
    () => () => {
      pictures.forEach((texture) => texture.dispose());
      mark.dispose();
    },
    [pictures, mark],
  );
  useEffect(() => {
    const wake = () => invalidate();
    window.addEventListener('scroll', wake, { passive: true });
    return () => window.removeEventListener('scroll', wake);
  }, [invalidate]);

  // On wide screens the text is on the left, so the film sits on the right.
  const wide = size.width > 860;
  const base = wide ? { x: 2.05, y: 0, scale: 1 } : { x: 0, y: 1.35, scale: 0.6 };

  useFrame(() => {
    const gap = progress.current - current.current;
    current.current += gap * 0.14;
    if (Math.abs(gap) > 0.0005) invalidate();
    groups.current.forEach((group, index) => {
      if (!group) return;
      const pose = framePose(index, current.current);
      group.position.set(pose.x, pose.y, pose.z);
      group.rotation.set(0, pose.ry, pose.rz);
      group.scale.setScalar(pose.scale);
      // Fade frames before they reach the text column, so the words stay readable.
      const across = group.getWorldPosition(point).project(camera).x;
      const clear = wide ? ramp(across, -0.02, 0.16) : 1;
      group.visible = pose.opacity * clear > 0.02;
      group.children[0].material.opacity = pose.opacity * clear;
      group.children[1].material.opacity = pose.mark * clear;
      group.children[1].visible = pose.mark * clear > 0.02;
    });
  });

  return (
    <group position={[base.x, base.y, 0]} scale={base.scale} rotation={[-0.16, wide ? -0.34 : -0.12, 0]}>
      {Array.from({ length: FRAME_COUNT }, (_, index) => (
        <group key={index} ref={(node) => { groups.current[index] = node; }}>
          <mesh>
            <planeGeometry args={[1, 0.92]} />
            <meshBasicMaterial map={pictures[index % pictures.length]} transparent side={2} />
          </mesh>
          <mesh position={[0, 0, 0.03]}>
            <planeGeometry args={[1.32, 1.24]} />
            <meshBasicMaterial map={mark} transparent depthWrite={false} />
          </mesh>
        </group>
      ))}
    </group>
  );
}

export default function FilmScene({ progress, onReady }) {
  return (
    <Canvas
      frameloop="demand"
      dpr={[1, 1.75]}
      camera={{ position: [0, 0, 7], fov: 42 }}
      gl={{ antialias: true, alpha: true, powerPreference: 'low-power' }}
      onCreated={onReady}
    >
      <Frames progress={progress} />
    </Canvas>
  );
}
