'use client';

import { useState, useRef, useEffect, useMemo, useCallback } from 'react';
import type { PoseLandmarker, NormalizedLandmark } from '@mediapipe/tasks-vision';

// ─── Design tokens ────────────────────────────────────────────────────────────
const C = {
  pink:    '#ff00c8',
  blue:    '#2273c2',
  lime:    '#bddc28',
  ink:     '#1e1e1e',
  muted:   '#8c8b9b',
  subtle:  '#9b988b',
  bg:      '#f7f7f7',
  sidebar: '#eaeaec',
  white:   '#ffffff',
  border:  'rgba(141,139,155,0.35)',
  border2: 'rgba(155,152,139,0.35)',
} as const;

// ─── Exercise definitions ─────────────────────────────────────────────────────
const EXERCISES = [
  {
    id: 1, name: 'Arm Abduction',
    description: 'Sideway raising of the straight right arm.',
    image: '/Exercise1.jpeg',
    features: [
      { name: 'Shoulder Abduction', color: C.pink, joints: ['rightShoulder'] },
      { name: 'Elbow Flex',         color: C.blue, joints: ['rightElbow'] },
    ],
  },
  {
    id: 2, name: 'Arm VW',
    description: 'Transition between V-shape and W-shape arm positions.',
    image: '/Exercise2.jpeg',
    features: [
      { name: 'Shoulder Elevation', color: C.pink, joints: ['leftShoulder', 'rightShoulder'] },
      { name: 'Left Elbow Flex',    color: C.blue, joints: ['leftElbow'] },
      { name: 'Right Elbow Flex',   color: C.lime, joints: ['rightElbow'] },
    ],
  },
  {
    id: 3, name: 'Push-ups',
    description: 'Table-supported push-ups.',
    image: '/Exercise3.jpeg',
    features: [
      { name: 'Left Elbow Flex',  color: C.pink, joints: ['leftElbow'] },
      { name: 'Right Elbow Flex', color: C.blue, joints: ['rightElbow'] },
      { name: 'Trunk Angle',      color: C.lime, joints: ['torso'] },
    ],
  },
  {
    id: 4, name: 'Leg Abduction',
    description: 'Sideway raising of the straightened leg.',
    image: '/Exercise4.jpeg',
    features: [
      { name: 'Hip Abduction', color: C.pink, joints: ['leftHip'] },
      { name: 'Knee Flex',     color: C.blue, joints: ['leftKnee'] },
    ],
  },
  {
    id: 5, name: 'Leg Lunge',
    description: 'Forward lunge with the back knee lowered, maintaining proper form.',
    image: '/Exercise5.jpeg',
    features: [
      { name: 'Front Knee Flex', color: C.pink, joints: ['rightKnee'] },
      { name: 'Back Hip Ext',    color: C.blue, joints: ['leftHip'] },
    ],
  },
  {
    id: 6, name: 'Squats',
    description: 'Standard squats focusing on form, such as a straight back and lowered hips.',
    image: '/Exercise6.jpeg',
    features: [
      { name: 'Knee Flex',  color: C.pink, joints: ['leftKnee', 'rightKnee'] },
      { name: 'Trunk Lean', color: C.blue, joints: ['torso'] },
    ],
  },
] as const;

type Exercise = (typeof EXERCISES)[number];

// ─── MediaPipe landmark index mapping ────────────────────────────────────────
// null = derived (computed from other landmarks)
const MP_INDEX: Record<string, number | null> = {
  nose:          0,
  leftShoulder:  11, rightShoulder: 12,
  leftElbow:     13, rightElbow:    14,
  leftWrist:     15, rightWrist:    16,
  leftHip:       23, rightHip:      24,
  leftKnee:      25, rightKnee:     26,
  leftAnkle:     27, rightAnkle:    28,
  torso:         null,  // average of shoulders + hips
};

// MediaPipe connections to draw as the skeleton
const SKELETON_CONNECTIONS: [number, number][] = [
  [11, 12],              // shoulders
  [11, 13], [13, 15],   // left arm
  [12, 14], [14, 16],   // right arm
  [11, 23], [12, 24],   // torso sides
  [23, 24],              // hips
  [23, 25], [25, 27],   // left leg
  [24, 26], [26, 28],   // right leg
];

const SKELETON_JOINT_INDICES = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

// ─── Static fallback positions (normalized 0–1) shown when no pose is detected
// Used in idle state and while MediaPipe is loading.
const STATIC_NORM: Record<string, [number, number]> = {
  head:          [0.498, 0.133],
  leftShoulder:  [0.390, 0.272], rightShoulder: [0.606, 0.272],
  leftElbow:     [0.309, 0.439], rightElbow:    [0.687, 0.439],
  leftWrist:     [0.243, 0.598], rightWrist:    [0.753, 0.598],
  leftHip:       [0.444, 0.647], rightHip:      [0.552, 0.647],
  leftKnee:      [0.429, 0.795], rightKnee:     [0.567, 0.795],
  leftAnkle:     [0.427, 0.921], rightAnkle:    [0.569, 0.921],
  torso:         [0.498, 0.472],
};
const STATIC_CONNECTIONS: [string, string][] = [
  ['head', 'leftShoulder'], ['head', 'rightShoulder'],
  ['leftShoulder', 'rightShoulder'],
  ['leftShoulder', 'leftElbow'],   ['leftElbow', 'leftWrist'],
  ['rightShoulder', 'rightElbow'], ['rightElbow', 'rightWrist'],
  ['leftShoulder', 'leftHip'],     ['rightShoulder', 'rightHip'],
  ['leftHip', 'rightHip'],
  ['leftHip', 'leftKnee'],   ['leftKnee', 'leftAnkle'],
  ['rightHip', 'rightKnee'], ['rightKnee', 'rightAnkle'],
];

// ─── Helpers ─────────────────────────────────────────────────────────────────
const DOTS_PER_JOINT = 18;

function prand(seed: number): number {
  const x = Math.sin(seed + 1) * 73856;
  return x - Math.floor(x);
}

// MediaPipe returns image-space x (0=left of camera). Since the video is CSS-mirrored
// (scaleX(-1)) we flip x so the skeleton aligns with what the user sees.
function mpToCanvas(lm: NormalizedLandmark, w: number, h: number): [number, number] {
  return [(1 - lm.x) * w, lm.y * h];
}

function getJointCanvas(
  lms: NormalizedLandmark[],
  joint: string,
  w: number, h: number,
): [number, number] {
  const idx = MP_INDEX[joint];
  if (idx === null) {
    // torso = centroid of shoulders + hips
    const ax = (lms[11].x + lms[12].x + lms[23].x + lms[24].x) / 4;
    const ay = (lms[11].y + lms[12].y + lms[23].y + lms[24].y) / 4;
    return [(1 - ax) * w, ay * h];
  }
  if (idx === undefined || idx >= lms.length) return [w / 2, h / 2];
  return mpToCanvas(lms[idx], w, h);
}

function getStaticCanvas(joint: string, w: number, h: number): [number, number] {
  const [nx, ny] = STATIC_NORM[joint] ?? [0.5, 0.5];
  return [nx * w, ny * h];
}

// ─── Canvas drawing functions ─────────────────────────────────────────────────

function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  lms: NormalizedLandmark[],
  w: number, h: number,
  mode: 'silhouette' | 'webcam',
) {
  if (mode === 'silhouette') {
    ctx.filter = 'blur(5px)';
    ctx.strokeStyle = 'rgba(30,30,30,0.13)';
    ctx.lineWidth = 22;
    ctx.lineCap = 'round';
    ctx.fillStyle = 'rgba(30,30,30,0.13)';
  } else {
    ctx.filter = 'none';
    ctx.strokeStyle = 'rgba(255,255,255,0.55)';
    ctx.lineWidth = 2.5;
    ctx.lineCap = 'round';
    ctx.fillStyle = 'rgba(255,255,255,0.70)';
  }

  // Connections
  for (const [a, b] of SKELETON_CONNECTIONS) {
    if (a >= lms.length || b >= lms.length) continue;
    const [ax, ay] = mpToCanvas(lms[a], w, h);
    const [bx, by] = mpToCanvas(lms[b], w, h);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
  }

  // Joint dots
  const jointR = mode === 'silhouette' ? 14 : 4;
  for (const idx of SKELETON_JOINT_INDICES) {
    if (idx >= lms.length) continue;
    const [x, y] = mpToCanvas(lms[idx], w, h);
    ctx.beginPath();
    ctx.arc(x, y, jointR, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.filter = 'none';
}

function drawStaticSkeleton(
  ctx: CanvasRenderingContext2D,
  w: number, h: number,
) {
  ctx.filter = 'blur(5px)';
  ctx.strokeStyle = 'rgba(30,30,30,0.08)';
  ctx.lineWidth = 22;
  ctx.lineCap = 'round';
  ctx.fillStyle = 'rgba(30,30,30,0.08)';

  for (const [a, b] of STATIC_CONNECTIONS) {
    const [ax, ay] = getStaticCanvas(a, w, h);
    const [bx, by] = getStaticCanvas(b, w, h);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
  }
  for (const joint of Object.keys(STATIC_NORM)) {
    const [x, y] = getStaticCanvas(joint, w, h);
    ctx.beginPath();
    ctx.arc(x, y, 14, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.filter = 'none';
}

function drawFeatureDots(
  ctx: CanvasRenderingContext2D,
  exercise: Exercise,
  lms: NormalizedLandmark[] | null,
  weights: Record<string, number>,
  t: number,
  w: number, h: number,
  isRunning: boolean,
) {
  exercise.features.forEach(feat => {
    const weight = weights[feat.color] ?? 0.4;
    const spread = isRunning ? 6 + weight * 30 : 10;
    const speedMult = isRunning ? 1 + weight * 1.4 : 0.2;

    feat.joints.forEach(joint => {
      const [jx, jy] = lms
        ? getJointCanvas(lms, joint, w, h)
        : getStaticCanvas(joint, w, h);

      const seed0 = feat.color.charCodeAt(1) * 13 + feat.color.charCodeAt(4) * 7;

      for (let i = 0; i < DOTS_PER_JOINT; i++) {
        const seed = seed0 + i * 31;
        const freqX = (2.0 + prand(seed)     * 3.5) * speedMult;
        const freqY = (1.8 + prand(seed + 1) * 3.0) * speedMult;
        const phX   = prand(seed + 3) * Math.PI * 2;
        const phY   = prand(seed + 7) * Math.PI * 2;
        const ang   = prand(seed + 11) * Math.PI * 2;
        const r0    = 0.3 + prand(seed + 2) * 0.7;

        const x = jx + Math.cos(ang + t * freqX + phX) * spread * r0;
        const y = jy + Math.sin(ang + t * freqY + phY) * spread * r0;

        ctx.globalAlpha = isRunning ? 0.32 + weight * 0.65 : 0.18;
        ctx.fillStyle = feat.color;
        ctx.beginPath();
        ctx.arc(x, y, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  });
  ctx.globalAlpha = 1;
}

// ─── Progress sparkline ───────────────────────────────────────────────────────
function ProgressSparkline({ repLog }: { repLog: readonly boolean[] }) {
  const W = 221, H = 90;
  if (repLog.length === 0) {
    return (
      <div style={{ height: H, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
        <span style={{ fontSize: 12, color: C.muted }}>Complete reps to see progress</span>
      </div>
    );
  }
  const scores = repLog.map((ok, i) => {
    const base = ok ? 0.6 + (i / repLog.length) * 0.3 : 0.1 + prand(i) * 0.35;
    return {
      pink: Math.min(1, base + prand(i * 3)     * 0.2 - 0.05),
      blue: Math.min(1, base + prand(i * 3 + 1) * 0.18),
      lime: Math.min(1, base + prand(i * 3 + 2) * 0.15 + 0.05),
    };
  });
  const pathD = (vals: number[]) =>
    vals.map((v, i) => {
      const x = (i / Math.max(vals.length - 1, 1)) * (W - 20) + 10;
      const y = H - 8 - Math.max(0, Math.min(1, v)) * (H - 16);
      return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
  return (
    <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: 'block' }}>
      <path d={pathD(scores.map(s => s.pink))} fill="none" stroke={C.pink} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      <path d={pathD(scores.map(s => s.blue))} fill="none" stroke={C.blue} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      <path d={pathD(scores.map(s => s.lime))} fill="none" stroke={C.lime} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

// ─── Icons ────────────────────────────────────────────────────────────────────
function IconChevron({ open }: { open: boolean }) {
  return (
    <svg width="18" height="18" viewBox="0 0 20 20" fill="none"
      style={{ transform: open ? 'rotate(180deg)' : 'none', transition: 'transform 0.2s', flexShrink: 0 }}>
      <path d="M5 7.5L10 12.5L15 7.5" stroke={C.ink} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}
function IconPerson({ active }: { active: boolean }) {
  const fill = active ? C.ink : C.muted;
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none">
      <circle cx="12" cy="7" r="4" fill={fill} />
      <path d="M4 20c0-4.4 3.6-7 8-7s8 2.6 8 7" fill={fill} />
    </svg>
  );
}
function IconVideo({ active }: { active: boolean }) {
  const col = active ? C.ink : C.muted;
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none">
      <rect x="2" y="6" width="14" height="12" rx="2" stroke={col} strokeWidth="1.8" />
      <path d="M16 10l6-3v10l-6-3V10z" fill={col} />
    </svg>
  );
}
function IconPlay() {
  return (
    <svg width="11" height="11" viewBox="0 0 11 11" fill="none">
      <path d="M2.5 1.5l7 4-7 4V1.5z" fill={C.white} />
    </svg>
  );
}
function IconStop() {
  return (
    <svg width="11" height="11" viewBox="0 0 11 11" fill="none">
      <rect x="1.5" y="1.5" width="8" height="8" rx="1.5" fill="#ef4444" />
    </svg>
  );
}
function IconCheck() {
  return (
    <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
      <path d="M1.5 6.5l3 3L10.5 2" stroke={C.blue} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}
function IconX() {
  return (
    <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
      <path d="M2 2l8 8M10 2l-8 8" stroke={C.pink} strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}

// ─── Main component ───────────────────────────────────────────────────────────
export default function PoseCorrector() {
  const [exerciseId,    setExerciseId]    = useState(1);
  const [targetReps,    setTargetReps]    = useState(5);
  const [completedReps, setCompletedReps] = useState(0);
  const [isRunning,     setIsRunning]     = useState(false);
  const [repLog,        setRepLog]        = useState<boolean[]>([]);
  const [poseScore,     setPoseScore]     = useState<number | null>(null);
  const [elapsed,       setElapsed]       = useState(0);
  const [exOpen,        setExOpen]        = useState(false);
  const [viewMode,      setViewMode]      = useState<'silhouette' | 'webcam'>('silhouette');
  const [reflection,    setReflection]    = useState('');
  const [weights,       setWeights]       = useState<Record<string, number>>({});
  // Per-rep snapshot: { correct, score, weights } captured the moment a rep fires
  const [repHistory,    setRepHistory]    = useState<Array<{ correct: boolean; score: number; weights: Record<string, number> }>>([]);
  const [mpReady,       setMpReady]       = useState(false);
  const [poseDetected,  setPoseDetected]  = useState(false);

  // Refs for the hot render loop — never cause re-renders
  const videoRef          = useRef<HTMLVideoElement>(null);
  const canvasRef         = useRef<HTMLCanvasElement>(null);
  const streamRef         = useRef<MediaStream | null>(null);
  const poseLandmarkerRef = useRef<PoseLandmarker | null>(null);
  const landmarksRef      = useRef<NormalizedLandmark[] | null>(null);
  const lastVideoTimeRef  = useRef(-1);
  const weightsRef        = useRef<Record<string, number>>({});
  const viewModeRef       = useRef<'silhouette' | 'webcam'>('silhouette');
  const animFrameRef      = useRef<number | null>(null);
  const timerRef          = useRef<ReturnType<typeof setInterval> | null>(null);
  const exerciseRef       = useRef<Exercise>(EXERCISES[0]);
  const isRunningRef      = useRef(false);

  // Keep refs in sync with state
  weightsRef.current   = weights;
  viewModeRef.current  = viewMode;
  isRunningRef.current = isRunning;

  const exercise = EXERCISES.find(e => e.id === exerciseId)!;
  exerciseRef.current  = exercise;

  // ── Initialize MediaPipe once ──────────────────────────────────────────────
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const { PoseLandmarker, FilesetResolver } = await import('@mediapipe/tasks-vision');
        const filesetResolver = await FilesetResolver.forVisionTasks(
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm',
        );
        if (cancelled) return;
        const landmarker = await PoseLandmarker.createFromOptions(filesetResolver, {
          baseOptions: {
            modelAssetPath:
              'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numPoses: 1,
        });
        if (!cancelled) {
          poseLandmarkerRef.current = landmarker;
          setMpReady(true);
        }
      } catch (e) {
        console.warn('MediaPipe init failed:', e);
      }
    })();
    return () => { cancelled = true; };
  }, []);

  // ── Resize canvas to match its container ──────────────────────────────────
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const container = canvas.parentElement!;
    const ro = new ResizeObserver(() => {
      canvas.width  = container.clientWidth;
      canvas.height = container.clientHeight;
    });
    ro.observe(container);
    canvas.width  = container.clientWidth;
    canvas.height = container.clientHeight;
    return () => ro.disconnect();
  }, []);

  // ── Main render / detection loop ───────────────────────────────────────────
  // Runs the rAF loop whenever `isRunning` changes. The loop:
  //   1. Grabs a new frame from the video and runs PoseLandmarker
  //   2. Clears the canvas and draws the skeleton + feature dots
  const startLoop = useCallback(() => {
    const t0 = performance.now();

    const loop = () => {
      const canvas = canvasRef.current;
      const video  = videoRef.current;
      if (!canvas) { animFrameRef.current = requestAnimationFrame(loop); return; }

      const ctx = canvas.getContext('2d')!;
      const w = canvas.width;
      const h = canvas.height;
      const t = (performance.now() - t0) / 1000;
      const mode = viewModeRef.current;

      // ── Pose detection ────────────────────────────────────────────────────
      const lm = poseLandmarkerRef.current;
      if (lm && video && video.readyState >= 2 && video.currentTime !== lastVideoTimeRef.current) {
        lastVideoTimeRef.current = video.currentTime;
        try {
          const result = lm.detectForVideo(video, performance.now());
          if (result.landmarks && result.landmarks.length > 0) {
            landmarksRef.current = result.landmarks[0];
            setPoseDetected(true);
          } else {
            landmarksRef.current = null;
            setPoseDetected(false);
          }
        } catch {
          // ignore detection errors on individual frames
        }
      }

      const lms = landmarksRef.current;

      // ── Draw ──────────────────────────────────────────────────────────────
      ctx.clearRect(0, 0, w, h);

      if (lms) {
        drawSkeleton(ctx, lms, w, h, mode);
      } else {
        // No person detected yet — show the static placeholder skeleton
        drawStaticSkeleton(ctx, w, h);
      }

      drawFeatureDots(ctx, exerciseRef.current, lms, weightsRef.current, t, w, h, true);

      animFrameRef.current = requestAnimationFrame(loop);
    };

    animFrameRef.current = requestAnimationFrame(loop);
    return () => {
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
    };
  }, []);

  // Idle loop — draws static skeleton + dim dots when not running
  const startIdleLoop = useCallback(() => {
    const t0 = performance.now();

    const loop = () => {
      const canvas = canvasRef.current;
      if (!canvas) { animFrameRef.current = requestAnimationFrame(loop); return; }

      const ctx = canvas.getContext('2d')!;
      const w = canvas.width;
      const h = canvas.height;
      const t = (performance.now() - t0) / 1000;

      ctx.clearRect(0, 0, w, h);
      drawStaticSkeleton(ctx, w, h);
      drawFeatureDots(ctx, exerciseRef.current, null, {}, t, w, h, false);

      animFrameRef.current = requestAnimationFrame(loop);
    };

    animFrameRef.current = requestAnimationFrame(loop);
    return () => {
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
    };
  }, []);

  useEffect(() => {
    if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
    landmarksRef.current = null;

    if (isRunning) {
      return startLoop();
    } else {
      return startIdleLoop();
    }
  }, [isRunning, startLoop, startIdleLoop]);

  // ── Simulate weight changes while running ──────────────────────────────────
  useEffect(() => {
    if (!isRunning) return;
    const id = setInterval(() => {
      setWeights(prev => {
        const next = { ...prev };
        exercise.features.forEach(feat => {
          next[feat.color] = Math.min(1, Math.max(0.05,
            (next[feat.color] ?? 0.5) + (Math.random() - 0.5) * 0.22,
          ));
        });
        return next;
      });
    }, 280);
    return () => clearInterval(id);
  }, [isRunning, exercise]);

  // ── Simulate rep completion ────────────────────────────────────────────────
  useEffect(() => {
    if (!isRunning || completedReps >= targetReps) return;
    const delay = 3200 + Math.random() * 2000;
    const id = setTimeout(() => {
      const ok    = Math.random() > 0.3;
      const score = ok ? 0.72 + Math.random() * 0.28 : 0.2 + Math.random() * 0.38;
      const next  = completedReps + 1;
      // Snapshot weights at this exact moment (ref always current)
      const snapshot = { ...weightsRef.current };
      setRepLog(prev => [...prev, ok]);
      setRepHistory(prev => [...prev, { correct: ok, score, weights: snapshot }]);
      setCompletedReps(next);
      setPoseScore(score);
      if (next >= targetReps) { setIsRunning(false); stopWebcam(); }
    }, delay);
    return () => clearTimeout(id);
  }, [isRunning, completedReps, targetReps]);

  // ── Timer ─────────────────────────────────────────────────────────────────
  useEffect(() => {
    if (isRunning) {
      timerRef.current = setInterval(() => setElapsed(s => s + 1), 1000);
    } else {
      if (timerRef.current) clearInterval(timerRef.current);
    }
    return () => { if (timerRef.current) clearInterval(timerRef.current); };
  }, [isRunning]);

  // ── Webcam ────────────────────────────────────────────────────────────────
  async function startWebcam() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      streamRef.current = stream;
      if (videoRef.current) videoRef.current.srcObject = stream;
    } catch { /* silhouette works without a camera */ }
  }
  function stopWebcam() {
    streamRef.current?.getTracks().forEach(t => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  }

  function handleStartStop() {
    if (isRunning) {
      setIsRunning(false); stopWebcam();
    } else {
      setCompletedReps(0); setRepLog([]); setRepHistory([]); setPoseScore(null);
      setElapsed(0); setWeights({}); setPoseDetected(false);
      setIsRunning(true);
      // Webcam always runs when session is active (needed for pose detection
      // even in silhouette mode — only the video element visibility differs).
      startWebcam();
    }
  }

  function selectExercise(id: number) {
    setExerciseId(id); setExOpen(false);
    setIsRunning(false); stopWebcam();
    setCompletedReps(0); setRepLog([]); setRepHistory([]); setPoseScore(null);
    setElapsed(0); setWeights({}); setPoseDetected(false);
    landmarksRef.current = null;
  }

  // ── Derived values ────────────────────────────────────────────────────────
  const correctCount   = repLog.filter(Boolean).length;
  const accuracy       = repLog.length > 0 ? (correctCount / repLog.length) * 100 : null;
  const lastRep        = repLog.length > 0 ? repLog[repLog.length - 1] : undefined;
  const elapsedMin     = Math.floor(elapsed / 60);
  const elapsedSec     = elapsed % 60;
  const remaining      = Math.max(0, targetReps * 4.5 - elapsed);
  const remMin         = Math.floor(remaining / 60);
  const remSec         = Math.floor(remaining % 60);

  const dominantFeature = useMemo(
    () => [...exercise.features].sort((a, b) => (weights[b.color] ?? 0) - (weights[a.color] ?? 0))[0],
    [exercise, weights],
  );

  // ── Style snippets ────────────────────────────────────────────────────────
  const card: React.CSSProperties = {
    background: C.white, border: `1px solid ${C.border}`,
    borderRadius: 10, padding: '18px 22px',
    display: 'flex', flexDirection: 'column', gap: 14,
  };
  const sectionLabel: React.CSSProperties = {
    fontSize: 11, fontWeight: 600, textTransform: 'uppercase',
    letterSpacing: '0.07em', color: C.muted, margin: 0,
  };

  return (
    <div style={{ display: 'flex', height: '100vh', overflow: 'hidden', background: C.bg, color: C.ink }}>

      {/* ── Left sidebar ─────────────────────────────────────────────────── */}
      <aside style={{
        width: 371, flexShrink: 0, display: 'flex', flexDirection: 'column',
        padding: '50px 40px', gap: 26, overflowY: 'auto',
        background: C.sidebar, borderRight: `1px solid ${C.border}`,
      }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <h1 style={{ fontSize: 26, fontWeight: 500, lineHeight: 1.25, margin: 0 }}>
            Physiotherapy Pose Correction Tool
          </h1>
          <p style={{ fontSize: 15, color: C.muted, lineHeight: 1.55, margin: 0 }}>
            Keep track of your physical therapy recovery and internal model of your movement.
          </p>
        </div>

        {/* Exercise card */}
        <div style={card}>
          <button
            onClick={() => setExOpen(o => !o)}
            style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', background: 'none', border: 'none', cursor: 'pointer', padding: 0, width: '100%' }}
          >
            <span style={{ fontSize: 18 }}>{exerciseId}: {exercise.name}</span>
            <IconChevron open={exOpen} />
          </button>

          {exOpen && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
              {EXERCISES.map(ex => {
                const active = exerciseId === ex.id;
                return (
                  <button key={ex.id} onClick={() => selectExercise(ex.id)} style={{
                    display: 'flex', alignItems: 'center', gap: 10,
                    padding: '8px 12px', borderRadius: 8,
                    border: `1px solid ${active ? C.ink : C.border}`,
                    background: active ? C.ink : 'transparent',
                    color: active ? C.white : C.ink,
                    fontSize: 13, cursor: 'pointer', textAlign: 'left',
                  }}>
                    <span style={{
                      width: 22, height: 22, borderRadius: '50%', flexShrink: 0,
                      display: 'flex', alignItems: 'center', justifyContent: 'center',
                      fontSize: 11, fontWeight: 700,
                      background: active ? 'rgba(255,255,255,0.18)' : 'rgba(141,139,155,0.15)',
                      color: active ? C.white : C.muted,
                    }}>{ex.id}</span>
                    {ex.name}
                  </button>
                );
              })}
            </div>
          )}

          <div style={{ borderRadius: 6, overflow: 'hidden', aspectRatio: '221/150' }}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={exercise.image} alt={exercise.name}
              style={{ width: '100%', height: '100%', objectFit: 'cover', objectPosition: 'bottom', display: 'block' }}
            />
          </div>
          <p style={{ fontSize: 14, color: C.muted, margin: 0, lineHeight: 1.5 }}>{exercise.description}</p>
        </div>

        {/* Target reps */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <span style={sectionLabel}>Target Reps</span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
            <button onClick={() => setTargetReps(r => Math.max(1, r - 1))} style={{
              width: 36, height: 36, borderRadius: 8, border: `1px solid ${C.border}`,
              background: C.white, fontSize: 22, cursor: 'pointer', color: C.ink,
              display: 'flex', alignItems: 'center', justifyContent: 'center',
            }}>−</button>
            <span style={{ flex: 1, textAlign: 'center', fontSize: 34, fontWeight: 700 }}>{targetReps}</span>
            <button onClick={() => setTargetReps(r => r + 1)} style={{
              width: 36, height: 36, borderRadius: 8, border: `1px solid ${C.border}`,
              background: C.white, fontSize: 22, cursor: 'pointer', color: C.ink,
              display: 'flex', alignItems: 'center', justifyContent: 'center',
            }}>+</button>
          </div>
        </div>

        {/* Start / Stop */}
        <button onClick={handleStartStop} style={{
          padding: 13, borderRadius: 10, fontSize: 14, fontWeight: 600,
          border: `1px solid ${isRunning ? '#ef4444' : C.ink}`,
          background: isRunning ? 'rgba(239,68,68,0.07)' : C.ink,
          color: isRunning ? '#ef4444' : C.white,
          cursor: 'pointer', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8,
        }}>
          {isRunning ? <IconStop /> : <IconPlay />}
          {isRunning ? 'Stop Session' : 'Start Session'}
        </button>

        {/* Sparkline */}
        <div style={{
          background: 'rgba(255,255,255,0.75)', border: `1px solid ${C.border}`,
          borderRadius: 10, padding: '18px 22px', display: 'flex', flexDirection: 'column', gap: 10,
        }}>
          <ProgressSparkline repLog={repLog} />
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13 }}>
            <span style={{ color: C.muted }}>Your progress over</span>
            <span style={{ fontWeight: 500 }}>{repLog.length} rep{repLog.length !== 1 ? 's' : ''}</span>
          </div>
        </div>
      </aside>

      {/* ── Main ─────────────────────────────────────────────────────────── */}
      <main style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', padding: '36px 24px 24px', gap: 12 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
          <span style={{ fontSize: 18, color: C.muted }}>Exercise Progress</span>
          {isRunning && (
            <div style={{ display: 'flex', gap: 22, fontSize: 15, color: C.subtle }}>
              <span>
                <strong style={{ color: C.ink }}>{elapsedMin > 0 ? `${elapsedMin} min ` : ''}{elapsedSec} sec</strong>
                {' '}time elapsed
              </span>
              <span>
                <strong style={{ color: C.ink }}>{remMin > 0 ? `${remMin} min ` : ''}{remSec} sec</strong>
                {' '}remaining
              </span>
            </div>
          )}
        </div>

        {/* Figure area */}
        <div style={{
          flex: 1, position: 'relative', borderRadius: 14,
          background: C.white, border: `1px solid ${C.border2}`, overflow: 'hidden',
        }}>
          {/*
            Video: always rendered when session is active so MediaPipe can read frames.
            In silhouette mode it stays invisible (opacity 0) — the canvas shows the
            skeleton derived from it. In webcam mode the raw feed is visible underneath.
          */}
          <video
            ref={videoRef}
            autoPlay playsInline muted
            style={{
              position: 'absolute', inset: 0, width: '100%', height: '100%',
              objectFit: 'cover', transform: 'scaleX(-1)',
              opacity: viewMode === 'webcam' && isRunning ? 0.82 : 0,
              transition: 'opacity 0.4s',
            }}
          />

          {/* Canvas: skeleton + feature dots drawn every animation frame */}
          <canvas
            ref={canvasRef}
            style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}
          />

          {/* Exercise name pill */}
          <div style={{
            position: 'absolute', top: 14, left: 14,
            background: C.sidebar, borderRadius: 8, padding: '6px 14px',
            fontSize: 14, fontWeight: 500, zIndex: 10,
          }}>
            {exercise.name}
          </div>

          {/* View toggle */}
          <div style={{
            position: 'absolute', top: 14, right: 14, zIndex: 10,
            background: C.sidebar, borderRadius: 10, padding: '5px 8px',
            display: 'flex', gap: 4,
          }}>
            {(['silhouette', 'webcam'] as const).map(mode => (
              <button
                key={mode}
                title={mode === 'silhouette' ? 'Silhouette view' : 'Webcam view'}
                onClick={() => setViewMode(mode)}
                style={{
                  background: viewMode === mode ? C.white : 'none',
                  border: 'none', borderRadius: 6, padding: '4px 7px',
                  cursor: 'pointer', display: 'flex', alignItems: 'center',
                  boxShadow: viewMode === mode ? '0 1px 3px rgba(0,0,0,0.1)' : 'none',
                }}
              >
                {mode === 'silhouette' ? <IconPerson active={viewMode === mode} /> : <IconVideo active={viewMode === mode} />}
              </button>
            ))}
          </div>

          {/* Pose detection status */}
          {isRunning && (
            <div style={{
              position: 'absolute', top: 14, left: '50%', transform: 'translateX(-50%)', zIndex: 10,
              background: 'rgba(255,255,255,0.9)', backdropFilter: 'blur(4px)',
              border: `1px solid ${C.border}`, borderRadius: 8, padding: '4px 12px',
              display: 'flex', alignItems: 'center', gap: 7,
            }}>
              <span style={{
                width: 7, height: 7, borderRadius: '50%', display: 'inline-block',
                background: !mpReady ? C.muted : poseDetected ? C.blue : C.lime,
              }} className={mpReady && poseDetected ? 'pulse-dot' : ''} />
              <span style={{ fontSize: 12, color: C.ink }}>
                {!mpReady ? 'Loading model…' : poseDetected ? 'Tracking Active' : 'No pose detected'}
              </span>
            </div>
          )}

          {/* Live feedback toast */}
          {lastRep !== undefined && (
            <div style={{
              position: 'absolute', bottom: 68, right: 18, zIndex: 10,
              background: C.white, border: `1px solid ${C.border}`,
              borderRadius: 10, padding: '10px 16px',
              display: 'flex', alignItems: 'center', gap: 10,
              boxShadow: '0 2px 12px rgba(0,0,0,0.07)',
              animation: 'slideUp 0.3s ease',
            }}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src="/turtleicon.svg" alt="" width={18} style={{ opacity: 0.85 }} />
              <span style={{ fontSize: 14, fontWeight: 500 }}>
                {lastRep ? 'Great job, keep going!' : 'Check your form'}
              </span>
            </div>
          )}

          {/* Feature legend */}
          <div style={{ position: 'absolute', bottom: 18, left: 18, zIndex: 10, display: 'flex', flexDirection: 'column', gap: 7 }}>
            {exercise.features.map(feat => (
              <div key={feat.color} style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <div style={{ width: 12, height: 15, borderRadius: 20, background: feat.color, flexShrink: 0 }} />
                <span style={{ fontSize: 12, fontWeight: 600, letterSpacing: '0.06em', textTransform: 'uppercase' }}>
                  {feat.name}
                </span>
                {isRunning && (
                  <span style={{ fontSize: 11, color: C.muted, fontFamily: 'monospace' }}>
                    {((weights[feat.color] ?? 0) * 100).toFixed(0)}%
                  </span>
                )}
              </div>
            ))}
          </div>

          {/* Idle hint */}
          {!isRunning && (
            <div style={{
              position: 'absolute', bottom: 18, left: '50%', transform: 'translateX(-50%)', zIndex: 10,
              background: 'rgba(30,30,30,0.05)', border: '1px solid rgba(30,30,30,0.08)',
              borderRadius: 8, padding: '5px 14px', whiteSpace: 'nowrap',
            }}>
              <span style={{ fontSize: 12, color: C.muted }}>Start a session to activate tracking</span>
            </div>
          )}
        </div>
      </main>

      {/* ── Right sidebar ─────────────────────────────────────────────────── */}
      <aside style={{
        width: 260, flexShrink: 0, display: 'flex', flexDirection: 'column',
        padding: '36px 22px', gap: 22, overflowY: 'auto',
        background: C.sidebar, borderLeft: `1px solid ${C.border}`,
      }}>

        {/* Session Progress */}
        <section>
          <p style={{ ...sectionLabel, marginBottom: 10 }}>Session Progress</p>
          <div style={{ display: 'flex', alignItems: 'flex-end', gap: 4, marginBottom: 8 }}>
            <span style={{ fontSize: 36, fontWeight: 700, lineHeight: 1 }}>{completedReps}</span>
            <span style={{ fontSize: 15, color: C.muted, paddingBottom: 4 }}>/{targetReps}</span>
          </div>
          {/* Progress bar — solid lime, not rainbow */}
          <div style={{ height: 4, borderRadius: 3, background: 'rgba(141,139,155,0.2)', overflow: 'hidden', marginBottom: 12 }}>
            <div style={{
              height: '100%', borderRadius: 3,
              background: C.lime,
              width: `${Math.min(100, (completedReps / targetReps) * 100)}%`,
              transition: 'width 0.5s ease',
            }} />
          </div>
          {/* Rep dots — blue = correct, pink = incorrect */}
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
            {Array.from({ length: targetReps }).map((_, i) => {
              const r = repLog[i];
              return (
                <div key={i} style={{
                  width: 22, height: 22, borderRadius: '50%',
                  display: 'flex', alignItems: 'center', justifyContent: 'center',
                  background: r === undefined ? 'rgba(141,139,155,0.1)'
                    : r ? `${C.blue}1a` : `${C.pink}1a`,
                  border: `1px solid ${r === undefined ? 'rgba(141,139,155,0.3)'
                    : r ? C.blue : C.pink}`,
                }}>
                  {r !== undefined && (r ? <IconCheck /> : <IconX />)}
                </div>
              );
            })}
          </div>
          {accuracy !== null && (
            <p style={{ fontSize: 12, color: C.muted, marginTop: 8, marginBottom: 0 }}>
              Accuracy: <strong style={{ color: C.ink }}>{accuracy.toFixed(0)}%</strong>
              <span> ({correctCount}/{repLog.length})</span>
            </p>
          )}
        </section>

        {/* Live model activity — shown while running */}
        {isRunning && dominantFeature && (
          <section style={{
            background: C.white, border: `1px solid ${C.border}`,
            borderRadius: 10, padding: '12px 16px',
          }}>
            <p style={{ fontSize: 13, fontWeight: 600, color: C.ink, margin: '0 0 8px' }}>Model Activity</p>
            {exercise.features.map(feat => (
              <div key={feat.color} style={{ marginBottom: 7 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, marginBottom: 3 }}>
                  <span style={{ color: feat.color, fontWeight: 600 }}>{feat.name}</span>
                  <span style={{ color: C.muted, fontFamily: 'monospace' }}>
                    {((weights[feat.color] ?? 0) * 100).toFixed(0)}%
                  </span>
                </div>
                <div style={{ height: 3, borderRadius: 2, background: 'rgba(141,139,155,0.18)', overflow: 'hidden' }}>
                  <div style={{
                    height: '100%', borderRadius: 2,
                    background: feat.color,
                    width: `${((weights[feat.color] ?? 0) * 100).toFixed(0)}%`,
                    transition: 'width 0.28s ease',
                  }} />
                </div>
              </div>
            ))}
          </section>
        )}

        {/* Rep history — one card per completed rep, persists after session ends */}
        {repHistory.length > 0 && (
          <section>
            <p style={{ ...sectionLabel, marginBottom: 10 }}>Rep Breakdown</p>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {repHistory.map((rep, i) => (
                <div key={i} style={{
                  background: C.white, borderRadius: 8,
                  border: `1px solid ${rep.correct ? C.blue : C.pink}`,
                  padding: '10px 12px',
                }}>
                  {/* Rep header */}
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      {rep.correct ? <IconCheck /> : <IconX />}
                      <span style={{
                        fontSize: 12, fontWeight: 600,
                        color: rep.correct ? C.blue : C.pink,
                      }}>
                        Rep {i + 1} — {rep.correct ? 'Correct' : 'Incorrect'}
                      </span>
                    </div>
                    <span style={{ fontSize: 11, color: C.muted, fontFamily: 'monospace' }}>
                      {(rep.score * 100).toFixed(0)}%
                    </span>
                  </div>
                  {/* Feature weights at time of rep */}
                  {exercise.features.map(feat => {
                    const w = rep.weights[feat.color] ?? 0;
                    return (
                      <div key={feat.color} style={{ marginBottom: 5 }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, marginBottom: 2 }}>
                          <span style={{ color: feat.color, fontWeight: 600, letterSpacing: '0.03em' }}>
                            {feat.name}
                          </span>
                          <span style={{ color: C.muted, fontFamily: 'monospace' }}>
                            {(w * 100).toFixed(0)}%
                          </span>
                        </div>
                        <div style={{ height: 3, borderRadius: 2, background: 'rgba(141,139,155,0.18)' }}>
                          <div style={{
                            height: '100%', borderRadius: 2,
                            background: feat.color,
                            width: `${(w * 100).toFixed(0)}%`,
                          }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Last rep feedback */}
        <section>
          <p style={{ ...sectionLabel, marginBottom: 10 }}>Last Rep Feedback</p>
          {lastRep === undefined ? (
            <div style={{
              background: C.white, border: `1px solid ${C.border}`,
              borderRadius: 10, padding: 16, textAlign: 'center', fontSize: 13, color: C.muted,
            }}>No reps yet</div>
          ) : (
            <div style={{
              background: C.white, borderRadius: 10, padding: '12px 16px',
              border: `1px solid ${lastRep ? C.blue : C.pink}`,
            }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                {lastRep ? <IconCheck /> : <IconX />}
                <span style={{ fontWeight: 600, fontSize: 13, color: lastRep ? C.blue : C.pink }}>
                  {lastRep ? 'Correct Form' : 'Form Needs Work'}
                </span>
              </div>
              {poseScore !== null && (
                <p style={{ fontSize: 12, color: C.muted, margin: 0 }}>
                  Pose score:{' '}
                  <strong style={{ color: C.ink, fontFamily: 'monospace' }}>
                    {(poseScore * 100).toFixed(0)}%
                  </strong>
                </p>
              )}
            </div>
          )}
        </section>

        {/* Reflection */}
        <section>
          <p style={{ ...sectionLabel, marginBottom: 10 }}>Reflection</p>
          <div style={{
            background: C.white, border: `1px solid ${C.border}`,
            borderRadius: 10, padding: '14px 16px',
            display: 'flex', flexDirection: 'column', gap: 10,
          }}>
            <p style={{ fontSize: 13, fontWeight: 500, margin: 0 }}>Session Notes</p>
            <textarea
              value={reflection}
              onChange={e => setReflection(e.target.value)}
              placeholder="How did this session feel? Note any pain, progress, or goals…"
              style={{
                width: '100%', minHeight: 88, resize: 'vertical',
                border: `1px solid ${C.border}`, borderRadius: 6,
                padding: '8px 10px', fontSize: 12, color: C.ink, lineHeight: 1.5,
                background: C.bg, outline: 'none', boxSizing: 'border-box',
              }}
            />
            {repLog.length > 0 && (
              <p style={{ fontSize: 11, color: C.muted, margin: 0 }}>
                {correctCount}/{repLog.length} correct
                {accuracy !== null ? ` · ${accuracy.toFixed(0)}%` : ''}
                {elapsed > 0 ? ` · ${elapsedMin}m ${elapsedSec}s` : ''}
              </p>
            )}
          </div>
        </section>
      </aside>
    </div>
  );
}
