import { PoseLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";

// ort 從全域 <script> 載入
const ort = window.ort;
ort.env.wasm.wasmPaths = "/lib/";
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

// ── 常數 ──
const KP = {
  nose: 0, left_eye_inner: 1, left_eye: 2, left_eye_outer: 3,
  right_eye_inner: 4, right_eye: 5, right_eye_outer: 6,
  left_ear: 7, right_ear: 8, mouth_left: 9, mouth_right: 10,
  left_shoulder: 11, right_shoulder: 12, left_elbow: 13, right_elbow: 14,
  left_wrist: 15, right_wrist: 16, left_pinky: 17, right_pinky: 18,
  left_index: 19, right_index: 20, left_thumb: 21, right_thumb: 22,
  left_hip: 23, right_hip: 24, left_knee: 25, right_knee: 26,
  left_ankle: 27, right_ankle: 28, left_heel: 29, right_heel: 30,
  left_foot_index: 31, right_foot_index: 32,
};

const ANGLE_JOINTS = [
  ["left_shoulder","left_elbow","left_wrist"],
  ["right_shoulder","right_elbow","right_wrist"],
  ["left_hip","left_shoulder","left_elbow"],
  ["right_hip","right_shoulder","right_elbow"],
  ["left_shoulder","left_hip","left_knee"],
  ["right_shoulder","right_hip","right_knee"],
  ["left_hip","left_knee","left_ankle"],
  ["right_hip","right_knee","right_ankle"],
  ["left_knee","left_ankle","left_foot_index"],
  ["right_knee","right_ankle","right_foot_index"],
  ["left_shoulder","right_shoulder","right_elbow"],
  ["right_shoulder","left_shoulder","left_elbow"],
  ["left_hip","right_hip","right_knee"],
  ["right_hip","left_hip","left_knee"],
];

const LIMB_VECTORS = [
  ["left_shoulder","left_elbow"],["left_elbow","left_wrist"],
  ["right_shoulder","right_elbow"],["right_elbow","right_wrist"],
  ["left_hip","left_knee"],["left_knee","left_ankle"],
  ["right_hip","right_knee"],["right_knee","right_ankle"],
  ["left_shoulder","left_hip"],["right_shoulder","right_hip"],
  ["left_shoulder","right_shoulder"],["left_hip","right_hip"],
  ["nose","left_shoulder"],["nose","right_shoulder"],
];

const SKELETON_EDGES = [
  [11,13],[13,15],[12,14],[14,16],
  [11,12],[11,23],[12,24],[23,24],
  [23,25],[25,27],[24,26],[26,28],
  [27,29],[29,31],[28,30],[30,32],
  [0,1],[1,2],[2,3],[3,7],
  [0,4],[4,5],[5,6],[6,8],
];

const ANGLE_NAMES = [
  "左肘","右肘","左肩","右肩","左髖","右髖",
  "左膝","右膝","左踝","右踝","左肩展開","右肩展開","左髖展開","右髖展開"
];

const POSE_STANDARDS = {
  downdog: {0:[170,2],1:[170,2],2:[170,2.5],3:[170,2.5],4:[70,3],5:[70,3],6:[170,2],7:[170,2]},
  goddess: {0:[90,2],1:[90,2],2:[90,2],3:[90,2],4:[100,2],5:[100,2],6:[100,3],7:[100,3]},
  plank:   {0:[170,2],1:[170,2],2:[80,2],3:[80,2],4:[170,3],5:[170,3],6:[170,2.5],7:[170,2.5]},
  tree:    {2:[170,2],3:[170,2],4:[170,2.5],5:[170,2.5],6:[170,3],7:[170,3]},
  warrior2:{0:[170,2.5],1:[170,2.5],2:[90,2.5],3:[90,2.5],6:[100,3],7:[170,2.5]},
};

const ADVICE_RULES = {
  "downdog|左髖|low":"臀部再向上推高，形成倒 V 型",
  "downdog|右髖|low":"臀部再向上推高",
  "downdog|左膝|high":"左腿嘗試伸直",
  "downdog|右膝|high":"右腿嘗試伸直",
  "goddess|左膝|high":"左膝再彎曲深一些",
  "goddess|右膝|high":"右膝再彎曲深一些",
  "plank|左髖|high":"臀部放低，身體保持一直線",
  "plank|左髖|low":"臀部抬高一些，不要塌腰",
  "plank|右髖|high":"臀部放低，身體保持一直線",
  "plank|右髖|low":"臀部抬高一些，不要塌腰",
  "warrior2|左肩|low":"雙臂抬至肩膀水平",
  "warrior2|右肩|low":"雙臂抬至肩膀水平",
  "warrior2|左膝|high":"前腿膝蓋再彎曲，目標接近 90 度",
};

const POSE_NAMES_ZH = {
  downdog: "下犬式", goddess: "女神式", plank: "平板式", tree: "樹式", warrior2: "戰士二式"
};

// ── 特徵提取 ──
function angleBetween(a, v, b) {
  const v1 = [a[0]-v[0], a[1]-v[1]], v2 = [b[0]-v[0], b[1]-v[1]];
  const dot = v1[0]*v2[0]+v1[1]*v2[1];
  const n1 = Math.sqrt(v1[0]**2+v1[1]**2)+1e-8, n2 = Math.sqrt(v2[0]**2+v2[1]**2)+1e-8;
  return Math.acos(Math.max(-1, Math.min(1, dot/(n1*n2)))) * 180/Math.PI;
}

function extractFeatures(landmarks, w, h) {
  const xy = landmarks.map(l => [l.x*w, l.y*h]);
  const vis = landmarks.map(l => l.visibility);

  // 正規化
  const hipC = [(xy[KP.left_hip][0]+xy[KP.right_hip][0])/2, (xy[KP.left_hip][1]+xy[KP.right_hip][1])/2];
  const sDist = Math.sqrt((xy[KP.left_shoulder][0]-xy[KP.right_shoulder][0])**2+(xy[KP.left_shoulder][1]-xy[KP.right_shoulder][1])**2) || 1;
  const normXY = xy.map(p => [(p[0]-hipC[0])/sDist, (p[1]-hipC[1])/sDist]);

  // 角度
  const angles = ANGLE_JOINTS.map(([a,v,b]) => angleBetween(xy[KP[a]], xy[KP[v]], xy[KP[b]]));

  // 肢體向量
  const limbVecs = [];
  for (const [s,e] of LIMB_VECTORS) {
    const v = [xy[KP[e]][0]-xy[KP[s]][0], xy[KP[e]][1]-xy[KP[s]][1]];
    const n = Math.sqrt(v[0]**2+v[1]**2)+1e-8;
    limbVecs.push(v[0]/n, v[1]/n);
  }

  // 幾何
  const shoulderMid = [(xy[11][0]+xy[12][0])/2,(xy[11][1]+xy[12][1])/2];
  const torsoVec = [hipC[0]-shoulderMid[0], hipC[1]-shoulderMid[1]];
  const torsoAngle = Math.atan2(torsoVec[0], torsoVec[1]+1e-8)*180/Math.PI;

  let cogX=0,cogY=0,cnt=0;
  for (let i=0;i<33;i++) if(vis[i]>0.5){cogX+=xy[i][0];cogY+=xy[i][1];cnt++;}
  if(cnt>0){cogX/=cnt;cogY/=cnt;}
  const cogNorm = [(cogX-hipC[0])/sDist, (cogY-hipC[1])/sDist];

  const pairs = [[11,12],[13,14],[15,16],[23,24],[25,26],[27,28]];
  let symSum = 0;
  for(const [l,r] of pairs) {
    const ld = Math.sqrt((xy[l][0]-hipC[0])**2+(xy[l][1]-hipC[1])**2);
    const rd = Math.sqrt((xy[r][0]-hipC[0])**2+(xy[r][1]-hipC[1])**2);
    symSum += Math.abs(ld-rd)/sDist;
  }
  const symmetry = symSum/pairs.length;

  return Float32Array.from([...normXY.flat(), ...angles, ...limbVecs, torsoAngle, cogNorm[0], cogNorm[1], symmetry]);
}

// ── 評分 ──
function scorePose(landmarks, w, h, poseClass) {
  const xy = landmarks.map(l => [l.x*w, l.y*h]);
  const angles = ANGLE_JOINTS.map(([a,v,b]) => angleBetween(xy[KP[a]], xy[KP[v]], xy[KP[b]]));
  const stds = POSE_STANDARDS[poseClass] || {};
  let wSum=0, wTotal=0;
  const joints = {};
  for (const [idx, [ideal, weight]] of Object.entries(stds)) {
    const i = parseInt(idx);
    const actual = angles[i], diff = Math.abs(actual-ideal);
    const score = Math.max(0, 1-diff/180)*100;
    const name = ANGLE_NAMES[i];
    joints[name] = {angle:Math.round(actual), ideal, score:Math.round(score), diff:Math.round(diff), weight};
    wSum += score*weight; wTotal += weight;
  }
  return { total: wTotal>0 ? Math.round(wSum/wTotal) : 0, joints };
}

// ── 建議 ──
function generateAdvice(poseClass, joints) {
  const advices = [];
  for (const [name, info] of Object.entries(joints)) {
    if (info.diff < 15) continue;
    const dir = info.angle > info.ideal ? "high" : "low";
    const key = `${poseClass}|${name}|${dir}`;
    if (ADVICE_RULES[key]) {
      advices.push({ joint: name, text: ADVICE_RULES[key], detail: `目前 ${info.angle}°，建議 ${info.ideal}°`, priority: info.diff*info.weight });
    }
  }
  advices.sort((a,b) => b.priority-a.priority);
  return advices;
}

// ── 繪製骨架 ──
function drawSkeleton(ctx, landmarks, w, h) {
  ctx.clearRect(0,0,w,h);
  if (!landmarks) return;

  // 邊
  ctx.strokeStyle = "rgba(0, 255, 136, 0.6)";
  ctx.lineWidth = 2;
  for (const [a,b] of SKELETON_EDGES) {
    const la = landmarks[a], lb = landmarks[b];
    if (la.visibility < 0.3 || lb.visibility < 0.3) continue;
    ctx.beginPath();
    ctx.moveTo(la.x*w, la.y*h);
    ctx.lineTo(lb.x*w, lb.y*h);
    ctx.stroke();
  }

  // 點
  for (let i=0; i<33; i++) {
    const l = landmarks[i];
    if (l.visibility < 0.3) continue;
    ctx.beginPath();
    ctx.arc(l.x*w, l.y*h, 4, 0, Math.PI*2);
    ctx.fillStyle = l.visibility > 0.5 ? "#00ff88" : "#ffaa00";
    ctx.fill();
  }
}

// ── UI 更新 ──
function updateUI(result) {
  const el = document.getElementById("results");
  if (!result) {
    el.innerHTML = '<div class="no-pose">未偵測到人物，請站到攝影機前</div>';
    return;
  }

  const { poseClass, confidence, score, advice, allProbs } = result;
  const scoreClass = score.total >= 80 ? "high" : score.total >= 60 ? "mid" : "low";

  let html = `
    <div class="pose-name">${POSE_NAMES_ZH[poseClass] || poseClass}</div>
    <div class="confidence">信心度 ${(confidence*100).toFixed(1)}%</div>
    <h2>整體評分</h2>
    <div class="score-bar"><div class="score-fill ${scoreClass}" style="width:${score.total}%">${score.total}</div></div>
  `;

  // 各類機率
  html += '<h2>動作機率</h2>';
  for (const [name, prob] of allProbs) {
    html += `<div class="prob-row">
      <span class="name">${POSE_NAMES_ZH[name]||name}</span>
      <div class="bar"><div class="bar-fill" style="width:${prob*100}%"></div></div>
      <span class="val">${(prob*100).toFixed(1)}%</span>
    </div>`;
  }

  // 關節評分
  html += '<h2>關節評分</h2>';
  for (const [name, info] of Object.entries(score.joints)) {
    const sc = info.score >= 80 ? "high" : info.score >= 60 ? "mid" : "low";
    html += `<div style="font-size:12px;margin:2px 0">${name}
      <div class="score-bar" style="height:16px"><div class="score-fill ${sc}" style="width:${info.score}%;font-size:10px">${info.score}</div></div></div>`;
  }

  // 建議
  if (advice.length > 0) {
    html += '<h2>修正建議</h2>';
    for (const a of advice.slice(0, 4)) {
      html += `<div class="advice-item">
        <div class="joint">${a.joint}</div>
        <div class="text">${a.text}</div>
        <div class="detail">${a.detail}</div>
      </div>`;
    }
  }

  el.innerHTML = html;
}

// ── AI 分析 ──
let latestResult = null;  // 最新辨識結果（供 AI 分析用）
let samePoseFrames = 0;
let lastPoseClass = null;
let aiAnalyzing = false;
const STABLE_FRAMES_FOR_HINT = 30; // ~3 秒穩定後提示

function updateAIHint(result) {
  const hint = document.getElementById("aiHint");
  const btn = document.getElementById("aiBtn");
  if (!result) {
    btn.disabled = true;
    hint.textContent = "";
    samePoseFrames = 0;
    return;
  }

  btn.disabled = aiAnalyzing;

  if (result.poseClass === lastPoseClass) {
    samePoseFrames++;
  } else {
    samePoseFrames = 0;
    lastPoseClass = result.poseClass;
  }

  if (samePoseFrames === STABLE_FRAMES_FOR_HINT && result.score.total < 70) {
    hint.textContent = "💡 評分偏低，試試點「AI 教練分析」取得詳細指導";
  } else if (samePoseFrames < STABLE_FRAMES_FOR_HINT) {
    hint.textContent = "";
  }
}

window.requestAIAnalysis = async function() {
  if (!latestResult || aiAnalyzing) return;

  const btn = document.getElementById("aiBtn");
  const aiEl = document.getElementById("aiResult");
  btn.disabled = true;
  btn.textContent = "分析中...";
  aiAnalyzing = true;

  aiEl.innerHTML = '<div class="ai-analysis"><div class="label">🤖 AI 教練分析中...</div></div>';

  try {
    const payload = {
      pose_class: latestResult.poseClass,
      confidence: latestResult.confidence,
      score: latestResult.score,
      advice: latestResult.advice,
    };

    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await resp.json();
    aiEl.innerHTML = `<div class="ai-analysis"><div class="label">🤖 AI 教練建議</div>${data.analysis || data.error}</div>`;
  } catch (e) {
    aiEl.innerHTML = `<div class="ai-analysis"><div class="label">🤖 AI 教練</div>連線失敗: ${e.message}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "AI 教練分析";
    aiAnalyzing = false;
  }
};

// ── 主程式 ──
let poseLandmarker = null;
let onnxSession = null;
let modelParams = null;
let video, canvas, ctx;
let cameraRunning = false;
let animFrameId = null;

async function initModels() {
  const statusEl = document.getElementById("status");
  try {
    // MediaPipe
    statusEl.textContent = "載入 MediaPipe...";
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm"
    );
    poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: "models/pose_landmarker_lite.task", delegate: "GPU" },
      runningMode: "VIDEO",
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
    });

    // ONNX
    statusEl.textContent = "載入分類模型...";
    onnxSession = await ort.InferenceSession.create("models/yoga_classifier.onnx");

    // 參數
    const resp = await fetch("models/model_params.json");
    modelParams = await resp.json();

    statusEl.textContent = "模型已就緒";
    statusEl.className = "ready";
  } catch (e) {
    statusEl.textContent = `載入失敗: ${e.message}`;
    statusEl.className = "error";
    console.error(e);
  }
}

async function classify(features) {
  const { feature_mean, feature_std, pose_classes } = modelParams;
  const norm = new Float32Array(features.length);
  for (let i = 0; i < features.length; i++) {
    norm[i] = (features[i] - feature_mean[i]) / feature_std[i];
  }

  const tensor = new ort.Tensor("float32", norm, [1, features.length]);
  const results = await onnxSession.run({ features: tensor });
  const logits = results.logits.data;

  // softmax
  const maxLogit = Math.max(...logits);
  const exps = logits.map(l => Math.exp(l - maxLogit));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map(e => e / sumExp);

  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[bestIdx]) bestIdx = i;

  const allProbs = pose_classes.map((c, i) => [c, probs[i]]).sort((a, b) => b[1] - a[1]);
  return { poseClass: pose_classes[bestIdx], confidence: probs[bestIdx], allProbs };
}

let lastProcessTime = 0;
const PROCESS_INTERVAL = 100; // ms

async function processFrame() {
  if (!cameraRunning || !poseLandmarker) {
    animFrameId = requestAnimationFrame(processFrame);
    return;
  }

  const now = performance.now();
  if (now - lastProcessTime < PROCESS_INTERVAL) {
    animFrameId = requestAnimationFrame(processFrame);
    return;
  }
  lastProcessTime = now;

  const w = video.videoWidth, h = video.videoHeight;
  if (w === 0 || h === 0) {
    animFrameId = requestAnimationFrame(processFrame);
    return;
  }

  canvas.width = w;
  canvas.height = h;

  const mpResult = poseLandmarker.detectForVideo(video, now);
  const landmarks = mpResult?.landmarks?.[0];

  if (!landmarks || landmarks.length < 33) {
    drawSkeleton(ctx, null, w, h);
    updateUI(null);
    updateAIHint(null);
    animFrameId = requestAnimationFrame(processFrame);
    return;
  }

  drawSkeleton(ctx, landmarks, w, h);

  try {
    const features = extractFeatures(landmarks, w, h);
    const { poseClass, confidence, allProbs } = await classify(features);
    const score = scorePose(landmarks, w, h, poseClass);
    const advice = generateAdvice(poseClass, score.joints);
    const result = { poseClass, confidence, score, advice, allProbs };
    latestResult = result;
    updateUI(result);
    updateAIHint(result);
  } catch (e) {
    console.error("Inference error:", e);
  }

  animFrameId = requestAnimationFrame(processFrame);
}

window.toggleCamera = async function () {
  const btn = document.getElementById("toggleBtn");
  if (cameraRunning) {
    cameraRunning = false;
    if (animFrameId) cancelAnimationFrame(animFrameId);
    video.srcObject?.getTracks().forEach(t => t.stop());
    video.srcObject = null;
    btn.textContent = "開啟攝影機";
    updateUI(null);
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } }
    });
    video.srcObject = stream;
    await video.play();
    cameraRunning = true;
    btn.textContent = "關閉攝影機";
    processFrame();
  } catch (e) {
    alert("無法開啟攝影機: " + e.message);
  }
};

// 初始化
video = document.getElementById("video");
canvas = document.getElementById("overlay");
ctx = canvas.getContext("2d");
initModels();
