
export type Detection = {
  classId: number;
  label: string;
  confidence: number;
  x: number;
  y: number;
  width: number;
  height: number;
};

export const COCO_CLASSES = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane',
  'bus', 'train', 'truck', 'boat', 'traffic light',
  'fire hydrant', 'stop sign', 'parking meter', 'bench',
  'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
  'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
  'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
  'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat',
  'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
  'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon',
  'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli',
  'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
  'couch', 'potted plant', 'bed', 'dining table', 'toilet',
  'TV', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
  'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
  'book', 'clock', 'vase', 'scissors', 'teddy bear',
  'hair drier', 'toothbrush'
];

const MODEL_SIZE = 320;
const PREDICTION_COUNT = 2100;
const CLASS_COUNT = 80;
const CONFIDENCE_THRESHOLD = 0.40;
const IOU_THRESHOLD = 0.45;

export function decodeYoloV8(
  outputBuffer: ArrayBuffer
): Detection[] {
  'worklet';

  const output = new Float32Array(outputBuffer);
  const candidates: Detection[] = [];

  for (let i = 0; i < PREDICTION_COUNT; i++) {
    const centerX = output[i];
    const centerY = output[PREDICTION_COUNT + i];
    const boxWidth = output[2 * PREDICTION_COUNT + i];
    const boxHeight = output[3 * PREDICTION_COUNT + i];

    let bestScore = 0;
    let bestClass = 0;

    for (let c = 0; c < CLASS_COUNT; c++) {
      const score =
        output[(4 + c) * PREDICTION_COUNT + i];

      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }

    if (bestScore < CONFIDENCE_THRESHOLD) {
      continue;
    }

    const x1 = Math.max(
      0,
      (centerX - boxWidth / 2) / MODEL_SIZE
    );

    const y1 = Math.max(
      0,
      (centerY - boxHeight / 2) / MODEL_SIZE
    );

    const x2 = Math.min(
      1,
      (centerX + boxWidth / 2) / MODEL_SIZE
    );

    const y2 = Math.min(
      1,
      (centerY + boxHeight / 2) / MODEL_SIZE
    );

    if (x2 <= x1 || y2 <= y1) {
      continue;
    }

    candidates.push({
      classId: bestClass,
      label: COCO_CLASSES[bestClass],
      confidence: bestScore,
      x: x1,
      y: y1,
      width: x2 - x1,
      height: y2 - y1
    });
  }

  candidates.sort(
    (a, b) => b.confidence - a.confidence
  );

  const selected: Detection[] = [];

  for (const candidate of candidates) {
    let suppressed = false;

    for (const existing of selected) {
      if (existing.classId !== candidate.classId) {
        continue;
      }

      const left = Math.max(existing.x, candidate.x);
      const top = Math.max(existing.y, candidate.y);
      const right = Math.min(
        existing.x + existing.width,
        candidate.x + candidate.width
      );
      const bottom = Math.min(
        existing.y + existing.height,
        candidate.y + candidate.height
      );

      const intersection =
        Math.max(0, right - left) *
        Math.max(0, bottom - top);

      const areaA =
        existing.width * existing.height;

      const areaB =
        candidate.width * candidate.height;

      const union = areaA + areaB - intersection;

      const iou = union > 0
        ? intersection / union
        : 0;

      if (iou > IOU_THRESHOLD) {
        suppressed = true;
        break;
      }
    }

    if (!suppressed) {
      selected.push(candidate);
    }

    if (selected.length >= 20) {
      break;
    }
  }

  return selected;
}
