
import React, { useEffect, useMemo, useState } from 'react';

import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  ActivityIndicator,
} from 'react-native';

import {
  Camera,
  useCameraDevice,
  useCameraPermission,
  useFrameProcessor,
  runAtTargetFps,
} from 'react-native-vision-camera';

import { useTensorflowModel } from 'react-native-fast-tflite';
import { NitroModules } from 'react-native-nitro-modules';
import { useResizePlugin } from 'vision-camera-resize-plugin';
import { Worklets } from 'react-native-worklets-core';

import {
  Detection,
  decodeYoloV8,
} from '../services/yolo';

const MODEL_SIZE = 320;
const PIXEL_COUNT = MODEL_SIZE * MODEL_SIZE;

type FrameOrientation =
  | 'portrait'
  | 'portrait-upside-down'
  | 'landscape-left'
  | 'landscape-right';

type FrameInfo = {
  width: number;
  height: number;
  orientation: FrameOrientation;
};

export default function HomeScreen() {
  const device = useCameraDevice('back');

  const {
    hasPermission,
    requestPermission,
  } = useCameraPermission();

  const [cameraActive, setCameraActive] = useState(false);

  const [detections, setDetections] = useState<Detection[]>([]);

  const [frameInfo, setFrameInfo] = useState<FrameInfo>({
    width: 0,
    height: 0,
    orientation: 'portrait',
  });

  const [previewSize, setPreviewSize] = useState({
    width: 0,
    height: 0,
  });

  const [processorError, setProcessorError] = useState('');

  const model = useTensorflowModel(
    require('../../assets/models/yolov8n.tflite'),
    []
  );

  const actualModel =
    model.state === 'loaded'
      ? model.model
      : undefined;

  const boxedModel = useMemo(
    () =>
      actualModel != null
        ? NitroModules.box(actualModel)
        : undefined,
    [actualModel]
  );

  const { resize } = useResizePlugin();

  useEffect(() => {
    if (!hasPermission) {
      requestPermission();
    }
  }, [hasPermission, requestPermission]);

  // Send results from the frame processor to the screen.
  const updateResults = Worklets.createRunOnJS(
    (
      items: Detection[],
      width: number,
      height: number,
      orientation: FrameOrientation,
      error: string
    ) => {
      setDetections(items);

      setFrameInfo({
        width,
        height,
        orientation,
      });

      setProcessorError(error);
    }
  );

  // Live YOLO object detection.
  const frameProcessor = useFrameProcessor(
    (frame) => {
      'worklet';

      if (boxedModel == null) {
        return;
      }

      runAtTargetFps(2, () => {
        'worklet';

        try {
          const tflite = boxedModel.unbox();

          const resized = resize(frame, {
            scale: {
              width: MODEL_SIZE,
              height: MODEL_SIZE,
            },
            pixelFormat: 'rgb',
            dataType: 'float32',
          });

          // Convert RGB HWC to NCHW.
          const chw = new Float32Array(
            3 * PIXEL_COUNT
          );

          for (let i = 0; i < PIXEL_COUNT; i++) {
            const sourceIndex = i * 3;

            chw[i] = resized[sourceIndex];

            chw[PIXEL_COUNT + i] =
              resized[sourceIndex + 1];

            chw[2 * PIXEL_COUNT + i] =
              resized[sourceIndex + 2];
          }

          const outputs = tflite.runSync([
            chw.buffer,
          ]);

          if (
            outputs.length === 0 ||
            outputs[0] == null
          ) {
            updateResults(
              [],
              frame.width,
              frame.height,
              frame.orientation,
              'The AI model returned no output.'
            );
            return;
          }

          const results = decodeYoloV8(
            outputs[0]
          );

          updateResults(
            results,
            frame.width,
            frame.height,
            frame.orientation,
            ''
          );

        } catch (error) {
          updateResults(
            [],
            frame.width,
            frame.height,
            frame.orientation,
            String(error)
          );
        }
      });
    },
    [boxedModel, resize, updateResults]
  );

  // Map each YOLO box from the square resized image
  // to the portrait camera preview.
  const getBoxStyle = (item: Detection) => {
    const W = frameInfo.width;
    const H = frameInfo.height;

    const viewW = previewSize.width;
    const viewH = previewSize.height;

    if (W <= 0 || H <= 0 || viewW <= 0 || viewH <= 0) {
      return null;
    }

    // Resize plugin uses a centered square crop.
    const cropSize = Math.min(W, H);

    const cropLeft = (W - cropSize) / 2;
    const cropTop = (H - cropSize) / 2;

    // Convert normalized model coordinates to frame pixels.
    const x1 = cropLeft + item.x * cropSize;
    const y1 = cropTop + item.y * cropSize;

    const x2 =
      cropLeft + (item.x + item.width) * cropSize;

    const y2 =
      cropTop + (item.y + item.height) * cropSize;

    // Convert frame coordinates to upright coordinates.
    const rotatePoint = (x: number, y: number) => {
      switch (frameInfo.orientation) {
        case 'landscape-right':
          return { x: H - y, y: x };

        case 'landscape-left':
          return { x: y, y: W - x };

        case 'portrait-upside-down':
          return { x: W - x, y: H - y };

        default:
          return { x, y };
      }
    };

    const points = [
      rotatePoint(x1, y1),
      rotatePoint(x2, y1),
      rotatePoint(x1, y2),
      rotatePoint(x2, y2),
    ];

    const xs = points.map(point => point.x);
    const ys = points.map(point => point.y);

    const left = Math.min(...xs);
    const right = Math.max(...xs);
    const top = Math.min(...ys);
    const bottom = Math.max(...ys);

    const rotated =
      frameInfo.orientation === 'landscape-left' ||
      frameInfo.orientation === 'landscape-right';

    const sourceW = rotated ? H : W;
    const sourceH = rotated ? W : H;

    // Camera preview uses cover scaling.
    const scale = Math.max(
      viewW / sourceW,
      viewH / sourceH
    );

    const offsetX =
      (sourceW * scale - viewW) / 2;

    const offsetY =
      (sourceH * scale - viewH) / 2;

    const rawLeft = left * scale - offsetX;
    const rawTop = top * scale - offsetY;

    const rawRight = right * scale - offsetX;
    const rawBottom = bottom * scale - offsetY;

    // Clip the rectangle to the visible preview.
    const clippedLeft = Math.max(0, rawLeft);
    const clippedTop = Math.max(0, rawTop);

    const clippedRight = Math.min(viewW, rawRight);
    const clippedBottom = Math.min(viewH, rawBottom);

    if (
      clippedRight <= clippedLeft ||
      clippedBottom <= clippedTop
    ) {
      return null;
    }

    return {
      left: clippedLeft,
      top: clippedTop,
      width: clippedRight - clippedLeft,
      height: clippedBottom - clippedTop,
    };
  };

  const startCamera = () => {
    setDetections([]);
    setProcessorError('');
    setCameraActive(true);
  };

  const stopCamera = () => {
    setCameraActive(false);
    setDetections([]);
    setProcessorError('');
  };

  if (!hasPermission) {
    return (
      <View style={styles.center}>
        <Text style={styles.title}>AI My Eye</Text>

        <Text style={styles.message}>
          Camera permission is required.
        </Text>

        <TouchableOpacity
          style={styles.button}
          onPress={requestPermission}
        >
          <Text style={styles.buttonText}>
            Allow Camera
          </Text>
        </TouchableOpacity>
      </View>
    );
  }

  if (model.state === 'error') {
    return (
      <View style={styles.center}>
        <Text style={styles.title}>
          Model loading failed
        </Text>

        <Text style={styles.message}>
          {model.error.message}
        </Text>
      </View>
    );
  }

  if (model.state !== 'loaded') {
    return (
      <View style={styles.center}>
        <ActivityIndicator
          size="large"
          color="#1565C0"
        />

        <Text style={styles.message}>
          Loading YOLO AI model...
        </Text>
      </View>
    );
  }

  if (!device) {
    return (
      <View style={styles.center}>
        <Text style={styles.message}>
          No back camera available.
        </Text>
      </View>
    );
  }

  return (
    <View
      style={styles.container}
      onLayout={(event) => {
        const { width, height } =
          event.nativeEvent.layout;

        setPreviewSize({ width, height });
      }}
    >
      {cameraActive ? (
        <>
          <Camera
            style={StyleSheet.absoluteFill}
            device={device}
            isActive={cameraActive}
            pixelFormat="yuv"
            resizeMode="cover"
            androidPreviewViewType="texture-view"
            frameProcessor={frameProcessor}
            onError={(error) => {
              setProcessorError(
                `${error.code}: ${error.message}`
              );
            }}
          />

          {/* Object boxes and labels */}
          <View
            pointerEvents="none"
            style={StyleSheet.absoluteFill}
          >
            {detections.map((item, index) => {
              const box = getBoxStyle(item);

              if (box == null) {
                return null;
              }

              return (
                <View
                  key={`${item.classId}-${index}`}
                  style={[
                    styles.detectionBox,
                    box,
                  ]}
                >
                  <View style={styles.boxLabel}>
                    <Text style={styles.boxLabelText}>
                      {item.label}{' '}
                      {(item.confidence * 100).toFixed(0)}%
                    </Text>
                  </View>
                </View>
              );
            })}
          </View>

          {/* Stop button */}
          <TouchableOpacity
            style={styles.stopButton}
            onPress={stopCamera}
          >
            <Text style={styles.stopButtonText}>
              STOP
            </Text>
          </TouchableOpacity>

          {/* Only show an error if processing fails. */}
          {processorError !== '' ? (
            <View style={styles.errorPanel}>
              <Text style={styles.errorText}>
                {processorError}
              </Text>
            </View>
          ) : null}
        </>
      ) : (
        <View style={styles.home}>
          <Text style={styles.title}>
            AI My Eye
          </Text>

          <Text style={styles.subtitle}>
            Offline Object Detection
          </Text>

          <TouchableOpacity
            style={styles.button}
            onPress={startCamera}
          >
            <Text style={styles.buttonText}>
              Start Object Detection
            </Text>
          </TouchableOpacity>
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#000000',
  },

  center: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    padding: 24,
    backgroundColor: '#FFFFFF',
  },

  home: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    backgroundColor: '#FFFFFF',
    padding: 24,
  },

  title: {
    fontSize: 30,
    fontWeight: 'bold',
    color: '#1565C0',
  },

  subtitle: {
    fontSize: 16,
    color: '#555555',
    marginTop: 12,
  },

  message: {
    marginTop: 16,
    fontSize: 16,
    color: '#333333',
    textAlign: 'center',
  },

  button: {
    backgroundColor: '#1565C0',
    paddingVertical: 15,
    paddingHorizontal: 25,
    borderRadius: 12,
    alignItems: 'center',
    marginTop: 20,
  },

  buttonText: {
    color: '#FFFFFF',
    fontWeight: 'bold',
    fontSize: 16,
  },

  detectionBox: {
    position: 'absolute',
    borderWidth: 3,
    borderColor: '#00FF00',
    borderRadius: 3,
    backgroundColor: 'rgba(0,255,0,0.04)',
    zIndex: 20,
    elevation: 20,
    overflow: 'visible',
  },

  boxLabel: {
    position: 'absolute',
    bottom: '100%',
    left: -3,
    backgroundColor: '#00A000',
    paddingHorizontal: 8,
    paddingVertical: 5,
    borderRadius: 4,
  },

  boxLabelText: {
    color: '#FFFFFF',
    fontSize: 14,
    fontWeight: 'bold',
    textTransform: 'capitalize',
  },

  stopButton: {
    position: 'absolute',
    top: 45,
    right: 18,
    backgroundColor: '#D32F2F',
    paddingHorizontal: 18,
    paddingVertical: 11,
    borderRadius: 10,
    zIndex: 30,
    elevation: 30,
  },

  stopButtonText: {
    color: '#FFFFFF',
    fontSize: 13,
    fontWeight: 'bold',
  },

  errorPanel: {
    position: 'absolute',
    bottom: 20,
    left: 15,
    right: 15,
    backgroundColor: '#990000',
    padding: 10,
    borderRadius: 8,
    zIndex: 40,
    elevation: 40,
  },

  errorText: {
    color: '#FFFFFF',
    fontSize: 12,
  },
});
