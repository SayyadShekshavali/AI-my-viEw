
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

type FrameInfo = {
  width: number;
  height: number;
  orientation:
    | 'portrait'
    | 'portrait-upside-down'
    | 'landscape-left'
    | 'landscape-right';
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

  const [cameraError, setCameraError] = useState('');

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

  const updateResults = Worklets.createRunOnJS(
    (
      items: Detection[],
      width: number,
      height: number,
      orientation: FrameInfo['orientation']
    ) => {
      setDetections(items);
      setFrameInfo({
        width,
        height,
        orientation,
      });
    }
  );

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
              frame.orientation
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
            frame.orientation
          );

        } catch (error) {
          updateResults(
            [],
            frame.width,
            frame.height,
            frame.orientation
          );
        }
      });
    },
    [boxedModel, resize, updateResults]
  );

  // Convert model coordinates into portrait preview coordinates.
  const getBoxStyle = (item: Detection) => {
    const W = frameInfo.width;
    const H = frameInfo.height;

    const viewW = previewSize.width;
    const viewH = previewSize.height;

    if (!W || !H || !viewW || !viewH) {
      return {
        left: 0,
        top: 0,
        width: 0,
        height: 0,
      };
    }

    // The resize plugin center-crops the frame to a square.
    const cropSize = Math.min(W, H);

    const cropLeft = (W - cropSize) / 2;
    const cropTop = (H - cropSize) / 2;

    // Convert normalized YOLO coordinates to frame coordinates.
    const x1 = cropLeft + item.x * cropSize;
    const y1 = cropTop + item.y * cropSize;
    const x2 = x1 + item.width * cropSize;
    const y2 = y1 + item.height * cropSize;

    // Rotate all four corners into portrait orientation.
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

    const xs = points.map((point) => point.x);
    const ys = points.map((point) => point.y);

    const left = Math.min(...xs);
    const top = Math.min(...ys);
    const right = Math.max(...xs);
    const bottom = Math.max(...ys);

    const rotated =
      frameInfo.orientation === 'landscape-left' ||
      frameInfo.orientation === 'landscape-right';

    const sourceW = rotated ? H : W;
    const sourceH = rotated ? W : H;

    // Match the camera preview's center-crop / cover scaling.
    const scale = Math.max(
      viewW / sourceW,
      viewH / sourceH
    );

    const offsetX = (sourceW * scale - viewW) / 2;
    const offsetY = (sourceH * scale - viewH) / 2;

    const boxLeft = left * scale - offsetX;
    const boxTop = top * scale - offsetY;
    const boxWidth = (right - left) * scale;
    const boxHeight = (bottom - top) * scale;

    return {
      left: boxLeft,
      top: boxTop,
      width: boxWidth,
      height: boxHeight,
    };
  };

  const startCamera = () => {
    setCameraError('');
    setDetections([]);
    setCameraActive(true);
  };

  const closeCamera = () => {
    setCameraActive(false);
    setDetections([]);
    setCameraError('');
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
            androidPreviewViewType="texture-view"
            frameProcessor={frameProcessor}
            onError={(error) => {
              setCameraError(
                `${error.code}: ${error.message}`
              );
            }}
          />

          {/* Draw only object boxes and labels. */}
          <View
            pointerEvents="none"
            style={StyleSheet.absoluteFill}
          >
            {detections.map((item, index) => {
              const box = getBoxStyle(item);

              if (
                box.width <= 1 ||
                box.height <= 1 ||
                box.left + box.width < 0 ||
                box.top + box.height < 0 ||
                box.left > previewSize.width ||
                box.top > previewSize.height
              ) {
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
                  <View
                    style={[
                      styles.boxLabel,
                      {
                        top: box.top < 30 ? 0 : -29,
                      },
                    ]}
                  >
                    <Text style={styles.boxLabelText}>
                      {item.label}{' '}
                      {(item.confidence * 100).toFixed(0)}%
                    </Text>
                  </View>
                </View>
              );
            })}
          </View>

          {/* Small stop button, no bottom panel. */}
          <TouchableOpacity
            style={styles.stopButton}
            onPress={closeCamera}
          >
            <Text style={styles.stopButtonText}>
              STOP
            </Text>
          </TouchableOpacity>

          {cameraError ? (
            <View style={styles.errorPanel}>
              <Text style={styles.errorText}>
                {cameraError}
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
            Offline YOLOv8n Object Detection
          </Text>

          <Text style={styles.success}>
            AI model loaded successfully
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
    textAlign: 'center',
  },

  success: {
    color: '#16803C',
    fontSize: 16,
    fontWeight: 'bold',
    marginTop: 20,
  },

  message: {
    marginTop: 16,
    fontSize: 16,
    color: '#333333',
    textAlign: 'center',
  },

  detectionBox: {
    position: 'absolute',
    borderWidth: 3,
    borderColor: '#00FF00',
    backgroundColor: 'rgba(0,255,0,0.04)',
    borderRadius: 3,
    zIndex: 20,
    elevation: 20,
    overflow: 'visible',
  },

  boxLabel: {
    position: 'absolute',
    left: -3,
    backgroundColor: '#00AA00',
    paddingHorizontal: 8,
    paddingVertical: 5,
    borderRadius: 4,
    minWidth: 65,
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
  },

  errorText: {
    color: '#FFFFFF',
    fontSize: 12,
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
});
