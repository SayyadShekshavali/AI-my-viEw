
import React, { useEffect, useMemo, useState } from 'react';

import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  ActivityIndicator,
  ScrollView,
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

type FrameSize = {
  width: number;
  height: number;
};

export default function HomeScreen() {
  const device = useCameraDevice('back');

  const {
    hasPermission,
    requestPermission,
  } = useCameraPermission();

  const [cameraActive, setCameraActive] = useState(false);
  const [detections, setDetections] = useState<Detection[]>([]);

  const [cameraStatus, setCameraStatus] = useState(
    'Waiting for camera...'
  );

  const [cameraError, setCameraError] = useState('');

  const [inferenceStatus, setInferenceStatus] = useState(
    'Waiting for detection...'
  );

  const [previewSize, setPreviewSize] = useState<FrameSize>({
    width: 0,
    height: 0,
  });

  const [frameSize, setFrameSize] = useState<FrameSize>({
    width: 0,
    height: 0,
  });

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

  // Send detections and original frame dimensions to React Native.
  const updateResults = Worklets.createRunOnJS(
    (
      items: Detection[],
      message: string,
      width: number,
      height: number
    ) => {
      setDetections(items);
      setInferenceStatus(message);
      setFrameSize({ width, height });
    }
  );

  // YOLO frame processor.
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

          // Convert RGB HWC into NCHW.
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
              'Model returned no output.',
              frame.width,
              frame.height
            );
            return;
          }

          const results = decodeYoloV8(
            outputs[0]
          );

          updateResults(
            results,
            `Detection active: ${results.length} objects found.`,
            frame.width,
            frame.height
          );

        } catch (error) {
          updateResults(
            [],
            `Inference error: ${String(error)}`,
            frame.width,
            frame.height
          );
        }
      });
    },
    [boxedModel, resize, updateResults]
  );

  // Map model boxes from the square center-cropped image
  // onto the camera preview using center-crop/cover geometry.
  const getBoxStyle = (item: Detection) => {
    const viewW = previewSize.width;
    const viewH = previewSize.height;
    const sourceW = frameSize.width;
    const sourceH = frameSize.height;

    if (
      viewW <= 0 ||
      viewH <= 0 ||
      sourceW <= 0 ||
      sourceH <= 0
    ) {
      return {
        left: item.x * viewW,
        top: item.y * viewH,
        width: item.width * viewW,
        height: item.height * viewH,
      };
    }

    // Resize plugin center-crops the source to a square.
    const cropSize = Math.min(sourceW, sourceH);

    const cropLeft = (sourceW - cropSize) / 2;
    const cropTop = (sourceH - cropSize) / 2;

    // Camera preview uses a cover-style center crop.
    const scale = Math.max(
      viewW / sourceW,
      viewH / sourceH
    );

    const offsetX = (sourceW * scale - viewW) / 2;
    const offsetY = (sourceH * scale - viewH) / 2;

    return {
      left:
        (cropLeft + item.x * cropSize) * scale -
        offsetX,

      top:
        (cropTop + item.y * cropSize) * scale -
        offsetY,

      width: item.width * cropSize * scale,
      height: item.height * cropSize * scale,
    };
  };

  const startCamera = () => {
    setCameraError('');
    setDetections([]);
    setInferenceStatus('Starting detection...');
    setCameraStatus('Starting camera...');
    setCameraActive(true);
  };

  const closeCamera = () => {
    setCameraActive(false);
    setDetections([]);
    setCameraStatus('Camera stopped');
    setInferenceStatus('Detection stopped');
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
        const { width, height } = event.nativeEvent.layout;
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
            onInitialized={() => {
              setCameraStatus('Camera initialized');
            }}
            onStarted={() => {
              setCameraStatus('Camera started');
            }}
            onStopped={() => {
              setCameraStatus('Camera stopped');
            }}
            onError={(error) => {
              setCameraStatus('Camera error');
              setCameraError(
                `${error.code}: ${error.message}`
              );
            }}
          />

          {/* Object bounding boxes and labels */}
          <View
            pointerEvents="none"
            style={StyleSheet.absoluteFill}
          >
            {detections.map((item, index) => (
              <View
                key={`${item.classId}-${index}`}
                style={[
                  styles.detectionBox,
                  getBoxStyle(item),
                ]}
              >
                <View style={styles.boxLabel}>
                  <Text style={styles.boxLabelText}>
                    {item.label}{' '}
                    {(item.confidence * 100).toFixed(0)}%
                  </Text>
                </View>
              </View>
            ))}
          </View>

          {/* Camera status */}
          <View style={styles.topPanel}>
            <Text style={styles.panelTitle}>
              AI MY EYE
            </Text>

            <Text style={styles.panelSubtitle}>
              Camera: {cameraStatus}
            </Text>

            <Text style={styles.panelSubtitle}>
              {inferenceStatus}
            </Text>

            {cameraError ? (
              <Text style={styles.errorText}>
                {cameraError}
              </Text>
            ) : null}
          </View>

          {/* Detection names and scores */}
          <View style={styles.bottomPanel}>
            <Text style={styles.sectionTitle}>
              LIVE OBJECT DETECTION
            </Text>

            <Text style={styles.countText}>
              {detections.length} objects detected
            </Text>

            <ScrollView
              style={styles.detectionList}
              contentContainerStyle={styles.detectionListContent}
            >
              {detections.length === 0 ? (
                <Text style={styles.emptyText}>
                  Looking for objects...
                </Text>
              ) : (
                detections.map((item, index) => (
                  <View
                    key={`${item.classId}-${index}`}
                    style={styles.detectionItem}
                  >
                    <View style={styles.objectDetails}>
                      <Text style={styles.objectName}>
                        {item.label}
                      </Text>

                      <Text style={styles.confidence}>
                        Confidence: {(item.confidence * 100).toFixed(1)}%
                      </Text>
                    </View>

                    <Text style={styles.objectNumber}>
                      #{index + 1}
                    </Text>
                  </View>
                ))
              )}
            </ScrollView>

            <TouchableOpacity
              style={styles.button}
              onPress={closeCamera}
            >
              <Text style={styles.buttonText}>
                Stop Detection
              </Text>
            </TouchableOpacity>
          </View>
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

  topPanel: {
    position: 'absolute',
    top: 12,
    left: 15,
    right: 15,
    padding: 14,
    borderRadius: 12,
    backgroundColor: 'rgba(0,0,0,0.85)',
    zIndex: 10,
    elevation: 10,
  },

  panelTitle: {
    color: '#FFFFFF',
    fontSize: 18,
    fontWeight: 'bold',
  },

  panelSubtitle: {
    color: '#DDDDDD',
    fontSize: 13,
    marginTop: 7,
  },

  errorText: {
    color: '#FF7777',
    fontSize: 13,
    marginTop: 8,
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
    bottom: '100%',
    left: -3,
    backgroundColor: '#00AA00',
    paddingHorizontal: 8,
    paddingVertical: 5,
    borderRadius: 4,
    minWidth: 65,
  },

  boxLabelText: {
    color: '#FFFFFF',
    fontSize: 13,
    fontWeight: 'bold',
    textTransform: 'capitalize',
  },

  bottomPanel: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    maxHeight: '45%',
    backgroundColor: 'rgba(0,0,0,0.92)',
    padding: 16,
    borderTopLeftRadius: 20,
    borderTopRightRadius: 20,
    zIndex: 10,
    elevation: 10,
  },

  sectionTitle: {
    color: '#FFFFFF',
    fontSize: 17,
    fontWeight: 'bold',
  },

  countText: {
    color: '#BBBBBB',
    fontSize: 14,
    marginTop: 8,
  },

  detectionList: {
    flexGrow: 0,
    maxHeight: 160,
    marginTop: 8,
  },

  detectionListContent: {
    paddingBottom: 5,
  },

  detectionItem: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingVertical: 9,
    borderBottomWidth: 1,
    borderBottomColor: '#444444',
  },

  objectDetails: {
    flex: 1,
  },

  objectName: {
    color: '#FFFFFF',
    fontSize: 16,
    fontWeight: 'bold',
    textTransform: 'capitalize',
  },

  confidence: {
    color: '#BBBBBB',
    fontSize: 12,
    marginTop: 3,
  },

  objectNumber: {
    color: '#00FF00',
    fontSize: 14,
    fontWeight: 'bold',
  },

  emptyText: {
    color: '#BBBBBB',
    paddingVertical: 12,
  },

  button: {
    backgroundColor: '#1565C0',
    paddingVertical: 15,
    paddingHorizontal: 25,
    borderRadius: 12,
    alignItems: 'center',
    marginTop: 12,
  },

  buttonText: {
    color: '#FFFFFF',
    fontWeight: 'bold',
    fontSize: 16,
  },
});
