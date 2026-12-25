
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

  // Load YOLOv8n model locally.
  const model = useTensorflowModel(
    require('../../assets/models/yolov8n.tflite'),
    []
  );

  const actualModel =
    model.state === 'loaded'
      ? model.model
      : undefined;

  // VisionCamera v4 requires boxing the TFLite model.
  const boxedModel = useMemo(
    () =>
      actualModel != null
        ? NitroModules.box(actualModel)
        : undefined,
    [actualModel]
  );

  // Resize camera frames.
  const { resize } = useResizePlugin();

  useEffect(() => {
    if (!hasPermission) {
      requestPermission();
    }
  }, [hasPermission, requestPermission]);

  // Send results from the camera worklet to React Native.
  const updateResults = Worklets.createRunOnJS(
    (items: Detection[], message: string) => {
      setDetections(items);
      setInferenceStatus(message);
    }
  );

  // Live camera frame processor.
  const frameProcessor = useFrameProcessor(
    (frame) => {
      'worklet';

      if (boxedModel == null) {
        return;
      }

      // Run inference at 2 FPS to reduce phone workload.
      runAtTargetFps(2, () => {
        'worklet';

        try {
          // Recover the TFLite model inside the worklet.
          const tflite = boxedModel.unbox();

          // Convert camera image to 320x320 RGB float32.
          const resized = resize(frame, {
            scale: {
              width: MODEL_SIZE,
              height: MODEL_SIZE,
            },
            pixelFormat: 'rgb',
            dataType: 'float32',
          });

          // Convert HWC RGB data into NCHW format.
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

          // Run offline TensorFlow Lite inference.
          const outputs = tflite.runSync([
            chw.buffer,
          ]);

          if (outputs.length === 0 || outputs[0] == null) {
            updateResults(
              [],
              'Model returned no output.'
            );
            return;
          }

          // Decode YOLOv8 output.
          const results = decodeYoloV8(
            outputs[0]
          );

          updateResults(
            results,
            `Detection running. ${results.length} objects found.`
          );

        } catch (error) {
          updateResults(
            [],
            `Inference error: ${String(error)}`
          );
        }
      });
    },
    [boxedModel, resize, updateResults]
  );

  const startCamera = () => {
    setCameraError('');
    setDetections([]);
    setInferenceStatus('Starting object detection...');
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
    <View style={styles.container}>
      {cameraActive ? (
        <>
          <Camera
            style={StyleSheet.absoluteFill}
            device={device}
            isActive={cameraActive}
            pixelFormat="yuv"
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

          <View style={styles.topPanel}>
            <Text style={styles.panelTitle}>
              AI MY EYE - LIVE DETECTION
            </Text>

            <Text style={styles.panelSubtitle}>
              Camera: {cameraStatus}
            </Text>

            <Text style={styles.panelSubtitle}>
              AI: {inferenceStatus}
            </Text>

            {cameraError ? (
              <Text style={styles.errorText}>
                {cameraError}
              </Text>
            ) : null}
          </View>

          <View style={styles.bottomPanel}>
            <Text style={styles.sectionTitle}>
              Detected Objects ({detections.length})
            </Text>

            <ScrollView
              style={styles.detectionScroll}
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
                    <Text style={styles.objectName}>
                      {item.label}
                    </Text>

                    <Text style={styles.confidence}>
                      Confidence: {(item.confidence * 100).toFixed(1)}%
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
    top: 45,
    left: 15,
    right: 15,
    padding: 14,
    borderRadius: 12,
    backgroundColor: 'rgba(0,0,0,0.85)',
  },

  panelTitle: {
    color: '#FFFFFF',
    fontSize: 17,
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

  bottomPanel: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    maxHeight: '45%',
    backgroundColor: 'rgba(0,0,0,0.90)',
    padding: 16,
    borderTopLeftRadius: 20,
    borderTopRightRadius: 20,
  },

  sectionTitle: {
    color: '#FFFFFF',
    fontSize: 17,
    fontWeight: 'bold',
    marginBottom: 10,
  },

  detectionScroll: {
    maxHeight: 180,
  },

  detectionItem: {
    paddingVertical: 8,
    borderBottomWidth: 1,
    borderBottomColor: '#444444',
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

  emptyText: {
    color: '#BBBBBB',
    paddingVertical: 15,
  },

  button: {
    backgroundColor: '#1565C0',
    paddingVertical: 15,
    paddingHorizontal: 25,
    borderRadius: 12,
    alignItems: 'center',
    marginTop: 16,
  },

  buttonText: {
    color: '#FFFFFF',
    fontWeight: 'bold',
    fontSize: 16,
  },
});
