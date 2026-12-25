
import React, { useEffect, useMemo, useState } from 'react';

import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  ActivityIndicator,
  useWindowDimensions,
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

  const { width: screenWidth, height: screenHeight } =
    useWindowDimensions();

  const [cameraActive, setCameraActive] = useState(false);

  const [detections, setDetections] = useState<Detection[]>([]);

  const [cameraStatus, setCameraStatus] = useState(
    'Waiting for camera...'
  );

  const [cameraError, setCameraError] = useState('');

  const [inferenceStatus, setInferenceStatus] = useState(
    'Waiting for detection...'
  );

  // Load the offline YOLOv8n model.
  const model = useTensorflowModel(
    require('../../assets/models/yolov8n.tflite'),
    []
  );

  const actualModel =
    model.state === 'loaded'
      ? model.model
      : undefined;

  // Prepare the model for VisionCamera.
  const boxedModel = useMemo(
    () =>
      actualModel != null
        ? NitroModules.box(actualModel)
        : undefined,
    [actualModel]
  );

  // Camera image resize plugin.
  const { resize } = useResizePlugin();

  useEffect(() => {
    if (!hasPermission) {
      requestPermission();
    }
  }, [hasPermission, requestPermission]);

  // Send detection results to React Native.
  const updateResults = Worklets.createRunOnJS(
    (items: Detection[], message: string) => {
      setDetections(items);
      setInferenceStatus(message);
    }
  );

  // YOLO live frame processor.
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

          // Resize frame to 320 x 320 RGB float32.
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

          // Run offline inference.
          const outputs = tflite.runSync([
            chw.buffer,
          ]);

          if (
            outputs.length === 0 ||
            outputs[0] == null
          ) {
            updateResults(
              [],
              'Model returned no output.'
            );
            return;
          }

          // Decode YOLO predictions.
          const results = decodeYoloV8(
            outputs[0]
          );

          updateResults(
            results,
            `Detection active: ${results.length} objects found.`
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
    <View style={styles.container}>
      {cameraActive ? (
        <>
          {/* Live camera preview */}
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
                  {
                    left: item.x * screenWidth,
                    top: item.y * screenHeight,
                    width: item.width * screenWidth,
                    height: item.height * screenHeight,
                  },
                ]}
              >
                <View style={styles.boxLabel}>
                  <Text style={styles.boxLabelText}>
                    {item.label} {' '}
                    {(item.confidence * 100).toFixed(0)}%
                  </Text>
                </View>
              </View>
            ))}
          </View>

          {/* Top information panel */}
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

          {/* Bottom control panel */}
          <View style={styles.bottomPanel}>
            <Text style={styles.sectionTitle}>
              LIVE OBJECT DETECTION
            </Text>

            <Text style={styles.emptyText}>
              {detections.length > 0
                ? `${detections.length} objects detected. Green boxes show their locations.`
                : 'Looking for objects...'}
            </Text>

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
    zIndex: 10,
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

  // Green bounding rectangle.
  detectionBox: {
    position: 'absolute',
    borderWidth: 3,
    borderColor: '#00FF00',
    borderRadius: 3,
    zIndex: 5,
  },

  // Object name and confidence label.
  boxLabel: {
    position: 'absolute',
    top: 0,
    left: 0,
    backgroundColor: '#00AA00',
    paddingHorizontal: 7,
    paddingVertical: 4,
    borderRadius: 3,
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
    backgroundColor: 'rgba(0,0,0,0.90)',
    padding: 16,
    borderTopLeftRadius: 20,
    borderTopRightRadius: 20,
    zIndex: 10,
  },

  sectionTitle: {
    color: '#FFFFFF',
    fontSize: 17,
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
    marginTop: 16,
  },

  buttonText: {
    color: '#FFFFFF',
    fontWeight: 'bold',
    fontSize: 16,
  },
});
