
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
} from 'react-native-vision-camera';

import {
  useTensorflowModel,
} from 'react-native-fast-tflite';

import { NitroModules } from 'react-native-nitro-modules';
import { Worklets } from 'react-native-worklets-core';
import { useResizePlugin } from 'vision-camera-resize-plugin';

import {
  decodeYoloV8,
  Detection,
} from '../services/yolo';

const MODEL_SIZE = 320;
const PIXELS = MODEL_SIZE * MODEL_SIZE;

export default function HomeScreen() {
  const device = useCameraDevice('back');

  const {
    hasPermission,
    requestPermission,
  } = useCameraPermission();

  const [cameraActive, setCameraActive] = useState(false);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [lastUpdated, setLastUpdated] = useState('');

  const model = useTensorflowModel(
    require('../../assets/models/yolov8n.tflite'),
    []
  );

  const actualModel =
    model.state === 'loaded' ? model.model : undefined;

  const boxedModel = useMemo(
    () => (
      actualModel
        ? NitroModules.box(actualModel)
        : undefined
    ),
    [actualModel]
  );

  const { resize } = useResizePlugin();

  const updateDetections = Worklets.createRunOnJS(
    (items: Detection[]) => {
      setDetections(items);
      setLastUpdated(new Date().toLocaleTimeString());
    }
  );

  const frameProcessor = useFrameProcessor(
    (frame) => {
      'worklet';

      if (boxedModel == null) {
        return;
      }

      const tflite = boxedModel.unbox();

      // Resize camera frame and convert RGB pixels
      // to normalized float32 values.
      const resized = resize(frame, {
        scale: {
          width: MODEL_SIZE,
          height: MODEL_SIZE,
        },
        pixelFormat: 'rgb',
        dataType: 'float32',
      });

      // The YOLO model expects NCHW:
      // [1, 3, 320, 320]
      // Resize plugin produces HWC:
      // [320, 320, 3]
      const chw = new Float32Array(3 * PIXELS);

      for (let i = 0; i < PIXELS; i++) {
        const source = i * 3;

        chw[i] = resized[source];
        chw[PIXELS + i] = resized[source + 1];
        chw[2 * PIXELS + i] = resized[source + 2];
      }

      const inputBuffer = chw.buffer.slice(
        chw.byteOffset,
        chw.byteOffset + chw.byteLength
      );

      // Run offline TensorFlow Lite inference.
      const outputs = tflite.runSync([inputBuffer]);

      if (outputs.length === 0) {
        return;
      }

      const results = decodeYoloV8(outputs[0]);

      updateDetections(results);
    },
    [boxedModel, resize, updateDetections]
  );

  useEffect(() => {
    if (!hasPermission) {
      requestPermission();
    }
  }, [hasPermission, requestPermission]);

  const closeCamera = () => {
    setCameraActive(false);
    setDetections([]);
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
            isActive={true}
            pixelFormat="yuv"
            fps={10}
            frameProcessorFps={3}
            frameProcessor={frameProcessor}
          />

          <View style={styles.topPanel}>
            <Text style={styles.panelTitle}>
              LIVE OBJECT DETECTION
            </Text>
            <Text style={styles.panelSubtitle}>
              YOLOv8n · Offline AI
            </Text>
          </View>

          <View style={styles.bottomPanel}>
            <Text style={styles.sectionTitle}>
              Detected objects ({detections.length})
            </Text>

            <ScrollView
              style={styles.detectionList}
              nestedScrollEnabled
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
                      {(item.confidence * 100).toFixed(1)}%
                    </Text>
                  </View>
                ))
              )}
            </ScrollView>

            <Text style={styles.timestamp}>
              {lastUpdated
                ? `Updated: ${lastUpdated}`
                : 'Waiting for first detection'}
            </Text>

            <TouchableOpacity
              style={styles.button}
              onPress={closeCamera}
            >
              <Text style={styles.buttonText}>
                Close Camera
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
            Live offline object detection
          </Text>

          <TouchableOpacity
            style={styles.button}
            onPress={() => setCameraActive(true)}
          >
            <Text style={styles.buttonText}>
              Start Detection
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

  topPanel: {
    position: 'absolute',
    top: 45,
    left: 15,
    right: 15,
    padding: 14,
    borderRadius: 12,
    backgroundColor: 'rgba(0,0,0,0.75)',
  },

  panelTitle: {
    color: '#FFFFFF',
    fontSize: 17,
    fontWeight: 'bold',
  },

  panelSubtitle: {
    color: '#BBBBBB',
    fontSize: 13,
    marginTop: 5,
  },

  bottomPanel: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    maxHeight: '45%',
    backgroundColor: 'rgba(0,0,0,0.88)',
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

  detectionList: {
    maxHeight: 140,
  },

  detectionItem: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingVertical: 9,
    borderBottomWidth: 1,
    borderBottomColor: '#444444',
  },

  objectName: {
    color: '#FFFFFF',
    fontSize: 16,
    textTransform: 'capitalize',
  },

  confidence: {
    color: '#81C784',
    fontSize: 15,
  },

  emptyText: {
    color: '#BBBBBB',
    paddingVertical: 15,
  },

  timestamp: {
    color: '#BBBBBB',
    fontSize: 12,
    marginTop: 10,
    marginBottom: 12,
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
