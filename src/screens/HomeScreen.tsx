
import React, { useEffect, useState } from 'react';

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
} from 'react-native-vision-camera';

import { useTensorflowModel } from 'react-native-fast-tflite';

export default function HomeScreen() {
  const device = useCameraDevice('back');

  const {
    hasPermission,
    requestPermission,
  } = useCameraPermission();

  const [cameraActive, setCameraActive] = useState(false);

  const [cameraStatus, setCameraStatus] = useState(
    'Waiting for camera...'
  );

  const [cameraError, setCameraError] = useState('');

  const model = useTensorflowModel(
    require('../../assets/models/yolov8n.tflite'),
    []
  );

  useEffect(() => {
    if (!hasPermission) {
      requestPermission();
    }
  }, [hasPermission, requestPermission]);

  const modelInfo =
    model.state === 'loaded'
      ? {
          inputs: model.model.inputs.map((tensor) => ({
            name: tensor.name,
            shape: tensor.shape,
            dataType: tensor.dataType,
          })),

          outputs: model.model.outputs.map((tensor) => ({
            name: tensor.name,
            shape: tensor.shape,
            dataType: tensor.dataType,
          })),
        }
      : null;

  const startCamera = () => {
    setCameraError('');
    setCameraStatus('Starting camera...');
    setCameraActive(true);
  };

  const closeCamera = () => {
    setCameraActive(false);
    setCameraStatus('Camera stopped');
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
              YOLO MODEL DIAGNOSTICS
            </Text>

            <Text style={styles.panelSubtitle}>
              Camera: {cameraStatus}
            </Text>

            {cameraError ? (
              <Text style={styles.errorText}>
                {cameraError}
              </Text>
            ) : null}

            <Text style={styles.panelSubtitle}>
              Model loaded successfully.
            </Text>

            <Text style={styles.panelSubtitle}>
              Live object detection is not enabled yet.
            </Text>
          </View>

          <View style={styles.bottomPanel}>
            <Text style={styles.sectionTitle}>
              Model Input Information
            </Text>

            <ScrollView style={styles.infoScroll}>
              <Text style={styles.infoText}>
                {JSON.stringify(modelInfo, null, 2)}
              </Text>
            </ScrollView>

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
        <ScrollView contentContainerStyle={styles.home}>
          <Text style={styles.title}>
            AI My Eye
          </Text>

          <Text style={styles.subtitle}>
            Offline YOLOv8n model
          </Text>

          <Text style={styles.success}>
            Model loaded successfully
          </Text>

          <Text style={styles.infoText}>
            {JSON.stringify(modelInfo, null, 2)}
          </Text>

          <TouchableOpacity
            style={styles.button}
            onPress={startCamera}
          >
            <Text style={styles.buttonText}>
              Start Camera Test
            </Text>
          </TouchableOpacity>
        </ScrollView>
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
    flexGrow: 1,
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
    color: '#BBBBBB',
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
    height: '55%',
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

  infoScroll: {
    flex: 1,
  },

  infoText: {
    color: '#333333',
    fontSize: 12,
    marginTop: 16,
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
