
import React, { useRef, useState } from 'react';

import {
  View,
  Text,
  Image,
  StyleSheet,
  TouchableOpacity,
  ActivityIndicator,
  Alert,
} from 'react-native';

import {
  CameraView,
  useCameraPermissions,
} from 'expo-camera';

export default function HomeScreen() {
  const [permission, requestPermission] =
    useCameraPermissions();

  const [cameraOpen, setCameraOpen] = useState(false);
  const [photoUri, setPhotoUri] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const cameraRef = useRef<CameraView>(null);

  const openCamera = async () => {
    if (permission?.granted) {
      setCameraOpen(true);
      return;
    }

    const result = await requestPermission();

    if (result.granted) {
      setCameraOpen(true);
    } else {
      Alert.alert(
        'Camera permission required',
        'Please allow camera access in your phone settings to use AI My Eye.'
      );
    }
  };

  const capturePhoto = async () => {
    if (!cameraRef.current || loading) {
      return;
    }

    try {
      setLoading(true);

      const photo = await cameraRef.current.takePictureAsync({
        quality: 0.7,
      });

      if (photo?.uri) {
        setPhotoUri(photo.uri);
      }
    } catch (error) {
      Alert.alert(
        'Camera error',
        'Unable to capture the photo. Please try again.'
      );
    } finally {
      setLoading(false);
    }
  };

  const closeCamera = () => {
    setCameraOpen(false);
    setPhotoUri(null);
  };

  if (!permission) {
    return (
      <View style={styles.center}>
        <ActivityIndicator size="large" color="#1565C0" />
        <Text style={styles.message}>
          Loading camera permission...
        </Text>
      </View>
    );
  }

  if (cameraOpen) {
    return (
      <View style={styles.cameraContainer}>
        {photoUri ? (
          <Image
            source={{ uri: photoUri }}
            style={styles.preview}
            resizeMode="contain"
            accessibilityLabel="Captured photograph"
          />
        ) : (
          <CameraView
            ref={cameraRef}
            style={styles.camera}
            facing="back"
          />
        )}

        <View style={styles.cameraControls}>
          <TouchableOpacity
            style={styles.secondaryButton}
            onPress={closeCamera}
            accessibilityRole="button"
            accessibilityLabel="Close camera"
          >
            <Text style={styles.buttonText}>Close</Text>
          </TouchableOpacity>

          {photoUri ? (
            <TouchableOpacity
              style={styles.captureButton}
              onPress={() => setPhotoUri(null)}
              accessibilityRole="button"
              accessibilityLabel="Take another photo"
            >
              <Text style={styles.buttonText}>Retake</Text>
            </TouchableOpacity>
          ) : (
            <TouchableOpacity
              style={styles.captureButton}
              onPress={capturePhoto}
              disabled={loading}
              accessibilityRole="button"
              accessibilityLabel="Capture photograph"
            >
              {loading ? (
                <ActivityIndicator color="#FFFFFF" />
              ) : (
                <Text style={styles.buttonText}>Capture</Text>
              )}
            </TouchableOpacity>
          )}
        </View>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      <Image
        source={require('../../assets/images/logo.webp')}
        style={styles.logo}
        resizeMode="contain"
        accessibilityLabel="AI My Eye logo"
      />

      <Text style={styles.title}>AI My Eye</Text>

      <Text style={styles.subtitle}>
        Your AI-powered vision assistant.
      </Text>

      <TouchableOpacity
        style={styles.button}
        onPress={openCamera}
        accessibilityRole="button"
        accessibilityLabel="Open camera"
      >
        <Text style={styles.buttonText}>
          Open Camera
        </Text>
      </TouchableOpacity>

      <Text style={styles.footer}>
        Empowering vision through AI
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#FFFFFF',
    justifyContent: 'center',
    alignItems: 'center',
    padding: 24,
  },

  center: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    backgroundColor: '#FFFFFF',
  },

  cameraContainer: {
    flex: 1,
    backgroundColor: '#000000',
  },

  camera: {
    flex: 1,
  },

  preview: {
    flex: 1,
    width: '100%',
  },

  cameraControls: {
    flexDirection: 'row',
    justifyContent: 'space-around',
    alignItems: 'center',
    padding: 20,
    backgroundColor: '#111111',
  },

  logo: {
    width: 150,
    height: 150,
  },

  title: {
    fontSize: 30,
    fontWeight: 'bold',
    color: '#1565C0',
    marginTop: 20,
  },

  subtitle: {
    fontSize: 16,
    color: '#555555',
    marginTop: 10,
    textAlign: 'center',
  },

  button: {
    backgroundColor: '#1565C0',
    paddingVertical: 16,
    paddingHorizontal: 30,
    borderRadius: 12,
    marginTop: 30,
  },

  captureButton: {
    backgroundColor: '#1565C0',
    paddingVertical: 15,
    paddingHorizontal: 28,
    borderRadius: 12,
    minWidth: 120,
    alignItems: 'center',
  },

  secondaryButton: {
    backgroundColor: '#444444',
    paddingVertical: 15,
    paddingHorizontal: 28,
    borderRadius: 12,
  },

  buttonText: {
    color: '#FFFFFF',
    fontSize: 17,
    fontWeight: 'bold',
  },

  message: {
    marginTop: 12,
    fontSize: 16,
  },

  footer: {
    position: 'absolute',
    bottom: 30,
    color: '#888888',
    fontSize: 13,
  },
});
