
import React from 'react';
import {
  View,
  Text,
  Image,
  StyleSheet,
  TouchableOpacity,
} from 'react-native';

export default function App() {
  return (
    <View style={styles.container}>
      <Image
        source={require('./assets/images/logo.webp')}
        style={styles.logo}
        resizeMode="contain"
      />

      <Text style={styles.title}>AI My Eye</Text>

      <Text style={styles.subtitle}>
        Your AI-powered vision assistant.
      </Text>

      <TouchableOpacity
        style={styles.button}
        onPress={() => {}}
      >
        <Text style={styles.buttonText}>
          Camera Coming Soon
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
    backgroundColor: '#ffffff',
    justifyContent: 'center',
    alignItems: 'center',
    padding: 24,
  },
  logo: {
    width: 140,
    height: 140,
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
    padding: 16,
    borderRadius: 10,
    marginTop: 30,
  },
  buttonText: {
    color: '#ffffff',
    fontSize: 16,
    fontWeight: 'bold',
  },
  footer: {
    position: 'absolute',
    bottom: 30,
    color: '#888888',
    fontSize: 13,
  },
});
