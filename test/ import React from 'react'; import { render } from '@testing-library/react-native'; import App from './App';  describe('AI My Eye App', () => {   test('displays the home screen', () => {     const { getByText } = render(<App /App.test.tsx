
import React from 'react';
import { render } from '@testing-library/react-native';
import App from './App';

describe('AI My Eye App', () => {
  test('displays the home screen', () => {
    const { getByText } = render(<App />);

    expect(getByText('AI My Eye')).toBeTruthy();

    expect(
      getByText('Your AI-powered vision assistant.')
    ).toBeTruthy();

    expect(
      getByText('Camera Coming Soon')
    ).toBeTruthy();
  });
});
