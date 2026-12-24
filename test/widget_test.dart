
import 'package:flutter_test/flutter_test.dart';
import 'package:ai_my_eye/main.dart';

void main() {
  testWidgets('AI My Eye home screen loads', (tester) async {
    await tester.pumpWidget(const AIMyEyeApp());

    expect(find.text('AI My Eye'), findsWidgets);
    expect(
      find.text('Your AI-powered vision assistant.'),
      findsOneWidget,
    );
  });
}
