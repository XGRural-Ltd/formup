import 'package:flutter_test/flutter_test.dart';
import 'package:formup_mobile/formup_analyzer.dart';

void main() {
  test('only the deadlift class counts as a positive detection', () {
    const deadlift = FormUpResult(label: 'deadlift', confidence: 0.91);
    const walking = FormUpResult(label: 'Walking', confidence: 0.88);
    const uncertain = FormUpResult(label: 'uncertain', confidence: 0.52);

    expect(deadlift.isDeadlift, isTrue);
    expect(walking.isDeadlift, isFalse);
    expect(uncertain.isDeadlift, isFalse);
  });
}
