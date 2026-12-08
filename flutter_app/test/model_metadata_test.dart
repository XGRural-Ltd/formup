import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:formup_mobile/formup_analyzer.dart';

void main() {
  test('bundled model metadata satisfies the app contract', () async {
    final metadata = jsonDecode(
      await File('assets/models/classifier_metadata.json').readAsString(),
    ) as Map<String, dynamic>;

    final contract = FormUpModelContract.fromJson(metadata);

    expect(contract.sequenceLength, 25);
    expect(contract.featureCount, 21);
    expect(contract.sampleFps, 6);
    expect(contract.deadliftClassIndex, isNotNull);
    expect(contract.labels.length, greaterThanOrEqualTo(2));
    expect(
      contract.labels.values.map((value) => value.toLowerCase()),
      contains('deadlift'),
    );
    expect(contract.deadliftProbabilityThreshold, inInclusiveRange(0, 1));
  });
}
