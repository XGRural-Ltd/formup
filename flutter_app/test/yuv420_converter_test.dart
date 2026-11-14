import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:formup_mobile/yuv420_converter.dart';

void main() {
  test('converts padded YUV_420_888 planes to tightly packed NV21', () {
    final result = yuv420ToNv21(
      width: 4,
      height: 2,
      planes: [
        Uint8List.fromList([1, 2, 3, 4, 99, 5, 6, 7, 8]),
        Uint8List.fromList([10, 99, 11, 99]),
        Uint8List.fromList([20, 99, 21, 99]),
      ],
      bytesPerRow: [5, 4, 4],
      bytesPerPixel: [1, 2, 2],
    );

    expect(result, [1, 2, 3, 4, 5, 6, 7, 8, 20, 10, 21, 11]);
  });

  test('rejects incomplete YUV plane data', () {
    expect(
      () => yuv420ToNv21(
        width: 2,
        height: 2,
        planes: [
          Uint8List.fromList([1, 2, 3]),
          Uint8List.fromList([4]),
          Uint8List.fromList([5]),
        ],
        bytesPerRow: [2, 1, 1],
        bytesPerPixel: [1, 1, 1],
      ),
      throwsFormatException,
    );
  });
}
