import 'dart:typed_data';

Uint8List yuv420ToNv21({
  required int width,
  required int height,
  required List<Uint8List> planes,
  required List<int> bytesPerRow,
  required List<int> bytesPerPixel,
}) {
  if (width <= 0 ||
      height <= 0 ||
      planes.length != 3 ||
      bytesPerRow.length != 3 ||
      bytesPerPixel.length != 3) {
    throw const FormatException('Invalid YUV_420_888 image planes.');
  }

  final chromaWidth = (width + 1) ~/ 2;
  final chromaHeight = (height + 1) ~/ 2;
  final nv21 = Uint8List(width * height + chromaWidth * chromaHeight * 2);

  void copyPlane({
    required int planeIndex,
    required int planeWidth,
    required int planeHeight,
    required int destinationOffset,
    required int destinationStride,
  }) {
    final plane = planes[planeIndex];
    final rowStride = bytesPerRow[planeIndex];
    final pixelStride = bytesPerPixel[planeIndex];
    if (rowStride <= 0 || pixelStride <= 0) {
      throw const FormatException('Invalid YUV plane stride.');
    }

    for (var row = 0; row < planeHeight; row++) {
      for (var column = 0; column < planeWidth; column++) {
        final sourceIndex = row * rowStride + column * pixelStride;
        if (sourceIndex >= plane.length) {
          throw const FormatException('YUV plane data is incomplete.');
        }
        nv21[destinationOffset + row * destinationStride + column] =
            plane[sourceIndex];
      }
    }
  }

  copyPlane(
    planeIndex: 0,
    planeWidth: width,
    planeHeight: height,
    destinationOffset: 0,
    destinationStride: width,
  );

  final uPlane = planes[1];
  final vPlane = planes[2];
  final uRowStride = bytesPerRow[1];
  final vRowStride = bytesPerRow[2];
  final uPixelStride = bytesPerPixel[1];
  final vPixelStride = bytesPerPixel[2];
  if (uRowStride <= 0 ||
      vRowStride <= 0 ||
      uPixelStride <= 0 ||
      vPixelStride <= 0) {
    throw const FormatException('Invalid YUV plane stride.');
  }

  final chromaOffset = width * height;
  for (var row = 0; row < chromaHeight; row++) {
    for (var column = 0; column < chromaWidth; column++) {
      final uIndex = row * uRowStride + column * uPixelStride;
      final vIndex = row * vRowStride + column * vPixelStride;
      if (uIndex >= uPlane.length || vIndex >= vPlane.length) {
        throw const FormatException('YUV chroma plane data is incomplete.');
      }
      final destinationIndex =
          chromaOffset + row * chromaWidth * 2 + column * 2;
      nv21[destinationIndex] = vPlane[vIndex];
      nv21[destinationIndex + 1] = uPlane[uIndex];
    }
  }

  return nv21;
}
