# FormUp para Android

App Flutter para identificar deadlift em tempo real com a câmera do aparelho.
A pose é detectada pelo Google ML Kit e a classificação temporal usa o GRU
TensorFlow Lite incluído nos assets. A análise roda localmente; não há banco de
dados, API ou envio/gravação do vídeo.

## Requisitos

- Flutter 3.29 ou superior e Android SDK 36.
- Android 8.0 (API 26) ou superior.
- Câmera no aparelho; conceda a permissão solicitada ao abrir o app.

## Executar

```bash
flutter pub get
flutter run
```

Mantenha o corpo inteiro visível, de preferência em vista lateral. O app precisa
de 25 quadros de pose para iniciar a classificação.

## Dependências principais

- `camera`: captura do fluxo de imagens Android.
- `google_mlkit_pose_detection`: detecção de pose em tempo real no aparelho.
- `tflite_flutter`: inferência do modelo GRU TensorFlow Lite.

Para recriar `assets/models/` a partir do modelo Python treinado, execute
`python export_tflite_model.py` na raiz do repositório. A exportação valida os
resultados do GRU expandido contra o modelo Keras e o interpretador TFLite.
