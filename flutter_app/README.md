# FormUp para Android

App Flutter para analisar a execução de deadlift em um vídeo gravado com a câmera
do aparelho. Depois da gravação, o Google ML Kit detecta poses em quadros do
vídeo e o GRU TensorFlow Lite incluído nos assets classifica o movimento. A
análise roda localmente; não há banco de dados, API ou envio do vídeo.

## Requisitos

- Flutter 3.29 ou superior e Android SDK 36.
- Android 8.0 (API 26) ou superior.
- Câmera no aparelho; conceda a permissão solicitada ao abrir o app.

## Executar

```bash
flutter pub get
flutter run
```

Toque em **Gravar exercício**, execute o movimento e finalize a gravação. O app
analisa o vídeo e exibe o resultado junto com a reprodução; mantenha o corpo
inteiro visível, de preferência em vista lateral. O app precisa de 25 quadros
de pose para iniciar a classificação.

## Dependências principais

- `camera`: captura do vídeo Android.
- `google_mlkit_pose_detection`: detecção de pose no aparelho.
- `tflite_flutter`: inferência do modelo GRU TensorFlow Lite.
- `video_player`: reprodução da gravação no app.
- `video_thumbnail`: extração de quadros para análise.

Para recriar `assets/models/` a partir do modelo Python treinado, execute
`python export_tflite_model.py` na raiz do repositório. A exportação valida os
resultados do GRU expandido contra o modelo Keras e o interpretador TFLite.
