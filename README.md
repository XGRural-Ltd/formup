# FormUp - Deadlift Form MVP

Este projeto é o MVP do FormUp, orientado à análise do levantamento terra
(deadlift).

```text
vídeo/webcam -> MediaPipe Pose -> 21 características -> GRU -> deadlift
                                      |
                                      -> regras de técnica e repetições
```

## O que o MVP faz

- aceita webcam ou arquivo de vídeo;
- detecta os landmarks corporais com MediaPipe;
- suaviza a pose para reduzir ruído;
- reconhece a sequência temporal com o modelo GRU existente;
- diferencia deadlift de outras atividades;
- identifica três variações populares:
  - levantamento terra convencional;
  - levantamento terra sumô;
  - levantamento terra romeno (RDL);
- conta repetições por uma máquina de estados;
- exibe feedback específico de postura;
- não classifica os demais exercícios como se fossem deadlift.

O modelo legado ainda possui classes adicionais (`squat`, `bench press` e
outras). Elas continuam armazenadas no artefato treinado para preservar a
compatibilidade, mas o runtime FormUp usa somente a classe `deadlift`. As
variações não são classes do modelo legado: são inferidas por regras
geométricas sobre a pose detectada.

## Exercícios no documento FormUp

O documento descreve um MVP focado em **um exercício: o levantamento terra**.
Ele contextualiza os três movimentos do powerlifting (agachamento, supino e
levantamento terra), mas não propõe implementar os três no MVP. Esta versão
mantém o foco no deadlift e adiciona três variações do próprio movimento.

## Execução

Instale as dependências:

```bash
pip install -r requirements.txt
```

Execute com a webcam padrão:

```bash
python Real_Time_Inference.py
```

Execute um vídeo gravado:

```bash
python Real_Time_Inference.py --source "C:\caminho\para\deadlift.mp4"
```

Pressione `q` para sair.

## Organização técnica

- [`pose_features.py`](pose_features.py): definições compartilhadas dos
  landmarks, ângulos, distâncias e 21 características do modelo.
- [`MediaPipe.py`](MediaPipe.py): extração dos landmarks de datasets de vídeos.
- [`Feature_Engineering.py`](Feature_Engineering.py): geração offline das
  características usando o mesmo módulo do runtime.
- [`checkRules.py`](checkRules.py): identificação das variações, máquina de
  estados e feedback do deadlift.
- [`Real_Time_Inference.py`](Real_Time_Inference.py): aplicação FormUp para
  webcam ou vídeo.
- `files/GRU_model_7/`: modelo, scaler e mapeamento de rótulos usados no
  runtime.

## Limitações atuais

O modelo de reconhecimento foi treinado originalmente para várias classes e
não para variações ou erros técnicos específicos. Portanto, a confiança da GRU
indica somente que a sequência parece ser deadlift; a variação e a qualidade
da técnica vêm das regras geométricas. A classificação de variações deve ser
validada com vídeos rotulados por especialistas antes de ser usada como
avaliação esportiva.

## Aplicativo Android (Flutter)

O diretório [`flutter_app/`](flutter_app/) contém o app para Android. Ele usa a
câmera em tempo real, detecta poses no aparelho, aguarda uma sequência de 25
quadros e executa o mesmo classificador GRU exportado para TensorFlow Lite.
Mostra se o movimento é deadlift, a confiança, a variação estimada, as
repetições e o feedback geométrico de postura. O vídeo não é gravado nem enviado
para um servidor.

### Executar

Requisitos de desenvolvimento: Flutter 3.29 ou superior, Android SDK e um
aparelho Android 8.0 (API 26) ou superior com câmera.

```bash
cd flutter_app
flutter pub get
flutter run
```

Enquadre o corpo inteiro, de preferência de lado, e conceda a permissão de
câmera quando solicitada. A primeira classificação aparece depois de o app
capturar 25 quadros.

### Frameworks, bibliotecas e dependências

- **Flutter / Dart**: interface e ciclo de vida do aplicativo.
- **camera**: acesso ao fluxo de imagens da câmera Android.
- **google_mlkit_pose_detection**: estimativa de pose no próprio aparelho via
  Google ML Kit; os quadros YUV da câmera são convertidos para NV21, formato
  aceito pelo plugin Flutter do ML Kit.
- **tflite_flutter**: inferência local com o modelo GRU `.tflite`.
- **TensorFlow 2.19, scikit-learn e joblib**: dependências Python já usadas para
  exportar o classificador e o `StandardScaler` para os assets do app.
- **Armazenamento de dados**: nenhum banco de dados ou backend é necessário;
  pesos e parâmetros do scaler são incluídos nos assets locais.

Para recriar os assets do modelo após treinar um novo classificador, na raiz do
repositório execute `python export_tflite_model.py`. O script valida a paridade
entre o modelo Keras, a expansão das 25 etapas GRU e o modelo TensorFlow Lite.
