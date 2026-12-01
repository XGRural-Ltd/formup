# FormUp - Deadlift Form MVP

Este projeto é o MVP do FormUp, orientado à análise do levantamento terra
(deadlift).

```text
vídeo/webcam -> MediaPipe Pose -> 21 características -> GRU -> deadlift / other
                                      |
                                      -> regras de técnica e repetições
```

## O que o MVP faz

- aceita webcam ou arquivo de vídeo;
- detecta os landmarks corporais com MediaPipe;
- suaviza a pose para reduzir ruído;
- reconhece a sequência temporal com o modelo GRU existente;
- diferencia deadlift de outros movimentos;
- identifica três variações populares:
  - levantamento terra convencional;
  - levantamento terra sumô;
  - levantamento terra romeno (RDL);
- conta repetições por uma máquina de estados;
- exibe feedback específico de postura;
- não classifica os demais exercícios como se fossem deadlift.

O artefato ativo `files/GRU_model_7/` ainda é o modelo legado de 12 classes.
O pipeline de treino reduz os rótulos a duas classes: `deadlift` e `other`;
qualquer atividade diferente de deadlift é agrupada em `other`. A GRU mantém a
mesma arquitetura, com a camada de saída dimensionada para essas duas classes.
As variações de deadlift não são classes do modelo: são inferidas por regras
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
  características usando o mesmo módulo do runtime, preservando a ordem dos
  quadros e o índice temporal.
- [`training_pipeline.py`](training_pipeline.py) e
  [`train_model.py`](train_model.py): validação dos splits por vídeo, montagem
  de sequências temporalmente contínuas, treino e relatório por classe.
- [`checkRules.py`](checkRules.py): identificação das variações, máquina de
  estados e feedback do deadlift.
- [`Real_Time_Inference.py`](Real_Time_Inference.py): aplicação FormUp para
  webcam ou vídeo.
- `files/GRU_model_7/`: modelo, scaler e mapeamento de rótulos usados no
  runtime.

## Reprocessar e avaliar o modelo

O pipeline registra `frame_index` como índice sequencial da amostra de pose e
ordena os quadros antes de gerar características. A extração escolhe cerca de
6 quadros por segundo de acordo com o FPS de cada vídeo; as inferências usam a
mesma cadência. O pipeline também aplica a suavização exponencial usada no
runtime e limiares de detecção de pose de 0,7. Janelas que atravessam quadros
ausentes são descartadas em vez de serem tratadas como sequências contíguas.

As pastas de `train`, `val` e `test`, com espaços reservados para `deadlift` e
`squat`, são mantidas no Git por arquivos `.gitkeep`. Os vídeos continuam
ignorados; cada pessoa adiciona suas gravações localmente. Coloque **somente
vídeos** nas pastas de classe e não crie nem edite CSVs manualmente. A
organização esperada é:

```text
organized_dataset/
  train/
    deadlift/
      deadlift_001.mp4
    squat/
      squat_001.mp4
    ...uma pasta para cada classe...
  val/
    deadlift/
      deadlift_101.mp4
    squat/
      squat_101.mp4
    ...as mesmas classes...
  test/
    deadlift/
      deadlift_201.mp4
    squat/
      squat_201.mp4
    ...as mesmas classes...
```

Use `deadlift` para vídeos de levantamento terra. Para exemplos negativos,
use pastas com o nome real da atividade, como `squat`, `bench press` ou
`Walking`; o treino as agrupa automaticamente em `other`. Não é necessário
manter as 12 classes antigas. Os arquivos aceitos são `.mp4`, `.avi`, `.mov` e
`.mkv`; ponha os vídeos diretamente dentro da pasta da classe, sem subpastas
adicionais. Esses vídeos não são enviados pelo Git.

Separe gravações diferentes entre `train`, `val` e `test`: nunca copie o mesmo
vídeo (ou trechos dele) para mais de um conjunto. Para cada split, inclua
gravações de deadlift e de pelo menos uma atividade negativa. Prefira vídeos
mais longos, com uma pessoa, corpo inteiro — especialmente quadris — visível
durante o movimento. A avaliação precisa de sequências completas de 25 quadros
consecutivos com pose detectada; contar arquivos de vídeo, por si só, não
garante exemplos utilizáveis.

O pipeline cria os CSVs automaticamente em `dataset/keypoints/` e
`dataset/angles/`. Com os vídeos colocados, rode na raiz do projeto:

```bash
python MediaPipe.py
python Feature_Engineering.py
python train_model.py
```

O treino mantém a arquitetura da GRU existente. Ele valida que nenhum vídeo
aparece em mais de um split, ajusta o `StandardScaler` apenas com quadros de
treino e grava os artefatos candidatos em `files/GRU_model_candidate/`, junto
com `test_metrics.json` e `test_confusion_matrix.csv`. Compare precision,
recall e F1 de `deadlift` e `other`; o limiar de confiança candidato é
escolhido pela validação e também é avaliado no teste. Os dois rótulos precisam
ter sequências utilizáveis em treino, validação e teste. Não substitua o modelo
usado pelo app com base apenas na acurácia geral.

Para experimentar os artefatos candidatos na aplicação Python sem sobrescrever
o modelo atual:

```bash
python Real_Time_Inference.py --model-dir files/GRU_model_candidate --model-name GRU_model_candidate.h5
```

Os artefatos candidatos não são ativados automaticamente. Após revisar o
resultado de teste, a exportação para TFLite aceita o diretório e o nome do
modelo explicitamente:

```bash
python export_tflite_model.py --model-dir files/GRU_model_candidate --model-name GRU_model_candidate.h5
```

Essa exportação atualiza os assets Flutter; faça-a somente depois de aprovar o
modelo candidato.

## Limitações atuais

O modelo classifica deadlift contra um grupo `other`; ele não identifica qual
atividade negativa está ocorrendo. A confiança da GRU indica somente que a
sequência parece ser deadlift; a variação e a qualidade da técnica vêm das
regras geométricas. A classificação de variações deve ser validada com vídeos
rotulados por especialistas antes de ser usada como avaliação esportiva.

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
