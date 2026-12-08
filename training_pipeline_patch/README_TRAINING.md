# FormUp — Pipeline reproduzível de treinamento

## 1. O que foi alterado

O pipeline foi ajustado para:

- amostrar vídeos pelo **timestamp do vídeo**, e não pelo tempo de processamento;
- rejeitar frames em que qualquer articulação necessária tenha baixa visibilidade;
- impedir vazamento do mesmo `video_id` ou `subject_id` entre treino, validação e teste;
- preservar a ordem temporal e não criar sequências atravessando gaps de pose;
- comparar três arquiteturas móveis: **GRU**, **CNN 1D** e **TCN**;
- selecionar o modelo apenas com o conjunto de validação;
- excluir da seleção candidatos que não convertam com operações TFLite nativas;
- calibrar o limiar de probabilidade de deadlift na validação;
- avaliar o conjunto de teste somente após a seleção;
- exportar TFLite somente quando houver paridade aceitável com o Keras;
- gerar metadados compatíveis com a validação realizada pelo app Flutter.

O modelo TFLite recebido permanece como **baseline multiclasse de 12 classes**. Nenhum modelo novo confiável foi treinado nesta revisão porque os vídeos/datasets de treino não foram fornecidos.

## 2. Ambiente recomendado

Use Python 3.11 em ambiente virtual de 64 bits.

### Windows PowerShell

```powershell
cd python_tool
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

### Linux / WSL

```bash
cd python_tool
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Quando houver GPU, valide separadamente a compatibilidade entre TensorFlow, driver e CUDA. A primeira execução deve ser feita em CPU para estabelecer um baseline reproduzível.

## 3. Preparar os vídeos

Estrutura sugerida:

```text
python_tool/
├── raw/
│   ├── deadlift/
│   │   ├── P001/
│   │   └── P002/
│   └── negative/
│       ├── P003/
│       └── P004/
├── dataset/
│   ├── dataset_manifest.csv
│   ├── keypoints/
│   └── angles/
└── artifacts/
```

Copie `training_content/dataset_manifest_template.csv` para `dataset/dataset_manifest.csv` e preencha uma linha por vídeo.

Campos obrigatórios:

| Campo | Uso |
|---|---|
| `video_path` | Caminho relativo ao manifesto ou caminho absoluto. |
| `video_id` | Identificador único e estável do vídeo. |
| `subject_id` | Identificador pseudônimo da pessoa. |
| `label` | Atividade: `deadlift`, `squat`, `Standing Still`, etc. |
| `split` | `train`, `validation` ou `test`. |

Campos opcionais recomendados:

| Campo | Uso |
|---|---|
| `source_dataset` | Origem do vídeo. |
| `camera_view` | Ex.: `left_side`, `right_side`, `front_oblique`. |
| `form_label` | `reference`, `review_needed` ou `not_assessed`. |
| `rep_id` | Identificador de repetição, caso haja anotação granular. |

**Regra obrigatória:** um mesmo `subject_id` deve existir em apenas um split. Pessoas diferentes devem ser usadas no teste.

## 4. Executar todo o pipeline

```bash
python run_pipeline.py \
  --manifest dataset/dataset_manifest.csv \
  --config training_config.json
```

O comando executa:

1. extração de landmarks MediaPipe em 6 FPS;
2. filtro de qualidade e geração das 21 features;
3. comparação GRU × CNN 1D × TCN;
4. seleção na validação;
5. avaliação final no teste;
6. conversão e verificação do TFLite.

Para limitar consumo de CPU:

```bash
python run_pipeline.py \
  --manifest dataset/dataset_manifest.csv \
  --config training_config.json \
  --workers 2
```

## 5. Executar etapa por etapa

### 5.1. Validar e extrair landmarks

```bash
python MediaPipe.py \
  --manifest dataset/dataset_manifest.csv \
  --output-dir dataset/keypoints \
  --sample-fps 6 \
  --workers 2
```

Arquivos esperados:

```text
dataset/keypoints/dataset_train.csv
dataset/keypoints/dataset_val.csv
dataset/keypoints/dataset_test.csv
```

### 5.2. Gerar as features

```bash
python Feature_Engineering.py dataset/keypoints/dataset_train.csv dataset/angles/angles_train.csv
python Feature_Engineering.py dataset/keypoints/dataset_val.csv dataset/angles/angles_val.csv
python Feature_Engineering.py dataset/keypoints/dataset_test.csv dataset/angles/angles_test.csv
```

### 5.3. Executar testes antes do treinamento

```bash
python -m pytest -q
```

Resultado esperado para o pacote entregue nesta revisão:

```text
15 passed
```

### 5.4. Treinar e selecionar o modelo

```bash
python train_model.py --config training_config.json
```

O padrão é binário e exige que o candidato seja convertível para TFLite sem `SELECT_TF_OPS`:

```json
"class_mode": "binary",
"require_tflite_builtin_conversion": true
```

Nesse modo, `deadlift` permanece positivo e todas as demais atividades são agrupadas como `other`. Esse é o modo recomendado para estabilizar o MVP.

Para manter classificação multiclasse, altere para:

```json
"class_mode": "multiclass"
```

Todas as classes presentes em validação e teste também devem existir no treino.

### 5.5. Exportar e verificar o TFLite

```bash
python export_tflite_model.py \
  --model-dir artifacts/formup_candidate \
  --output-dir artifacts/formup_candidate/export
```

Cada candidato é previamente testado para conversão com operações TFLite nativas. A exportação final repete a conversão com a otimização escolhida e falha quando:

- o formato de entrada/saída não corresponde ao contrato;
- a classe prevista diverge excessivamente entre Keras e TFLite;
- o erro numérico excede o limite configurado;
- a arquitetura exige `SELECT_TF_OPS`.

## 6. Artefatos produzidos

```text
artifacts/formup_candidate/
├── candidates/
│   ├── gru.keras
│   ├── cnn1d.keras
│   └── tcn.keras
├── selected_model.keras
├── scaler.json
├── scaler.pkl
├── encoded_labels.json
├── confidence_threshold.json
├── conversion_verification.npz
├── training_results.json
├── test_confusion_matrix.csv
└── export/
    ├── deadlift_classifier.tflite
    └── classifier_metadata.json
```

`training_results.json` registra os resultados de todos os candidatos, o modelo escolhido, hashes dos CSVs, contagem de vídeos/participantes e a avaliação final.

## 7. Integrar o novo modelo ao Flutter

Somente após a exportação ser concluída:

```text
artifacts/formup_candidate/export/deadlift_classifier.tflite
    -> flutter_app/assets/models/deadlift_classifier.tflite

artifacts/formup_candidate/export/classifier_metadata.json
    -> flutter_app/assets/models/classifier_metadata.json
```

Depois execute:

```bash
flutter pub get
flutter analyze
flutter test
flutter run
```

O app valida automaticamente:

- shape `[1, 25, 21]`;
- ordem das 21 features;
- quantidade de labels;
- média/escala de normalização;
- existência do label `deadlift`;
- limiar de confiança geral e limiar específico de deadlift.

## 8. Conteúdo mínimo do dataset

O arquivo `training_content/recording_matrix.csv` define o conjunto mínimo de cenários. Para o MVP, priorize:

- deadlift convencional, sumô e RDL;
- visão lateral esquerda e direita;
- squat e bent-over row como negativos difíceis;
- pegar um objeto no chão;
- preparação sem repetição e tentativa abortada;
- standing/walking/sitting;
- oclusão, corpo parcial e ausência de pessoa para validar rejeição.

A qualidade técnica (`form_label`) deve ser anotada por profissional qualificado. O classificador atual usa apenas a atividade e não deve aprender “postura correta/incorreta” sem essas anotações.

## 9. Critérios de promoção de um modelo

Não substitua o baseline apenas porque a acurácia aumentou. Exija, no mínimo:

1. nenhum `subject_id` compartilhado entre splits;
2. F1, precisão e recall de deadlift documentados no teste;
3. matriz de confusão revisada para squat, row e standing;
4. paridade Keras × TFLite aprovada;
5. teste em dispositivos Android de diferentes faixas;
6. teste de vídeos curtos, longos, oclusão e ausência de pessoa;
7. avaliação manual de falsos positivos;
8. validação de repetição e variação separada do classificador;
9. aprovação das mensagens biomecânicas por profissional da área.

## 10. Modelos e datasets pré-prontos

O caminho adotado é reaproveitar modelos pré-treinados para **pose estimation** e treinar apenas o classificador temporal do FormUp:

- Flutter: Google ML Kit Pose Detection;
- treinamento: MediaPipe Pose;
- classificador: GRU/CNN 1D/TCN sobre as 21 features.

Não foi identificado um modelo público “drop-in” de avaliação de deadlift que use exatamente o mesmo contrato de 25 × 21 features e tenha validação suficientemente ampla para substituir o baseline sem novo teste.

O dataset CFRep pode ser usado como fonte complementar para deadlift, mas é pequeno e não deve ser a única fonte. Mantenha um conjunto interno com participantes, aparelhos e condições reais do produto.

## 11. Limitação ainda aberta

O treino usa MediaPipe e o app usa ML Kit. As fórmulas de features agora são equivalentes, porém a equivalência dos landmarks dos dois detectores ainda não foi comprovada. O metadado exportado mantém:

```json
"detector_parity_validated": false
```

Antes de produção, execute um estudo de paridade no mesmo conjunto de vídeos ou migre treino e aplicativo para o mesmo detector.
