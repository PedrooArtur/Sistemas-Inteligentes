# Problema 3 - Classificação de uso e cobertura do solo com CNN

**Disciplina:** PAM0466 Sistemas Inteligentes  
**Instituição:** UFERSA, Centro Multidisciplinar de Pau dos Ferros  
**Aluno:** Pedro Artur Pessoa Alves  
**Período:** 2026.2

---

## 1. Contexto e objetivo

O EuroSAT é um conjunto de imagens RGB obtidas pelo satélite Sentinel-2 para classificação de uso e cobertura do solo. O problema possui dez classes:

- `AnnualCrop`;
- `Forest`;
- `HerbaceousVegetation`;
- `Highway`;
- `Industrial`;
- `Pasture`;
- `PermanentCrop`;
- `Residential`;
- `River`;
- `SeaLake`.

Neste trabalho, uma Rede Neural Convolucional implementada em PyTorch foi utilizada para aprender características visuais locais e classificar imagens de 64 x 64 pixels. Além da arquitetura-base, foi avaliado o efeito de *data augmentation* no treinamento.

---

## 2. Conjunto de dados e preparação

O conjunto contém 27.000 imagens RGB. A distribuição entre as classes é apenas aproximadamente uniforme: Pasture possui 2.000 imagens, enquanto cinco classes possuem 3.000 imagens cada.

| Classe | Imagens | Proporção |
|---|---:|---:|
| AnnualCrop | 3.000 | 11,11% |
| Forest | 3.000 | 11,11% |
| HerbaceousVegetation | 3.000 | 11,11% |
| Highway | 2.500 | 9,26% |
| Industrial | 2.500 | 9,26% |
| Pasture | 2.000 | 7,41% |
| PermanentCrop | 2.500 | 9,26% |
| Residential | 3.000 | 11,11% |
| River | 2.500 | 9,26% |
| SeaLake | 3.000 | 11,11% |

Os pixels foram convertidos de inteiros de 0 a 255 para valores reais entre 0 e 1. Depois, foi aplicada normalização Z-score por canal, calculando média e desvio padrão exclusivamente no conjunto de treino:

$$z_c=\frac{x_c-\mu_c}{\sigma_c}$$

A divisão foi estratificada e manteve a proporção das classes:

| Conjunto | Proporção | Total |
|---|---:|---:|
| Treino | 70% | 18.900 |
| Validação | 15% | 4.050 |
| Teste | 15% | 4.050 |

| Classe | Treino | Validação | Teste |
|---|---:|---:|---:|
| AnnualCrop | 2.100 | 450 | 450 |
| Forest | 2.100 | 450 | 450 |
| HerbaceousVegetation | 2.100 | 450 | 450 |
| Highway | 1.750 | 375 | 375 |
| Industrial | 1.750 | 375 | 375 |
| Pasture | 1.400 | 300 | 300 |
| PermanentCrop | 1.750 | 375 | 375 |
| Residential | 2.100 | 450 | 450 |
| River | 1.750 | 375 | 375 |
| SeaLake | 2.100 | 450 | 450 |

![Imagens por classe](figuras/imagens_por_classe.png)

![Grade de exemplos](figuras/grade_exemplos.png)

---

## 3. Arquitetura da CNN

A rede possui três blocos convolucionais, seguidos por uma camada totalmente conectada:

```text
3 x 64 x 64
   ↓
Conv2d(3, 32, 3x3) + ReLU + MaxPool(2)
   → 32 x 32 x 32
   ↓
Conv2d(32, 64, 3x3) + ReLU + MaxPool(2)
   → 64 x 16 x 16
   ↓
Conv2d(64, 128, 3x3) + ReLU + MaxPool(2)
   → 128 x 8 x 8
   ↓
Flatten
   ↓
Linear(8192, 128) + ReLU
   ↓
Linear(128, 10)
```

A saída da rede contém dez logits, um para cada classe. Na avaliação, a classe prevista é aquela com maior valor:

$$\hat y=\arg\max_k z_k$$

A rede possui 1.143.242 parâmetros treináveis. Das convoluções, 93.248 parâmetros são aprendidos pelas três camadas convolucionais; os 1.049.994 parâmetros restantes estão principalmente na parte totalmente conectada.

---

## 4. Treinamento

O treinamento foi realizado com:

| Configuração | Valor |
|---|---:|
| Otimizador | Adam |
| Taxa de aprendizagem | $10^{-3}$ |
| Tamanho do lote | 256 |
| Épocas máximas | 30 |
| Função de perda | Cross Entropy |
| Semente aleatória | 42 |
| Paciência do early stopping | 4 épocas |

Em cada época, a rede foi avaliada no conjunto de validação. Os pesos da época com menor `val_loss` foram restaurados ao final. Isso evita manter a versão obtida após possíveis épocas de piora.

---

## 5. Data augmentation

Na segunda execução, foram aplicadas transformações aleatórias somente ao conjunto de treino:

- reflexão horizontal com probabilidade de 50%;
- reflexão vertical com probabilidade de 50%;
- rotação aleatória de até 30°.

Validação e teste não receberam data augmentation. As transformações devem tornar o modelo menos dependente da orientação de objetos na cena e aumentar a diversidade das amostras.

![Exemplos de augmentation](figuras/exemplos_augmentation.png)

---

## 6. Curvas de aprendizado e overfitting

Sem augmentation, a menor perda de validação ocorreu na época 12:

- `val_loss = 0,3580`;
- parada antecipada na época 16;
- a execução terminou com perda de treino menor que a perda de validação.

Com augmentation, a menor perda de validação ocorreu na época 21:

- `val_loss = 0,2733`;
- parada antecipada na época 25;
- o modelo manteve uma diferença menor entre treino e validação.

| Métrica | Sem augmentation | Com augmentation |
|---|---:|---:|
| Época selecionada | 12 | 21 |
| Parada antecipada | 16 | 25 |
| Menor val_loss | 0,3580 | 0,2733 |
| Val_loss - train_loss na última época | 0,2298 | 0,0494 |
| Gap médio treino-validação nas últimas cinco épocas | 0,0621 | 0,0254 |
| Acurácia no teste | 88,49% | 90,81% |
| F1 macro no teste | 0,8803 | 0,9049 |

As curvas mostram que o modelo com augmentation aprende mais lentamente no início, mas alcança menor perda de validação nas épocas finais.

![Curvas sem augmentation](figuras/curvas_sem_augmentation.png)

![Curvas com augmentation](figuras/curvas_com_augmentation.png)

![Comparação das curvas](figuras/comparacao_curvas.png)

---

## 7. Avaliação no conjunto de teste

Sem augmentation, a CNN obteve acurácia global de `88,49%`. As médias macro foram:

- precisão: `0,8823`;
- recall: `0,8816`;
- F1-score: `0,8803`.

![Matriz de confusão sem augmentation](figuras/matriz_confusao_sem_augmentation.png)

Com augmentation, a acurácia global passou para `90,81%`. As médias macro foram:

- precisão: `0,9074`;
- recall: `0,9038`;
- F1-score: `0,9049`.

![Matriz de confusão com augmentation](figuras/matriz_confusao_com_augmentation.png)

| Métrica no teste | Sem augmentation | Com augmentation |
|---|---:|---:|
| Acurácia | 0,8849 | 0,9081 |
| Precisão macro | 0,8823 | 0,9074 |
| Recall macro | 0,8816 | 0,9038 |
| F1 macro | 0,8803 | 0,9049 |
| Precisão ponderada | 0,8861 | 0,9089 |
| Recall ponderado | 0,8849 | 0,9081 |
| F1 ponderado | 0,8839 | 0,9079 |

---

## 8. Desempenho por classe

| Classe | F1 sem augmentation | F1 com augmentation | Diferença |
|---|---:|---:|---:|
| AnnualCrop | 0,8914 | 0,9014 | +0,0101 |
| Forest | 0,9555 | 0,9696 | +0,0141 |
| HerbaceousVegetation | 0,8174 | 0,8788 | +0,0613 |
| Highway | 0,7822 | 0,8488 | +0,0665 |
| Industrial | 0,9283 | 0,9275 | -0,0008 |
| Pasture | 0,8737 | 0,8855 | +0,0117 |
| PermanentCrop | 0,7950 | 0,8383 | +0,0432 |
| Residential | 0,9622 | 0,9659 | +0,0037 |
| River | 0,8379 | 0,8835 | +0,0456 |
| SeaLake | 0,9596 | 0,9498 | -0,0097 |

As maiores melhorias ocorreram em HerbaceousVegetation, Highway, PermanentCrop e River. Industrial e SeaLake já apresentavam bom desempenho na configuração base e tiveram resultados semelhantes ou ligeiramente menores com augmentation.

Sem augmentation, os principais erros por par de classes foram:

| Par confuso | i -> j | j -> i | Total |
|---|---:|---:|---:|
| HerbaceousVegetation / PermanentCrop | 54 | 19 | 73 |
| Highway / River | 23 | 32 | 55 |
| AnnualCrop / PermanentCrop | 20 | 12 | 32 |

Com augmentation, os três pares mais confundidos foram:

| Par confuso | i -> j | j -> i | Total |
|---|---:|---:|---:|
| HerbaceousVegetation / PermanentCrop | 9 | 36 | 45 |
| Highway / River | 13 | 23 | 36 |
| Highway / Industrial | 5 | 28 | 33 |

O augmentation reduziu o total de confusões entre HerbaceousVegetation e PermanentCrop de 73 para 45 e entre Highway e River de 55 para 36. Porém, a direção das confusões continua indicando similaridade visual ou baixa resolução espacial entre algumas classes.

![Erros sem augmentation](figuras/erros_sem_augmentation.png)

![Erros com augmentation](figuras/erros_com_augmentation.png)

---

## 9. Análise dos pares mais confundidos

HerbaceousVegetation e PermanentCrop apresentam padrões agrícolas semelhantes em uma única imagem RGB. Vegetação permanente e cultivos perenes podem conter fileiras estreitas e solo exposto, enquanto a vegetação herbácea possui textura irregular.

Highway e River são frequentemente formados por feições lineares contínuas. Rios estreitos com margens vegetadas podem ser confundidos com faixas claras de rodovias, enquanto rodovias sombreadas podem adquirir aparência escura semelhante à água.

AnnualCrop e PermanentCrop podem apresentar talhões agrícolas geométricos. A diferença principal é o regime temporal da cultura, uma informação que não é totalmente representada por uma única cena RGB.

---

## 10. Conclusão

Os experimentos confirmam que a CNN aprende características úteis para classificação de imagens de satélite:

1. o EuroSAT possui 27.000 imagens estratificadas em 18.900 amostras de treino, 4.050 de validação e 4.050 de teste;
2. a arquitetura convolucional possui 1.143.242 parâmetros treináveis;
3. sem data augmentation, a menor perda de validação foi `0,3580` na época 12;
4. com data augmentation, a menor perda de validação foi `0,2733` na época 21;
5. o augmentation reduziu o gap entre treino e validação de `0,0621` para `0,0254`;
6. a acurácia no teste aumentou de `88,49%` para `90,81%`;
7. o F1 macro aumentou de `0,8803` para `0,9049`;
8. as maiores melhorias ocorreram em classes com feições visuais semelhantes ou orientações variadas.

O data augmentation produziu uma melhora clara na generalização e manteve o melhor comportamento nos pares mais difíceis. Para uma próxima versão, poderiam ser testados cutmix, jitter de cor, maior diversidade de escala e arquiteturas pré-treinadas.

---

## 11. Referências

1. HELBER, P.; BANSEN, D.; KAMPFFMEYER, M.; KULNESCHOW, A.; WIRSHI, T. **EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification**. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2019.
2. GOODFELLOW, I.; BENGIO, Y.; COURVILLE, A. **Deep Learning**. MIT Press, 2016.
3. Material didático da disciplina PAM0466 - Sistemas Inteligentes, UFERSA.
