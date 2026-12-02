# Problema 2 - MLP para detecção de ataques no NSL-KDD

**Disciplina:** PAM0466 Sistemas Inteligentes  
**Instituição:** UFERSA, Centro Multidisciplinar de Pau dos Ferros  
**Aluno:** Pedro Artur Pessoa Alves  
**Período:** 2026.2

---

## 1. Problema e objetivo

Sistemas de detecção de intrusão precisam diferenciar conexões normais de tentativas maliciosas observadas no tráfego de rede. Nesta atividade, uma rede MLP foi treinada em PyTorch para uma classificação binária sobre o NSL-KDD:

- `0`: conexão normal;
- `1`: conexão correspondente a ataque.

O projeto usa os arquivos locais `KDDTrain+.txt` e `KDDTest+.txt`, preservando a separação natural entre os dados de treinamento e os dados de teste.

---

## 2. Conjunto de dados

O conjunto de treino possui 125.973 amostras e o conjunto de teste possui 22.544 amostras. Após atribuição dos nomes das colunas, o conjunto contém:

- 38 atributos numéricos;
- 3 atributos categóricos;
- 1 coluna de rótulo;
- 1 coluna de nível de dificuldade.

Os dados não apresentam valores ausentes. O atributo `num_outbound_cmds` é constante e possui valor zero em todo o treinamento. Ele foi mantido na estrutura original, mas não acrescenta informação ao modelo.

| Conjunto | Normais | Ataques | Total |
|---|---:|---:|---:|
| Treino | 67.343 | 58.630 | 125.973 |
| Teste | 9.711 | 12.833 | 22.544 |

O teste é mais desbalanceado que o treino em favor dos ataques: 56,92% das conexões são ataques, contra 46,54% no treino.

| Distribuição interna | Amostras | Ataques |
|---|---:|---:|
| Treino | 100.778 | 46,54% |
| Validação | 25.195 | 46,54% |
| Teste final | 22.544 | 56,92% |

---

## 3. Preparação e codificação

Todos os rótulos diferentes de `normal` foram convertidos para `1`. Foram mantidas duas informações por conjunto:

- o tipo específico de ataque;
- o rótulo binário utilizado pela MLP.

O conjunto possui tipos de ataque presentes somente no teste. Foram encontrados 17 tipos inéditos, responsáveis por 3.750 conexões, ou 16,6% do conjunto de teste. Isso torna o teste mais desafiador que uma divisão aleatória convencional.

Os atributos categóricos `protocol_type`, `service` e `flag` foram convertidos por one-hot encoding:

| Atributo | Categorias no treino |
|---|---:|
| `protocol_type` | 3 |
| `service` | 70 |
| `flag` | 11 |

Depois da codificação, o modelo recebeu 122 atributos. Categorias presentes apenas no teste foram alinhadas à estrutura da tabela de treino.

Os atributos numéricos foram padronizados com média e desvio calculados apenas no treino:

$$z=\frac{x-\mu_{treino}}{\sigma_{treino}}$$

O conjunto treinado recebeu uma divisão interna estratificada:

- treino: 100.778 amostras;
- validação: 25.195 amostras;
- teste: 22.544 amostras.

---

## 4. Arquitetura da rede

A implementação usa uma saída linear com um único neurônio. A probabilidade de ataque é calculada depois pelo sigmoide:

$$\hat p=\sigma(z)=\frac{1}{1+e^{-z}}$$

A seleção da classe usa, por padrão, $\hat p\geq0{,}5$.

A melhor topologia encontrada foi uma rede com duas camadas ocultas de 64 e 32 neurônios e ativação Tanh:

```text
122 entradas
   ↓
Linear(122, 64) + Tanh
   ↓
Linear(64, 32) + Tanh
   ↓
Linear(32, 1)
   ↓
Logit
```

A rede possui 9.985 parâmetros treináveis. Como o problema é binário, o treinamento foi feito com `BCEWithLogitsLoss`, que combina sigmoid e entropia cruzada de maneira numericamente estável.

---

## 5. Comparação das topologias

Foram comparadas sete arquiteturas. Todas foram treinadas por até 50 épocas com mini-batches de 256 amostras e monitoramento da perda de validação.

| Topologia | Parâmetros | Melhor val_loss | Época | Val_acc |
|---|---:|---:|---:|---:|
| 1 camada, 16, ReLU | 1.985 | 0,01413 | 49 | 0,9956 |
| 1 camada, 64, ReLU | 7.937 | 0,01080 | 48 | 0,9963 |
| 2 camadas, 64-32, ReLU | 9.985 | 0,00923 | 48 | 0,9973 |
| 2 camadas, 128-64, ReLU | 24.065 | 0,01150 | 24 | 0,9974 |
| 3 camadas, 128-64-32, ReLU | 26.113 | 0,00962 | 48 | 0,9970 |
| 2 camadas, 64-32, Tanh | 9.985 | 0,00870 | 49 | 0,9972 |
| 2 camadas, 64-32, Sigmoide | 9.985 | 0,01389 | 50 | 0,9955 |

A MLP com Tanh obteve o menor erro de validação. Apesar de a topologia 128-64 ReLU alcançar a maior acurácia de validação entre as opções, ela apresentou maior perda e pode indicar custo desnecessário de parâmetros.

As 128-64 ReLU alcançou perda mínima na época 24, mas terminou acima da melhor Tanh 64-32. A parada antecipada com paciência 10 não interrompeu todas as redes.

| Topologia | Train loss época 50 | Val loss época 50 | Melhor val loss | Melhor época | Val acc | Val F1 |
|---|---:|---:|---:|---:|---:|---:|
| 16 ReLU | 0,01307 | 0,01506 | 0,01413 | 49 | 0,99563 | 0,99531 |
| 64 ReLU | 0,00883 | 0,01158 | 0,01080 | 48 | 0,99635 | 0,99608 |
| 64-32 ReLU | 0,00600 | 0,01014 | 0,00923 | 48 | 0,99734 | 0,99714 |
| 128-64 ReLU | 0,00567 | 0,01363 | 0,01150 | 24 | 0,99738 | 0,99719 |
| 128-64-32 ReLU | 0,00522 | 0,01118 | 0,00962 | 48 | 0,99702 | 0,99680 |
| 64-32 Tanh | 0,00628 | 0,00924 | 0,00870 | 49 | 0,99722 | 0,99701 |
| 64-32 Sigmoide | 0,01101 | 0,01389 | 0,01389 | 50 | 0,99551 | 0,99518 |

![Comparação das topologias](figuras/validacao_topologias.png)

---

## 6. Treinamento da topologia escolhida

A MLP escolhida alcançou a menor `val_loss` na época 49:

- menor perda de validação: `0,00870`;
- perda de validação na época 50: `0,00924`;
- acurácia de validação: `99,72%`;
- paciência de 10 épocas não acionada até a execução final.

Como a validação foi próxima de 100%, a curva indica boa generalização dentro do conjunto conhecido pelo treinamento.

![Curvas da melhor topologia](figuras/curvas_melhor_topologia.png)

---

## 7. Avaliação no conjunto de teste

No conjunto `KDDTest+`, a rede obteve acurácia de `80,15%`. Essa queda em relação aos `99,72%` da validação é consequência da diferença entre os conjuntos e da presença de ataques inéditos no teste.

![Matriz de confusão](figuras/matriz_confusao.png)

| Real \ Previsto | Normal (0) | Ataque (1) |
|---|---:|---:|
| Normal (0) | 9.419 | 292 |
| Ataque (1) | 4.182 | 8.651 |

Os principais números são:

- falsos positivos: 292;
- falsos negativos: 4.182;
- precisão da classe ataque: 0,9673;
- recall da classe ataque: 0,6741;
- F1-score da classe ataque: 0,7945.

| Métrica | Normal (0) | Ataque (1) | Média macro |
|---|---:|---:|---:|
| Precisão | 0,6925 | 0,9673 | 0,8299 |
| Recall | 0,9699 | 0,6741 | 0,8220 |
| F1-score | 0,8081 | 0,7945 | 0,8013 |
| Suporte | 9.711 | 12.833 | 22.544 |

| Métrica | Validação | Teste |
|---|---:|---:|
| Acurácia | 0,9972 | 0,8015 |
| Precisão da classe ataque | 0,9977 | 0,9673 |
| Recall da classe ataque | 0,9963 | 0,6741 |
| F1-score da classe ataque | 0,9970 | 0,7945 |

A precisão elevada significa que quase todas as conexões classificadas como ataque eram ataques. O recall, contudo, mostra que 32,59% dos ataques não foram detectados.

---

## 8. Ataques conhecidos e inéditos

A taxa de detecção foi analisada separadamente para verificar a capacidade de generalização.

- ataques de categorias conhecidas: 9.083 detectados, taxa de `76,67%`;
- ataques de categorias inéditas: 3.750 amostras, taxa de `44,99%`.

Ataques conhecidos como `neptune`, `portsweep`, `ipsweep` e `smurf` foram detectados em taxas próximas ou acima de 98%. Tipos como `guess_passwd`, `processtable`, `mailbomb`, `snmpguess` e `snmpgetattack` tiveram taxas muito menores.

Esse resultado indica que a rede aprendeu padrões associados a famílias conhecidas, mas não conseguiu generalizar todos os comportamentos presentes no conjunto de teste.

| Tipo de ataque | Conexões | Taxa de detecção | Tipo |
|---|---:|---:|---|
| neptune | 4.657 | 99,91% | conhecido |
| guess_passwd | 1.231 | 5,04% | conhecido |
| mscan | 996 | 76,20% | inédito |
| warezmaster | 944 | 28,39% | conhecido |
| apache2 | 737 | 77,34% | inédito |
| satan | 735 | 83,54% | conhecido |
| processtable | 685 | 1,02% | inédito |
| smurf | 665 | 99,55% | conhecido |
| back | 359 | 71,31% | conhecido |
| snmpguess | 331 | 0,30% | inédito |
| saint | 319 | 97,18% | inédito |
| mailbomb | 293 | 0,68% | inédito |
| snmpgetattack | 178 | 2,24% | inédito |
| portsweep | 157 | 100,00% | conhecido |
| ipsweep | 141 | 98,58% | conhecido |

---

## 9. Variação do limiar

Como o modelo fornece uma probabilidade em vez de uma decisão direta, o limiar pode ser ajustado. Os resultados abaixo comparam validação e teste.

| Limiar | FN teste | FP teste | Recall teste | Precisão teste | Acurácia teste |
|---:|---:|---:|---:|---:|---:|
| 0,01 | 3.183 | 736 | 0,7520 | 0,9291 | 0,8262 |
| 0,05 | 3.511 | 473 | 0,7264 | 0,9517 | 0,8233 |
| 0,10 | 3.625 | 377 | 0,7175 | 0,9607 | 0,8225 |
| 0,30 | 3.875 | 318 | 0,6980 | 0,9657 | 0,8140 |
| 0,50 | 4.182 | 292 | 0,6741 | 0,9673 | 0,8015 |
| 0,70 | 4.448 | 276 | 0,6534 | 0,9681 | 0,7905 |
| 0,90 | 4.768 | 262 | 0,6285 | 0,9685 | 0,7769 |

| Limiar | FN validação | FP validação | Recall validação | Precisão validação | Acurácia validação |
|---:|---:|---:|---:|---:|---:|
| 0,01 | 3 | 363 | 0,9997 | 0,9700 | 0,9855 |
| 0,05 | 8 | 135 | 0,9993 | 0,9886 | 0,9943 |
| 0,10 | 12 | 95 | 0,9990 | 0,9920 | 0,9958 |
| 0,30 | 29 | 44 | 0,9975 | 0,9963 | 0,9971 |
| 0,50 | 43 | 27 | 0,9963 | 0,9977 | 0,9972 |
| 0,70 | 68 | 17 | 0,9942 | 0,9985 | 0,9966 |
| 0,90 | 106 | 8 | 0,9910 | 0,9993 | 0,9955 |

![Efeito do limiar](figuras/efeito_limiar.png)

A redução do limiar aumenta o recall e a detecção de ataques, mas também eleva os falsos positivos. No conjunto de teste:

- o limiar `0,01` reduz os falsos negativos de 4.182 para 3.183;
- nesse ponto, os falsos positivos aumentam de 292 para 736;
- o limiar `0,50` continua sendo uma operação mais conservadora em relação a alarmes.

Para um IDS com prioridade na detecção, o limiar `0,10` ou `0,05` seria mais apropriado do que `0,50`. Como o custo de bloquear uma conexão legítima pode ser significativo, o limiar ideal deveria ser definido com base em uma política operacional e em dados de validação.

---

## 10. Criticidade dos erros

Em um IDS, ambos os tipos de erro têm consequências:

- falso negativo: um ataque passa despercebido;
- falso positivo: uma conexão legítima é bloqueada ou gera alerta desnecessário.

Os falsos negativos são considerados mais críticos em ambientes de segurança, pois permitem que atividade maliciosa continue sem intervenção. Entretanto, muitos falsos positivos degradam a confiabilidade do sistema e podem causar fadiga de alertas.

Por isso, a métrica principal deste problema deve combinar recall e precisão. O F1-score da classe ataque foi `0,7945`, enquanto o recall foi `0,6741`. Um limiar menor poderia melhorar ambos os aspectos de detecção, mesmo que reduza a acurácia global.

---

## 11. Conclusão

Os resultados mostram que uma MLP é capaz de aprender padrões eficazes de tráfico normal e malicioso, mas que o conjunto de teste representa uma distribuição mais difícil.

Principais conclusões:

1. a preparação removeu a influência de atributos constantes e colocou todas as variáveis em escalas comparáveis;
2. a codificação one-hot gerou uma representação de 122 atributos;
3. a topologia Tanh 64-32 obteve a menor `val_loss`, com `0,00870`;
4. a acurácia de validação foi `99,72%`;
5. a acurácia no teste caiu para `80,15%`;
6. os ataques conhecidos tiveram recall de `76,67%`, enquanto os inéditos tiveram `44,99%`;
7. o limiar `0,50` produz poucos falsos positivos, mas deixa passar 4.182 ataques;
8. limiares menores detectam mais ataques ao custo de mais alarmes falsos.

O desempenho indica que, para uso operacional, seria necessário ampliar o conjunto de treino, incorporar técnicas específicas para ataques inéditos e calibrar o limiar conforme o custo dos erros.
