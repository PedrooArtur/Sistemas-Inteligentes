# Problema 1 - Classificação de sinais da ionosfera com ADALINE

**Disciplina:** PAM0466 Sistemas Inteligentes  
**Instituição:** UFERSA, Centro Multidisciplinar de Pau dos Ferros  
**Aluno:** Pedro Artur Pessoa Alves  
**Período:** 2026.2

---

## 1. Contexto e objetivo

O Ionosphere é um conjunto de dados de radar usado para identificar quando os sinais refletem uma estrutura ionosférica coerente. O problema é binário:

- `+1` ou `good`: retorno compatível com estrutura ionosférica detectável.
- `-1` ou `bad`: retorno sem estrutura coerente.

Neste trabalho, uma rede ADALINE implementada manualmente foi usada para separar as classes a partir de 33 atributos preditivos padronizados.

---

## 2. Dados e preparação

O arquivo contém 351 amostras e 34 atributos. Depois da recodificação dos rótulos, foram verificadas a integridade e a possibilidade de remover atributos sem utilidade para o aprendizado.

| Verificação | Resultado |
|---|---|
| Valores ausentes | Nenhum |
| Linhas duplicadas | Uma duplicada |
| Atributos constantes | `a02` |
| Atributos com menos de 3 valores distintos | `a01` e `a02` |
| Dimensão depois da remoção de `a02` | 351 x 33 |

Os atributos `good` e `bad` correspondem a 225 e 126 amostras, respectivamente. Para impedir vazamento de dados, a divisão foi feita antes da padronização:

| Conjunto | Total | Good (+1) | Bad (-1) | Proporção |
|---|---:|---:|---:|---:|
| Original | 351 | 225 | 126 | 64,1% / 35,9% |
| Treino | 280 | 179 | 101 | 80% |
| Teste | 71 | 46 | 25 | 20% |

A divisão foi estratificada com `random_state=42`, mantendo aproximadamente a mesma proporção de classes nos dois conjuntos.

O scaler foi ajustado somente com o conjunto de treino. A transformação aplicada a cada atributo foi:

$$z_j=\frac{x_j-\mu_j}{\sigma_j}$$

Os dados original e padronizado foram comparados visualmente.

![Efeito da normalização](figura/efeito_normalizacao.png)

![Boxplot dos atributos normalizados](figura/boxplot_normalizacao.png)

---

## 3. Fórmula da ADALINE

Cada amostra foi representada por um vetor com um termo de limiar fixo em $-1$:

$$\mathbf{x}^{(k)}=[-1,x_1^{(k)},\ldots,x_{33}^{(k)}]^T$$

O potencial de ativação é calculado sem passar por uma função não linear:

$$u^{(k)}=\mathbf{w}^T\mathbf{x}^{(k)}$$

Durante o treinamento, a classificação usa o erro entre o rótulo bipolar e essa saída linear:

$$e^{(k)}=y_d^{(k)}-u^{(k)}$$

$$\mathbf{w}^{novo}=\mathbf{w}^{antigo}+\eta e^{(k)}\mathbf{x}^{(k)}$$

A classe prevista é obtida pela função sinal:

$$
\hat y =
\begin{cases}
+1,&u\geq0\\
-1,&u<0
\end{cases}
$$

Como o custo é quadrático, o treinamento busca reduzir o erro médio:

$$E_{qm}=\frac{1}{2p}\sum_{k=1}^{p}(y_d^{(k)}-u^{(k)})^2$$

---

## 4. Importância da normalização

Os atributos originais possuem escalas diferentes. Esse desequilíbrio faz com que atributos com valores maiores dominem o potencial $u=\mathbf{w}^T\mathbf{x}$ e que o gradiente associado a eles seja desproporcionalmente grande.

Após o Z-score, as variáveis ficam próximas de uma mesma faixa. Isso reduz a variação dos termos $\nabla_{\mathbf w}E=-e\,\mathbf{x}$ e permite selecionar uma taxa de aprendizagem que não seja excessiva para todos os atributos ao mesmo tempo.

Os limites teóricos indicaram que uma alteração grosseira na escala pode tornar o treinamento instável. Nos dados originais, o limite aproximado foi $0{,}0588$; nos dados padronizados, passou para $0{,}0150$. O limite original é maior porque a norma dos dados originais é menor. Na prática, o Z-score foi decisivo para permitir a convergência com $\eta=10^{-3}$.

| Conjunto | Média de $||x||^2$ | Máxima de $||x||^2$ | Limite on-line |
|---|---:|---:|---:|
| Dados originais | 14,2857 | 34,0000 | 0,0588 |
| Dados padronizados Z-score | 34,0000 | 133,3463 | 0,0150 |

As curvas dos dados originais, de uma versão artificial multiplicada por 100 e dos dados padronizados confirmaram a influência da escala.

| Caso testado | Erro na época 10 | Erro na época 50 | Erro na época 200 |
|---|---:|---:|---:|
| Dados originais | 0,2559 | 0,2008 | 0,1867 |
| Dados originais multiplicados por 100 | — | — | Divergiu na época 1 |
| Dados padronizados Z-score | 0,2020 | 0,1865 | 0,1850 |

![Curvas de convergência](figura/curvas_convergencia.png)

![Detalhe das curvas de convergência](figura/curvas_convergencia_detalhe.png)

---

## 5. Configuração utilizada

A implementação manual manteve os pesos como um vetor NumPy, realizou 200 épocas em modo on-line e embaralhou as amostras em cada época com `random_state=42`.

| Parâmetro | Valor |
|---|---:|
| Taxa de aprendizagem escolhida | $10^{-3}$ |
| Número de épocas | 200 |
| Tipo de atualização | on-line |
| Limiar padrão | $t=0$ |
| Implementação | manual |

Foram testadas cinco taxas: $10^{-4}$, $10^{-3}$, $10^{-2}$, $5\times10^{-2}$ e $10^{-1}$.

- $\eta=10^{-4}$ convergiu lentamente e terminou com custo maior;
- $\eta=10^{-3}$ apresentou boa estabilidade e custo final baixo;
- $\eta=10^{-2}$ foi mais rápido no início, mas oscilou nas últimas épocas;
- $\eta=5\times10^{-2}$ e $\eta=10^{-1}$ divergiram para custos muito elevados.

Portanto, $\eta=10^{-3}$ foi considerada a configuração mais adequada.

| Taxa $\eta$ | $E_{qm}$ final | Oscilação nas últimas 50 épocas | Resultado |
|---:|---:|---:|---|
| $10^{-4}$ | 0,1924 | 1,711% | Convergência estável, porém lenta |
| $10^{-3}$ | 0,1850 | 0,8027% | Melhor compromisso |
| $10^{-2}$ | 0,2064 | 44,17% | Instável |
| $5\times10^{-2}$ | $1{,}092\times10^8$ | Não disponível | Divergiu |
| $10^{-1}$ | $4{,}681\times10^{27}$ | Não disponível | Divergiu |

| Taxa $\eta$ | Épocas executadas | $E_{qm}$ época 1 | Menor $E_{qm}$ | Diferença para o mínimo |
|---:|---:|---:|---:|---:|
| $10^{-4}$ | 200 | 0,6113 | 0,1924 | 0,007447 |
| $10^{-3}$ | 200 | 0,3518 | 0,1850 | 0,00004085 |
| $10^{-2}$ | 200 | 0,2539 | 0,1957 | 0,02142 |
| $5\times10^{-2}$ | 2 | 35.730 | $1{,}092\times10^8$ | $1{,}092\times10^8$ |
| $10^{-1}$ | 1 | $4{,}681\times10^{27}$ | $4{,}681\times10^{27}$ | $4{,}681\times10^{27}$ |

---

## 6. Desempenho no conjunto de teste

Com $\eta=10^{-3}$ e padronização Z-score, o modelo terminou o treinamento com:

- $E_{qm}$ final no treino: `0,1850`;
- acurácia no treino: `88,93%`;
- acurácia no teste: `91,55%`.

![Matriz de confusão](figura/matriz_confusao.png)

| Real \ Previsto | Good (+1) | Bad (-1) |
|---|---:|---:|
| Good (+1) | 46 | 0 |
| Bad (-1) | 6 | 19 |

Na direção representada pela tabela, seis amostras reais `bad` foram previstas como `good`, enquanto 19 foram classificadas corretamente.

| Métrica | Classe good (+1) | Classe bad (-1) | Média macro |
|---|---:|---:|---:|
| Precisão | 0,8846 | 1,0000 | 0,9423 |
| Recall | 1,0000 | 0,7600 | 0,8800 |
| F1-score | 0,9388 | 0,8636 | 0,9012 |
| Suporte | 46 | 25 | 71 |

| Média global | Precisão | Recall | F1-score | Suporte |
|---|---:|---:|---:|---:|
| Macro | 0,9423 | 0,8800 | 0,9012 | 71 |
| Ponderada | 0,9252 | 0,9155 | 0,9123 | 71 |

A acurácia global foi `91,55%`. Todas as amostras good foram recuperadas, mas 24% das amostras bad foram classificadas como good.

---

## 7. Regra de decisão e limiar

O limiar padrão foi variado pós-treinamento para observar o custo dos erros. Os resultados abaixo não alteram os pesos aprendidos.

| Limiar $t$ | Bad -> good | Good -> bad | Recall bad | Precisão good | Acurácia |
|---:|---:|---:|---:|---:|---:|
| 0,00 | 6 | 0 | 0,76 | 0,8846 | 0,9155 |
| 0,25 | 3 | 4 | 0,88 | 0,9333 | 0,9014 |
| 0,50 | 1 | 11 | 0,96 | 0,9722 | 0,8310 |
| 0,75 | 0 | 27 | 1,00 | 1,0000 | 0,6197 |

Elevar o limiar reduz a classificação de sinais bad como good, mas aumenta o número de alarmes falsos. Assim, o limiar correto depende da finalidade da aplicação:

- $t=0$: melhor acurácia e nenhum falso positivo do lado good/bad;
- $t=0{,}25$: redução significativa dos erros críticos com custo moderado;
- $t=0{,}50$: máxima cautela contra sinais bad, mas muitos alarms falsos;
- $t>0{,}50$: praticamente todos os sinais são considerados bad.

Por não haver conjunto de validação dedicado, o limiar não foi calibrado sobre o teste. Para uso real, ele deveria ser escolhido em dados de validação independentes.

---

## 8. Criticidade dos erros

Em monitoramento ionosférico, o erro mais crítico é declarar que não existe estrutura coerente (`good -> bad`) ou interpretar um retorno ruim como bom (`bad -> good`). Para segurança da operação, o nome da classe positive deve ser definido pelo objetivo do sistema.

Nesta análise, o maior risco operacional é um retorno bad ser liberado como good: uma falha real pode deixar de gerar investigação ou alguma ação corretiva. Por isso, o recall da classe bad é uma métrica mais importante que a acurácia isolada.

A comparação entre as duas direções mostra que o modelo original é conservador em relação à classe good: não erra nenhuma amostra good, mas deixa escapar seis amostras bad. Ajustar o limiar para $0{,}25$ reduz esse problema de seis para três casos.

---

## 9. Conclusão

Os experimentos demonstram que a ADALINE é adequada para este conjunto por tratar-se de um problema relativamente linear após a padronização. Os principais resultados foram:

1. o conjunto é limpo, com apenas um atributo constante removido;
2. a divisão manteve a proporção das classes e evitou vazamento;
3. o Z-score tornou o treinamento estável;
4. $\eta=10^{-3}$ apresentou a melhor convergência entre as taxas avaliadas;
5. a acurácia no teste foi `91,55%`;
6. o modelo acertou todas as amostras good e classificou corretamente 19 das 25 amostras bad;
7. o limiar padrão não é necessariamente o melhor para operações que exigem alta detecção da classe bad.

O código foi mantido separado do relatório e pode ser executado no notebook correspondente.

---

## 10. Referências

1. Datasets UCI Machine Learning Repository. **Ionosphere Dataset**.
2. WIDROW, B.; HOFF, M. E. Adaptive switching circuits. *1960 IRE WESCON Convention Record*, 1960.
3. Material didático da disciplina PAM0466 - Sistemas Inteligentes, UFERSA.
