# Detecção de Fraudes em Cartões de Crédito com Machine Learning

## 1. Sobre o projeto

Neste projeto, desenvolvi um estudo de detecção de fraudes em transações de cartões de crédito utilizando Python e técnicas de Machine Learning.

O principal desafio foi trabalhar com uma base de dados extremamente desbalanceada, na qual aproximadamente **99,83% das transações são normais e apenas 0,17% são fraudulentas**.

Nesse cenário, a acurácia não é suficiente para avaliar um modelo. Um algoritmo poderia classificar praticamente todas as transações como normais e ainda apresentar uma acurácia muito alta, mas falhar justamente na identificação das fraudes.

Por esse motivo, concentrei minha avaliação nas métricas **Precisão (Precision), Recall e F1-Score**, que permitem entender melhor o desempenho dos modelos na identificação da classe 1, correspondente às fraudes.

## 2. Preparação dos dados

Durante a preparação da base, realizei algumas etapas para organizar os dados e melhorar o processo de treinamento dos modelos:

- Apliquei a transformação `np.log1p` na variável `Amount`, criando a coluna `Amount_log`, para reduzir a assimetria dos valores das transações.
- Separei as variáveis preditoras (`X`) da variável alvo (`y`), que representa a classificação da transação como normal ou fraudulenta.
- Dividi os dados em conjuntos de treinamento e teste, utilizando a proporção de 80% para treino e 20% para teste.
- Utilizei `stratify=y` para manter a proporção entre as classes na divisão dos dados.
- Apliquei o `StandardScaler` para padronizar as variáveis, ajustando o escalonador somente nos dados de treinamento e utilizando a transformação aprendida nos dados de teste.

Essa organização ajudou a evitar o vazamento de informações do conjunto de teste para o treinamento e permitiu avaliar os modelos de maneira mais adequada.

## 3. Comparação dos modelos

Para identificar qual modelo apresentava melhores resultados, testei três algoritmos de classificação: Regressão Logística, Random Forest e XGBoost.

Os resultados abaixo consideram a identificação da classe 1 (fraude):

| Modelo | Precisão | Recall | F1-Score |
|---|---:|---:|---:|
| Regressão Logística | 0,83 | 0,65 | 0,73 |
| Random Forest | 0,96 | 0,74 | 0,84 |
| XGBoost | 0,90 | 0,80 | 0,84 |

A Regressão Logística foi utilizada como modelo de referência (baseline). O Random Forest apresentou maior precisão, enquanto o XGBoost conseguiu identificar uma quantidade maior de fraudes, apresentando o maior Recall entre os três modelos.

Os resultados mostraram que não basta escolher um modelo pela acurácia. É necessário avaliar o equilíbrio entre identificar fraudes e evitar classificações incorretas de transações normais.

## 4. Ajustes, experimentos e interpretação dos resultados

Além da comparação inicial, realizei experimentos para entender como diferentes configurações poderiam alterar o desempenho dos modelos.

### Ajuste do limiar de classificação

Utilizando um Pipeline com Regressão Logística, testei a redução do limiar de classificação de 0,5 para 0,3.

Com essa alteração, obtive os seguintes resultados:

- Precisão: 0,76
- Recall: 0,69
- F1-Score: 0,72

O experimento mostrou que reduzir o limiar pode aumentar a capacidade do modelo de identificar fraudes, mas também pode gerar mais falsos positivos, reduzindo a precisão.

### Otimização com GridSearchCV

Também utilizei `GridSearchCV` com `scoring='recall'` para buscar uma configuração que priorizasse a identificação de fraudes.

O resultado foi:

- Recall: 0,92
- Precisão: 0,06
- F1-Score: 0,11

Esse experimento foi importante para demonstrar que otimizar somente o Recall pode gerar um modelo que identifica quase todas as fraudes, mas também classifica muitas transações normais incorretamente.

Na prática, isso mostra que a escolha das métricas e dos parâmetros precisa considerar o objetivo do problema e o impacto dos erros.

### Interpretação com SHAP

Utilizei SHAP para investigar quais variáveis tiveram maior influência nas previsões do modelo XGBoost.

Na análise, identifiquei as variáveis **V2, V4 e V14** entre as que apresentaram maior influência na classificação.

Essa etapa foi importante para ir além da avaliação dos resultados e buscar entender melhor como o modelo utiliza as informações disponíveis para realizar suas previsões.

## 5. O que desenvolvi além das aulas

Durante o desenvolvimento, procurei aplicar boas práticas e realizar experimentos adicionais para compreender melhor o funcionamento dos modelos.

Entre minhas escolhas, destaco:

- Realizar a divisão entre treino e teste antes de ajustar o `StandardScaler`, evitando vazamento de dados.
- Utilizar `stratify=y` para preservar a proporção das classes na divisão dos dados.
- Experimentar o uso de `Pipeline` para organizar as etapas de padronização e treinamento.
- Testar diferentes limiares de classificação para observar o impacto na Precisão e no Recall.
- Utilizar `GridSearchCV` com foco em Recall e analisar os efeitos dessa escolha sobre as demais métricas.
- Aplicar SHAP para investigar a influência das variáveis nas previsões do XGBoost.

Com esse projeto, consegui compreender melhor os desafios de trabalhar com dados desbalanceados, comparar algoritmos de classificação e perceber que a escolha de um modelo depende não apenas de seu desempenho numérico, mas também do objetivo do problema que se deseja resolver.

Este estudo contribuiu para consolidar meus conhecimentos em Python, análise de dados e Machine Learning, além de reforçar a importância de avaliar os resultados de forma crítica e buscar soluções que façam sentido para situações reais.
