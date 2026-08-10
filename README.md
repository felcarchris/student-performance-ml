# Student Performance ML

## Visao geral
Este projeto analisa o `Student Performance Data Set`, da UCI Machine Learning Repository, para classificar estudantes com risco de baixo desempenho academico. A estrutura foi reorganizada para melhorar leitura, reproducao e manutencao futura.

## Destaques
- projeto academico refatorado para formato de portfolio
- pipeline modular com `Pipeline` e `ColumnTransformer`
- comparacao entre `LogisticRegression` e `RandomForestClassifier`
- avaliacao em conjunto de teste separado, com foco em `recall`
- notebook final enxuto, apoiado por modulos reutilizaveis em `src/`

## Navegacao rapida
- notebook principal: [notebooks/student_performance_analysis.ipynb](notebooks/student_performance_analysis.ipynb)
- documentacao tecnica: [docs/project_explanation.md](docs/project_explanation.md)
- decisoes de modelagem: [docs/modeling_decisions.md](docs/modeling_decisions.md)
- roteiro de apresentacao: [docs/presentation_script.md](docs/presentation_script.md)

## Sobre este projeto
Este repositorio nasceu da refatoracao de um trabalho academico antigo de Machine Learning. O objetivo aqui nao e apresentar uma solucao de producao, e sim transformar um estudo educacional em um projeto de portfolio claro, executavel e tecnicamente mais consistente.

## Problema
Em contextos educacionais, identificar estudantes com risco de baixo desempenho pode ajudar a direcionar acompanhamentos e intervencoes. Neste projeto, o problema foi formulado como classificacao binaria.

## Objetivo
Prever se um estudante esta em risco de baixo desempenho academico com base em atributos pessoais, familiares, sociais e escolares.

Convencao adotada para a variavel-alvo:

- `target = 1`: aluno em risco, com nota final `G3 < 10`
- `target = 0`: aluno sem risco, com nota final `G3 >= 10`

## Fonte dos dados
Os dados vem do `Student Performance Data Set`, publicado pela UCI Machine Learning Repository:

- Dataset: https://archive.ics.uci.edu/dataset/320/student+performance
- Arquivo utilizado neste projeto: `student-mat.csv`

## Tecnologias utilizadas
- Python
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- Jupyter Notebook

## Estrutura do projeto
```text
student-performance-ml/
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- LICENSE
|-- data/
|   |-- raw/
|   `-- processed/
|-- notebooks/
|   |-- original/
|   |   `-- Trabalho Meg.ipynb
|   `-- student_performance_analysis.ipynb
|-- src/
|   |-- __init__.py
|   |-- data_loader.py
|   |-- preprocessing.py
|   |-- train_model.py
|   |-- evaluate_model.py
|   `-- visualization.py
|-- reports/
|   `-- figures/
`-- docs/
    |-- original/
    |-- project_explanation.md
    |-- presentation_script.md
    `-- modeling_decisions.md
```

## Metodologia
As principais etapas do projeto sao:

1. download e extracao do arquivo `student.zip`
2. leitura do arquivo `student-mat.csv`
3. analise exploratoria basica
4. criacao da variavel-alvo binaria
5. separacao entre treino e teste com `train_test_split(..., stratify=y)`
6. pre-processamento com `ColumnTransformer`
7. treinamento e comparacao de modelos
8. avaliacao com metricas de classificacao e graficos

## Modelos avaliados
- `LogisticRegression`
- `RandomForestClassifier`

O projeto usa a regressao logistica como baseline simples e a random forest como modelo mais flexivel para comparacao.

## Metricas utilizadas
- `accuracy`: proporcao total de previsoes corretas
- `precision`: quantos alunos previstos como em risco realmente estavam em risco
- `recall`: quantos alunos em risco foram corretamente identificados
- `F1-score`: equilibrio entre precision e recall
- `matriz de confusao`: distribuicao entre acertos e erros por classe
- `ROC-AUC`: capacidade de separacao entre as classes ao variar o limiar

## Resultados
O notebook refatorado compara os dois modelos em conjunto de teste separado e gera as metricas automaticamente. Na execucao validada desta refatoracao, os principais resultados foram:

- cenario principal, sem `G1` e `G2`: `LogisticRegression` obteve o melhor `recall` para a classe em risco (`0.69`) e `F1-score` de `0.58`
- cenario principal, sem `G1` e `G2`: `RandomForestClassifier` teve `accuracy` maior (`0.72`), mas `recall` menor (`0.42`) para estudantes em risco
- cenario alternativo, com `G1` e `G2`: os dois modelos tiveram desempenho muito mais alto, com destaque para `LogisticRegression` (`recall = 0.92`, `F1-score = 0.89`, `ROC-AUC = 0.99`)

Esses resultados reforcam por que o repositorio prioriza a abordagem sem `G1` e `G2`: incluir notas intermediarias torna a tarefa mais facil, mas tambem menos alinhada com a ideia de previsao antecipada.

O foco desta reorganizacao foi tornar os resultados reproduziveis e confiaveis, corrigindo problemas do notebook original, como:

- avaliacao no mesmo conjunto usado no treinamento
- ausencia de separacao estratificada entre treino e teste
- risco de vazamento de dados no escalonamento
- inconsistencias na definicao da variavel-alvo

## Decisoes de modelagem
- A classe positiva do problema passou a ser `target = 1`, representando aluno em risco.
- O limiar adotado foi `G3 < 10`, seguindo a interpretacao academica de desempenho insuficiente.
- A abordagem principal do projeto final remove `G1` e `G2`, para simular um cenario de previsao antes da divulgacao das notas intermediarias.
- Uma analise alternativa com `G1` e `G2` foi mantida no notebook para representar um cenario de monitoramento durante o periodo letivo.
- A metrica principal adotada foi `recall`, porque o custo de nao identificar um aluno em risco tende a ser mais relevante neste contexto exploratorio. O `F1-score` tambem e acompanhado para equilibrar interpretacao.

Mais detalhes estao em [docs/modeling_decisions.md](docs/modeling_decisions.md).

## Como executar localmente
1. Clone o repositorio:

```bash
git clone <url-do-repositorio>
cd student-performance-ml
```

2. Crie e ative um ambiente virtual:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

3. Instale as dependencias:

```bash
pip install -r requirements.txt
```

4. Execute o notebook:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/student_performance_analysis.ipynb
```

Se voce preferir explorar interativamente, abra `notebooks/student_performance_analysis.ipynb` no VS Code ou em outro frontend Jupyter ja instalado na sua maquina. Ao rodar o notebook, os graficos sao salvos automaticamente em `reports/figures/`.

## Testes e validacao

Use `pytest` para validar o fluxo principal e `nbconvert` para executar o notebook de ponta a ponta:

```bash
pytest
python scripts/validate_notebook.py notebooks/student_performance_analysis.ipynb
```

## Limitacoes
- A base e relativamente pequena para generalizacoes amplas.
- O conjunto de dados representa um contexto educacional especifico.
- O projeto foi mantido como estudo supervisionado introdutorio, nao como ferramenta real de decisao academica.
- A interpretacao dos resultados depende do cenario escolhido, especialmente na inclusao ou exclusao de `G1` e `G2`.

## Proximos passos
- testar outros limiares para definir risco academico
- avaliar tecnicas adicionais para lidar com possivel desbalanceamento
- comparar outros modelos simples, como `DecisionTreeClassifier` e `XGBoost`
- registrar resultados em arquivos versionados para facilitar comparacoes
- adicionar testes automatizados para funcoes centrais

## Autor
Christian Felcar

Desenvolvedor backend com foco em SQL, bancos de dados, automacoes, aplicacoes web, APIs, pipelines de dados e arquitetura de cloud.
