# Visão Computacional: 12 Frutas

Dê uma foto de uma fruta ao programa e ele retorna as classes mais prováveis. Dá para enviar uma imagem ou testar uma pasta inteira. O modelo treinado está incluído; a classificação roda localmente, em CPU, sem internet ou conta.

**Classes:** abacate, abacaxi, banana, kiwi, laranja, limão, maçã, manga, melancia, morango, pera e uva.

## Experimente

Com Python 3.11 ou 3.12, na raiz do repositório:

```bash
python -m venv .venv
```

Ative o ambiente com `.venv\Scripts\activate` no Prompt de Comando do Windows, `.venv\Scripts\Activate.ps1` no PowerShell ou `source .venv/bin/activate` no macOS/Linux. Depois:

```bash
python -m pip install -r requirements.txt
python classify.py examples --top 1
python classify.py caminho/para/foto.jpg --top 3
```

Para integrar em outro programa, use `--json`. As pontuações somam 100% entre as classes; elas não garantem que a foto contenha uma das frutas conhecidas.

## Como funciona

1. `vision.py` redimensiona a imagem, separa o fundo branco e extrai cor, textura e silhueta.
2. `train.py` ajusta uma regressão logística multiclasse com esses descritores e grava os pesos.
3. `classify.py` usa os mesmos descritores e os pesos para ordenar as previsões.

O modelo é voltado para **uma fruta centralizada, com fundo claro e iluminação uniforme**. Não detecta várias frutas na cena e não foi validado em fotos feitas com celular.

## Treine e confira os resultados

```bash
python -m pip install -r requirements-dev.txt
python dataset.py
python train.py
python evaluate.py
python -m unittest discover -s tests -v
```


**Resultado medido:** 357 de 360 imagens corretas (**99,17%**) no teste do Fruits-360, após treinar com 864 imagens. Nas 12 fotos de exemplo, o programa acertou todas. Esse resultado não mede desempenho em fotos do cotidiano.

A separação para treino e teste segue a do [Fruits-360](DATASET.md). O teste não participa do treinamento. O arquivo [metrics.json](metrics.json) guarda o resultado geral, o detalhamento por classe e a matriz de confusão. As 12 [fotos de exemplo](examples/) vêm do split de teste.
