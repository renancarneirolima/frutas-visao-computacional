# Dados: Fruits-360

O recorte usa [Fruits-360 100×100](https://github.com/fruits-360/fruits-360-100x100/tree/4a3e02797b3c954df5e694d521017fb6d0191152), com crédito a Mihai Oltean e Horea Mureșan conforme a documentação da base. As imagens têm licença [CC BY-SA 4.0](https://github.com/fruits-360/fruits-360-100x100/blob/4a3e02797b3c954df5e694d521017fb6d0191152/LICENSE). O conjunto completo não é incluído no repositório.

São 12 classes: abacate, abacaxi, banana, kiwi, laranja, limão, maçã, manga, melancia, morango, pera e uva.

`python dataset.py` baixa 72 imagens por classe de `Training` e 30 por classe de `Test`. A seleção é registrada em `dataset-index.json`, para que o download não dependa de consultas à API do GitHub. É determinística e inclui diferentes variedades quando disponíveis. O manifesto grava a revisão da fonte e os hashes SHA-256. O teste usa o split original da base e o downloader verifica a ausência de arquivos byte a byte idênticos entre os dois splits. Fotos parecidas, de uma mesma sessão, ainda podem ocorrer.

O Fruits-360 usa objetos isolados em fundo branco. Resultado no conjunto de teste não equivale a desempenho em fotos naturais, cenas com várias frutas ou espécies não treinadas.
