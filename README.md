# Detecção de Sites de Phishing com Lógica Fuzzy

Trabalho P2 de Inteligência Artificial (UEG, Sistemas para Internet).

## Estrutura
- `dados/phishing_uci.csv`: dataset *Phishing Websites* da UCI (11.055 linhas, 30 características + classe)
- `codigo/fuzzy_phishing.py`: limpeza dos dados, sistemas fuzzy, regra simples, árvores e métricas
- `codigo/graficos.py`: gera as figuras
- `resultados/`: métricas no teste, validação cruzada, matrizes de confusão, regras da árvore e correlações
- `figuras/`: gráficos
- `relatorio/`: artigo no template SBC (`main.tex`, `referencias.bib`, `sbc-template.sty`, `sbc.bst`, `figuras/`) e o PDF

## Como rodar
```bash
pip install -r requirements.txt
cd codigo
python fuzzy_phishing.py     # leva menos de 1 minuto
```

## Compilar o relatório
No Overleaf: envie a pasta `relatorio/` e compile `main.tex` (pdfLaTeX + BibTeX).

## Proposta inicial (para entregar antes)
1. **Integrantes:** Gustavo Henrique Cota Pinto e Luan Santos Cavalcante
2. **Título provisório:** Detecção de Sites de Phishing com Lógica Fuzzy: uma Comparação com Árvores de Decisão
3. **Problema:** sites de phishing imitam sites verdadeiros para roubar dados; modelos de aprendizado de máquina detectam bem, mas nem sempre explicam a decisão.
4. **Pergunta:** um sistema fuzzy com poucas regras, a partir de características da URL e do site, detecta phishing tão bem quanto uma árvore de decisão, mesmo sendo mais fácil de explicar?
5. **Hipótese:** o fuzzy fica um pouco abaixo da árvore, mas bem acima de uma regra simples; usar 4 entradas é melhor que usar 2.
6. **Técnica:** Sistema Fuzzy Mamdani (scikit-fuzzy), comparado com regra simples e árvore de decisão (scikit-learn).
7. **Dados:** dataset Phishing Websites (UCI), com características como HTTPS, idade do domínio, IP na URL e links da página.
8. **Métricas:** acurácia, precisão, recall, F1 e matriz de confusão; separação treino/teste (70/30) e validação cruzada de 5 partes.
9. **Referência:** Aburrous et al. (2010), *Intelligent phishing detection system for e-banking using fuzzy data mining*, Expert Systems with Applications 37(12):7913–7921.
