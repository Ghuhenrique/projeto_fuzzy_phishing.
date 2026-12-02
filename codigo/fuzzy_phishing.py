"""
Detecção de sites de phishing com Sistema Fuzzy
Trabalho P2 - Inteligência Artificial (UEG - Sistemas para Internet)

Pergunta: um sistema fuzzy com poucas regras, usando características da URL e
do site, detecta phishing tão bem quanto uma árvore de decisão, mesmo sendo
mais fácil de explicar?

Comparamos:
  - Regra simples: phishing se o site não tem HTTPS confiável E o domínio tem
    menos de 6 meses
  - Fuzzy-2: 2 entradas (URL e Segurança), 9 regras
  - Fuzzy-4: 4 entradas (URL, Segurança, Conteúdo e Popularidade), 11 regras
  - Fuzzy-Top2: 2 entradas = as 2 características mais ligadas ao phishing
    no conjunto de treino, 9 regras
  - Árvore de decisão com profundidade 3 (no máximo 8 regras)
  - Árvore de decisão sem limite de profundidade

Como rodar:  python fuzzy_phishing.py
"""

import os
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

PASTA = os.path.dirname(os.path.abspath(__file__))
ARQ_DADOS = os.path.join(PASTA, "..", "dados", "phishing_uci.csv")
PASTA_RES = os.path.join(PASTA, "..", "resultados")
PASTA_FIG = os.path.join(PASTA, "..", "figuras")
os.makedirs(PASTA_RES, exist_ok=True)
os.makedirs(PASTA_FIG, exist_ok=True)

SEMENTE = 42

# Nomes das 30 colunas + classe, na ordem do arquivo original da UCI.
# Valores: 1 = parece legítimo, 0 = suspeito, -1 = parece phishing.
# Classe (Result): 1 = legítimo, -1 = phishing.
COLUNAS = [
    "having_IP_Address", "URL_Length", "Shortining_Service", "having_At_Symbol",
    "double_slash_redirecting", "Prefix_Suffix", "having_Sub_Domain",
    "SSLfinal_State", "Domain_registeration_length", "Favicon", "port",
    "HTTPS_token", "Request_URL", "URL_of_Anchor", "Links_in_tags", "SFH",
    "Submitting_to_email", "Abnormal_URL", "Redirect", "on_mouseover",
    "RightClick", "popUpWidnow", "Iframe", "age_of_domain", "DNSRecord",
    "web_traffic", "Page_Rank", "Google_Index", "Links_pointing_to_page",
    "Statistical_report", "Result",
]

# Agrupamos as características em 4 indicadores, pelo significado de cada uma
GRUPOS = {
    "url": ["having_IP_Address", "URL_Length", "having_At_Symbol",
            "Prefix_Suffix", "having_Sub_Domain"],
    "seguranca": ["SSLfinal_State", "age_of_domain", "DNSRecord"],
    "conteudo": ["Request_URL", "URL_of_Anchor", "Links_in_tags", "SFH"],
    "popularidade": ["web_traffic", "Page_Rank", "Google_Index"],
}


# ---------------------------------------------------------------------------
# 1. Dados
# ---------------------------------------------------------------------------
def carregar_dados():
    df = pd.read_csv(ARQ_DADOS, header=None, names=COLUNAS)
    total = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Linhas no arquivo: {total} | sem duplicatas: {len(df)}")

    # alvo: 1 = phishing, 0 = legítimo (phishing é a classe "positiva")
    df["phishing"] = (df["Result"] == -1).astype(int)

    # cada indicador é a média das características do grupo (-1 a 1)
    for nome, cols in GRUPOS.items():
        df[nome] = df[cols].mean(axis=1)
    return df


# ---------------------------------------------------------------------------
# 2. Regra simples (linha de base)
# ---------------------------------------------------------------------------
def regra_simples(df):
    sem_https_confiavel = df["SSLfinal_State"] != 1
    dominio_novo = df["age_of_domain"] == -1      # menos de 6 meses
    return (sem_https_confiavel & dominio_novo).astype(int).values


# ---------------------------------------------------------------------------
# 3. Sistemas fuzzy
# ---------------------------------------------------------------------------
def criar_entrada(nome):
    """Entrada de -1 (parece phishing) a 1 (parece legítimo), com 3 termos."""
    var = ctrl.Antecedent(np.linspace(-1, 1, 201), nome)
    var["suspeito"] = fuzz.trapmf(var.universe, [-1, -1, -0.6, 0])
    var["neutro"] = fuzz.trimf(var.universe, [-0.6, 0, 0.6])
    var["confiavel"] = fuzz.trapmf(var.universe, [0, 0.6, 1, 1])
    return var


def criar_saida():
    """Saída: risco de phishing de 0 a 100."""
    risco = ctrl.Consequent(np.linspace(0, 100, 101), "risco")
    risco["baixo"] = fuzz.trapmf(risco.universe, [0, 0, 20, 45])
    risco["medio"] = fuzz.trimf(risco.universe, [25, 50, 75])
    risco["alto"] = fuzz.trapmf(risco.universe, [55, 80, 100, 100])
    return risco


def criar_fuzzy2():
    url = criar_entrada("url")
    seg = criar_entrada("seguranca")
    risco = criar_saida()
    # 9 regras: todas as combinações de URL x Segurança
    regras = [
        ctrl.Rule(seg["suspeito"] & url["suspeito"], risco["alto"]),
        ctrl.Rule(seg["suspeito"] & url["neutro"], risco["alto"]),
        ctrl.Rule(seg["suspeito"] & url["confiavel"], risco["medio"]),
        ctrl.Rule(seg["neutro"] & url["suspeito"], risco["alto"]),
        ctrl.Rule(seg["neutro"] & url["neutro"], risco["medio"]),
        ctrl.Rule(seg["neutro"] & url["confiavel"], risco["baixo"]),
        ctrl.Rule(seg["confiavel"] & url["suspeito"], risco["medio"]),
        ctrl.Rule(seg["confiavel"] & url["neutro"], risco["baixo"]),
        ctrl.Rule(seg["confiavel"] & url["confiavel"], risco["baixo"]),
    ]
    return ctrl.ControlSystem(regras), ["url", "seguranca"], regras


def criar_fuzzy4():
    url = criar_entrada("url")
    seg = criar_entrada("seguranca")
    cont = criar_entrada("conteudo")
    pop = criar_entrada("popularidade")
    risco = criar_saida()
    # 11 regras escritas "à mão", pensando como um analista de segurança
    regras = [
        ctrl.Rule(seg["suspeito"] & cont["suspeito"], risco["alto"]),
        ctrl.Rule(seg["suspeito"] & pop["suspeito"], risco["alto"]),
        ctrl.Rule(cont["suspeito"] & url["suspeito"], risco["alto"]),
        ctrl.Rule(cont["suspeito"] & pop["suspeito"], risco["alto"]),
        ctrl.Rule(seg["confiavel"] & cont["confiavel"], risco["baixo"]),
        ctrl.Rule(seg["confiavel"] & pop["confiavel"], risco["baixo"]),
        ctrl.Rule(cont["confiavel"] & url["confiavel"], risco["baixo"]),
        ctrl.Rule(seg["neutro"], risco["medio"]),
        ctrl.Rule(cont["neutro"], risco["medio"]),
        ctrl.Rule(seg["suspeito"] & cont["confiavel"], risco["medio"]),
        ctrl.Rule(seg["confiavel"] & cont["suspeito"], risco["medio"]),
    ]
    return ctrl.ControlSystem(regras), ["url", "seguranca", "conteudo", "popularidade"], regras


def criar_fuzzy_top2(col_a, col_b):
    """Mesmas 9 regras do Fuzzy-2, mas usando direto as 2 características
    mais fortes (escolhidas pela correlação no conjunto de treino)."""
    a = criar_entrada(col_a)
    b = criar_entrada(col_b)
    risco = criar_saida()
    tabela = {
        ("suspeito", "suspeito"): "alto", ("suspeito", "neutro"): "alto",
        ("suspeito", "confiavel"): "medio", ("neutro", "suspeito"): "alto",
        ("neutro", "neutro"): "medio", ("neutro", "confiavel"): "baixo",
        ("confiavel", "suspeito"): "medio", ("confiavel", "neutro"): "baixo",
        ("confiavel", "confiavel"): "baixo",
    }
    regras = [ctrl.Rule(a[i] & b[j], risco[saida]) for (i, j), saida in tabela.items()]
    return ctrl.ControlSystem(regras), [col_a, col_b], regras


def aplicar_fuzzy(sistema, entradas, df, limiar=50):
    """Calcula o risco de cada site. Risco >= limiar -> phishing."""
    sim = ctrl.ControlSystemSimulation(sistema)
    # muitos sites têm os mesmos valores de entrada: calculamos cada combinação uma vez
    combinacoes = df[entradas].drop_duplicates()
    tabela = {}
    for _, linha in combinacoes.iterrows():
        for e in entradas:
            sim.input[e] = linha[e]
        sim.compute()
        tabela[tuple(linha.values)] = sim.output["risco"]
    risco = np.array([tabela[tuple(v)] for v in df[entradas].values])
    return (risco >= limiar).astype(int), risco


# ---------------------------------------------------------------------------
# 4. Métricas
# ---------------------------------------------------------------------------
def metricas(y, pred):
    return {
        "acuracia": accuracy_score(y, pred),
        "precisao": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
    }


def main():
    df = carregar_dados()
    print("Classes:", df["phishing"].value_counts().to_dict(), "(1 = phishing)")
    X_todas = df[COLUNAS[:-1]]
    y = df["phishing"].values

    # Separamos 30% dos sites para o teste final. As regras fuzzy foram
    # pensadas olhando só os 70% de treino.
    idx_treino, idx_teste = train_test_split(
        np.arange(len(df)), test_size=0.3, stratify=y, random_state=SEMENTE)

    fuzzy2, ent2, regras2 = criar_fuzzy2()
    fuzzy4, ent4, regras4 = criar_fuzzy4()

    # as 2 características mais ligadas ao phishing (só nos dados de treino)
    treino = df.iloc[idx_treino]
    correl = treino[COLUNAS[:-1]].corrwith(treino["Result"]).sort_values(ascending=False)
    correl.to_csv(os.path.join(PASTA_RES, "correlacao_treino.csv"), header=["correlacao"])
    top2 = list(correl.index[:2])
    print("Top 2 características no treino:", top2, correl.iloc[:2].round(3).tolist())
    fuzzyt, entt, regrast = criar_fuzzy_top2(*top2)

    # previsões para todos os sites (fuzzy e regra simples não "treinam")
    prev = {
        "Regra simples": regra_simples(df),
        "Fuzzy-2": aplicar_fuzzy(fuzzy2, ent2, df)[0],
        "Fuzzy-4": aplicar_fuzzy(fuzzy4, ent4, df)[0],
        "Fuzzy-Top2": aplicar_fuzzy(fuzzyt, entt, df)[0],
    }
    risco4 = aplicar_fuzzy(fuzzy4, ent4, df)[1]

    # árvores: treinam nos 70% e preveem os 30%
    arvores = {
        "Árvore (prof. 3)": DecisionTreeClassifier(max_depth=3, random_state=SEMENTE),
        "Árvore completa": DecisionTreeClassifier(random_state=SEMENTE),
    }
    for nome, arv in arvores.items():
        arv.fit(X_todas.iloc[idx_treino], y[idx_treino])
        p = np.zeros(len(df), dtype=int)
        p[idx_teste] = arv.predict(X_todas.iloc[idx_teste])
        prev[nome] = p

    ordem = ["Regra simples", "Fuzzy-2", "Fuzzy-4", "Fuzzy-Top2", "Árvore (prof. 3)", "Árvore completa"]
    n_regras = {"Regra simples": 1, "Fuzzy-2": len(regras2), "Fuzzy-4": len(regras4),
                "Fuzzy-Top2": len(regrast),
                "Árvore (prof. 3)": arvores["Árvore (prof. 3)"].get_n_leaves(),
                "Árvore completa": arvores["Árvore completa"].get_n_leaves()}

    # --- Resultados no conjunto de teste ---
    linhas, matrizes = [], {}
    for nome in ordem:
        m = metricas(y[idx_teste], prev[nome][idx_teste])
        m["metodo"], m["n_regras"] = nome, n_regras[nome]
        linhas.append(m)
        matrizes[nome] = confusion_matrix(y[idx_teste], prev[nome][idx_teste], labels=[0, 1])
    res = pd.DataFrame(linhas)[["metodo", "n_regras", "acuracia", "precisao", "recall", "f1"]]
    res.to_csv(os.path.join(PASTA_RES, "resultados_teste.csv"), index=False)
    print("\n=== Conjunto de teste (30%) ===")
    print(res.round(3).to_string(index=False))

    # resultado também no treino (para mostrar que o fuzzy não "decorou" o treino)
    res_treino = pd.DataFrame([{**metricas(y[idx_treino], prev[n][idx_treino]), "metodo": n}
                               for n in ["Regra simples", "Fuzzy-2", "Fuzzy-4", "Fuzzy-Top2"]])
    res_treino.to_csv(os.path.join(PASTA_RES, "resultados_treino_fuzzy.csv"), index=False)
    print("\n=== Treino (70%) - métodos sem aprendizado ===")
    print(res_treino.round(3).to_string(index=False))

    with open(os.path.join(PASTA_RES, "matrizes_confusao.txt"), "w") as f:
        for nome, mc in matrizes.items():
            f.write(f"{nome}\n  real legítimo: {mc[0]}\n  real phishing: {mc[1]}\n\n")

    # --- Validação cruzada (5 partes) para ver se os resultados se mantêm ---
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    cv_linhas = []
    for parte, (tr, te) in enumerate(cv.split(X_todas, y), start=1):
        for nome in ordem:
            if nome.startswith("Árvore"):
                prof = 3 if "3" in nome else None
                arv = DecisionTreeClassifier(max_depth=prof, random_state=SEMENTE)
                arv.fit(X_todas.iloc[tr], y[tr])
                p = arv.predict(X_todas.iloc[te])
            else:
                p = prev[nome][te]
            cv_linhas.append({"metodo": nome, "parte": parte, **metricas(y[te], p)})
    cv_df = pd.DataFrame(cv_linhas)
    cv_df.to_csv(os.path.join(PASTA_RES, "validacao_cruzada.csv"), index=False)
    cv_resumo = cv_df.groupby("metodo")[["acuracia", "precisao", "recall", "f1"]].agg(["mean", "std"])
    cv_resumo = cv_resumo.reindex(ordem)
    cv_resumo.to_csv(os.path.join(PASTA_RES, "validacao_cruzada_resumo.csv"))
    print("\n=== Validação cruzada (5 partes): média e desvio ===")
    print(cv_resumo.round(3).to_string())

    # regras aprendidas pela árvore rasa (para comparar com as regras fuzzy)
    texto_arvore = export_text(arvores["Árvore (prof. 3)"], feature_names=COLUNAS[:-1])
    with open(os.path.join(PASTA_RES, "regras_arvore_prof3.txt"), "w") as f:
        f.write(texto_arvore)
    print("\nRegras da árvore de profundidade 3:\n" + texto_arvore)

    import graficos
    graficos.gerar(res, matrizes, df, risco4, idx_teste, arvores["Árvore (prof. 3)"], COLUNAS[:-1])


if __name__ == "__main__":
    main()
