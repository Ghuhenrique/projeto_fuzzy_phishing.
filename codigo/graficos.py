"""Figuras do relatório."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import skfuzzy as fuzz

PASTA_FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figuras")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})
CORES = ["#9e9e9e", "#aed6f1", "#5dade2", "#1f618d", "#e59866", "#a04000"]


def pertinencia():
    x = np.linspace(-1, 1, 201)
    r = np.linspace(0, 100, 101)
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.8))
    ax[0].plot(x, fuzz.trapmf(x, [-1, -1, -0.6, 0]), lw=2, color="#c0392b", label="suspeito")
    ax[0].plot(x, fuzz.trimf(x, [-0.6, 0, 0.6]), lw=2, color="#7f8c8d", label="neutro")
    ax[0].plot(x, fuzz.trapmf(x, [0, 0.6, 1, 1]), lw=2, color="#27ae60", label="confiável")
    ax[0].set_title("Entradas (URL, Segurança, Conteúdo, Popularidade)", fontsize=9)
    ax[0].set_xlabel("Indicador (-1 = parece phishing, 1 = parece legítimo)")
    ax[1].plot(r, fuzz.trapmf(r, [0, 0, 20, 45]), lw=2, color="#27ae60", label="baixo")
    ax[1].plot(r, fuzz.trimf(r, [25, 50, 75]), lw=2, color="#f39c12", label="médio")
    ax[1].plot(r, fuzz.trapmf(r, [55, 80, 100, 100]), lw=2, color="#c0392b", label="alto")
    ax[1].axvline(50, color="k", ls=":", lw=1)
    ax[1].set_title("Saída: risco de phishing", fontsize=9)
    ax[1].set_xlabel("Risco (0 a 100)  -  limiar = 50")
    for a in ax:
        a.set_ylabel("Pertinência")
        a.set_ylim(0, 1.08)
        a.legend(fontsize=8, frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA_FIG, "pertinencia.png"))
    plt.close(fig)


def barras(res):
    metr = ["acuracia", "precisao", "recall", "f1"]
    rot = ["Acurácia", "Precisão", "Recall", "F1"]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    larg = 0.135
    for i, (_, linha) in enumerate(res.iterrows()):
        pos = np.arange(4) + (i - 2.5) * larg
        ax.bar(pos, [linha[m] for m in metr], larg, color=CORES[i], label=linha["metodo"])
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(rot)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Valor no teste")
    ax.legend(fontsize=8, frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA_FIG, "metricas.png"))
    plt.close(fig)


def matrizes(mats):
    nomes = ["Regra simples", "Fuzzy-4", "Fuzzy-Top2", "Árvore (prof. 3)"]
    fig, ax = plt.subplots(1, 4, figsize=(10, 2.7))
    for a, nome in zip(ax, nomes):
        mc = mats[nome]
        a.imshow(mc, cmap="Blues")
        for i in range(2):
            for j in range(2):
                a.text(j, i, mc[i, j], ha="center", va="center", fontsize=11,
                       color="white" if mc[i, j] > mc.max() * 0.6 else "black")
        a.set_xticks([0, 1])
        a.set_xticklabels(["legítimo", "phishing"], fontsize=8)
        a.set_yticks([0, 1])
        a.set_yticklabels(["legítimo", "phishing"], fontsize=8)
        a.set_xlabel("Previsto", fontsize=8)
        a.set_title(nome, fontsize=9)
        for s in a.spines.values():
            s.set_visible(False)
    ax[0].set_ylabel("Real", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA_FIG, "matrizes.png"))
    plt.close(fig)


def histograma_risco(df, risco, idx_teste):
    y = df["phishing"].values[idx_teste]
    r = risco[idx_teste]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    bins = np.linspace(0, 100, 26)
    ax.hist(r[y == 0], bins=bins, alpha=0.7, color="#27ae60", label="Sites legítimos")
    ax.hist(r[y == 1], bins=bins, alpha=0.7, color="#c0392b", label="Sites de phishing")
    ax.axvline(50, color="k", ls=":", lw=1)
    ax.set_xlabel("Risco calculado pelo Fuzzy-4")
    ax.set_ylabel("Nº de sites")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA_FIG, "histograma_risco.png"))
    plt.close(fig)


def arvore(arv, nomes):
    fig, ax = plt.subplots(figsize=(12, 4.5))
    plot_tree(arv, feature_names=nomes, class_names=["legítimo", "phishing"],
              filled=True, impurity=False, proportion=True, fontsize=7, ax=ax)
    fig.savefig(os.path.join(PASTA_FIG, "arvore_prof3.png"))
    plt.close(fig)


def gerar(res, mats, df, risco4, idx_teste, arv3, nomes):
    pertinencia()
    barras(res)
    matrizes(mats)
    histograma_risco(df, risco4, idx_teste)
    arvore(arv3, nomes)
