"""
PROJET 6 : Thermomètre numérique avec correction de non-linéarité (LM35)
Master 1 - Génie Mécanique - Instrumentation
==========================================================================
Étapes :
  1. Générer / charger les données d'étalonnage (CSV)
  2. Calculer la température linéaire : T_lin = Vout × 100
  3. Calculer l'erreur linéaire : erreur = T_lin - T_réelle
  4. Ajuster un polynôme de degré n : correction = f(Vout)
  5. Appliquer la correction : T_corr = T_lin - correction
  6. Comparer les erreurs avant/après correction
  7. Afficher les courbes

Dépendances : numpy, matplotlib
  pip install numpy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import csv

# ─────────────────────────────────────────────
# PARAMÈTRES
# ─────────────────────────────────────────────
N_POINTS = 20          # nombre de points d'étalonnage
DEGRE    = 2           # degré du polynôme de correction (1, 2, 3 ou 4)
CSV_FILE = "etalonnage_LM35.csv"
GENERER  = True        # True = simuler les données, False = lire le CSV


# ─────────────────────────────────────────────
# 1. GÉNÉRATION / CHARGEMENT DES DONNÉES
# ─────────────────────────────────────────────

def generer_donnees(n=N_POINTS, seed=42):
    """
    Simule un capteur LM35 avec non-linéarité sinusoïdale + bruit.
    Retourne : Vout (V), T_reelle (°C)
    """
    np.random.seed(seed)
    T_reelle = np.linspace(0, 100, n)
    nonlin   = (1.8 * np.sin(T_reelle * np.pi / 100)
              + 0.8 * np.sin(T_reelle * np.pi / 50)
              - 0.5)
    bruit    = np.random.uniform(-0.15, 0.15, n)
    Vout     = (T_reelle + nonlin + bruit) / 100.0
    return Vout, T_reelle


def sauvegarder_csv(Vout, T_reelle, fichier=CSV_FILE):
    """Sauvegarde les données brutes dans un fichier CSV."""
    with open(fichier, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Vout_V", "T_reelle_C"])
        for v, t in zip(Vout, T_reelle):
            writer.writerow([round(v, 4), round(t, 2)])
    print(f"[OK] Données sauvegardées dans '{fichier}'")


def charger_csv(fichier=CSV_FILE):
    """Charge les données depuis un CSV (colonnes : Vout_V, T_reelle_C)."""
    Vout, T_reelle = [], []
    with open(fichier, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            Vout.append(float(row["Vout_V"]))
            T_reelle.append(float(row["T_reelle_C"]))
    return np.array(Vout), np.array(T_reelle)


# ─────────────────────────────────────────────
# 2-5. CORRECTION POLYNOMIALE
# ─────────────────────────────────────────────

def correction_polynomiale(Vout, T_reelle, degre=DEGRE):
    """
    Calcule la correction polynomiale et retourne tous les résultats.
    """
    # Étape 2 : température linéaire
    T_lin = Vout * 100.0

    # Étape 3 : erreur linéaire
    erreur_lin = T_lin - T_reelle

    # Étape 4 : ajustement du polynôme (numpy, coefficients ordre décroissant)
    coeffs = np.polyfit(Vout, erreur_lin, degre)
    poly   = np.poly1d(coeffs)

    # Étape 5 : correction appliquée
    correction = poly(Vout)
    T_corr     = T_lin - correction

    # Étape 6 : erreur après correction
    erreur_corr = T_corr - T_reelle

    return {
        "T_lin"       : T_lin,
        "erreur_lin"  : erreur_lin,
        "coeffs"      : coeffs,
        "poly"        : poly,
        "T_corr"      : T_corr,
        "erreur_corr" : erreur_corr,
    }


# ─────────────────────────────────────────────
# 6. RAPPORT TEXTE
# ─────────────────────────────────────────────

def afficher_rapport(Vout, T_reelle, res, degre=DEGRE):
    """Affiche le rapport synthétique dans la console."""
    sep = "─" * 64
    print(sep)
    print("  RAPPORT — Correction polynomiale LM35")
    print(sep)

    # Coefficients du polynôme
    print(f"\n  Polynôme de degré {degre} : correction = f(Vout)")
    termes = []
    for i, c in enumerate(res["coeffs"]):
        puissance = degre - i
        if   puissance == 0: termes.append(f"{c:+.5f}")
        elif puissance == 1: termes.append(f"{c:+.5f}·Vout")
        else:                termes.append(f"{c:+.5f}·Vout^{puissance}")
    print("  f(Vout) = " + "  ".join(termes))

    # Statistiques d'erreur
    max_avant = np.max(np.abs(res["erreur_lin"]))
    max_apres = np.max(np.abs(res["erreur_corr"]))
    rms_avant = np.sqrt(np.mean(res["erreur_lin"] ** 2))
    rms_apres = np.sqrt(np.mean(res["erreur_corr"] ** 2))
    amelio    = (max_avant - max_apres) / max_avant * 100

    print(f"\n  {'':30s}  {'Avant':>10s}  {'Après':>10s}")
    print(f"  {'Erreur max (°C)':30s}  {max_avant:>10.3f}  {max_apres:>10.3f}")
    print(f"  {'Erreur RMS (°C)':30s}  {rms_avant:>10.3f}  {rms_apres:>10.3f}")
    print(f"\n  Amélioration erreur max : {amelio:.1f} %")

    # Tableau point par point
    print(f"\n  {'Vout(V)':>8}  {'T_réelle':>9}  {'T_lin':>7}  "
          f"{'T_corr':>7}  {'Err avant':>10}  {'Err après':>10}")
    print("  " + "─" * 64)
    for i in range(len(Vout)):
        print(f"  {Vout[i]:8.4f}  {T_reelle[i]:9.2f}  "
              f"{res['T_lin'][i]:7.2f}  {res['T_corr'][i]:7.2f}  "
              f"{res['erreur_lin'][i]:+10.3f}  {res['erreur_corr'][i]:+10.3f}")
    print(sep)


# ─────────────────────────────────────────────
# 7. VISUALISATION
# ─────────────────────────────────────────────

def tracer_graphiques(Vout, T_reelle, res, degre=DEGRE):
    """Génère 3 graphiques et sauvegarde l'image."""

    BLEU  = "#378ADD"
    GRIS  = "#888780"
    VERT  = "#1D9E75"
    ROUGE = "#E24B4A"

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(
        f"Projet 6 — Thermomètre LM35 : Correction polynomiale (degré {degre})",
        fontsize=14, fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.35)

    # ── Graphique 1 (haut, pleine largeur) : températures ──
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(T_reelle, res["T_lin"],  color=GRIS,  lw=1.5,
             marker="o", ms=4, label="T_lin = Vout × 100")
    ax1.plot(T_reelle, res["T_corr"], color=VERT,  lw=2,
             marker="s", ms=5, label="T_corr (après correction)")
    ax1.plot(T_reelle, T_reelle,      color=BLEU,  lw=1.5,
             ls="--", label="T_réelle (référence)")
    ax1.set_xlabel("T_réelle (°C)")
    ax1.set_ylabel("Température (°C)")
    ax1.set_title("Comparaison des températures")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # ── Graphique 2 (bas gauche) : erreurs ──
    ax2 = fig.add_subplot(gs[1, 0])
    x   = np.arange(len(T_reelle))
    w   = 0.35
    ax2.bar(x - w/2, res["erreur_lin"],  width=w,
            color=ROUGE, alpha=0.75, label="Erreur avant")
    ax2.bar(x + w/2, res["erreur_corr"], width=w,
            color=VERT,  alpha=0.75, label="Erreur après")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xlabel("Point d'étalonnage")
    ax2.set_ylabel("Erreur (°C)")
    ax2.set_title("Erreur avant / après correction")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, axis="y")

    # ── Graphique 3 (bas droite) : courbe de correction ──
    ax3 = fig.add_subplot(gs[1, 1])
    Vout_dense = np.linspace(Vout.min(), Vout.max(), 200)
    corr_dense = res["poly"](Vout_dense)
    ax3.plot(Vout_dense * 100, corr_dense, color=BLEU, lw=2,
             label=f"Polynôme degré {degre}")
    ax3.scatter(Vout * 100, res["erreur_lin"], color=ROUGE,
                zorder=5, label="Erreur mesurée", s=40)
    ax3.set_xlabel("T_lin (°C)  [≈ Vout × 100]")
    ax3.set_ylabel("Correction (°C)")
    ax3.set_title("Courbe de correction polynomiale")
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)

    plt.savefig("projet6_LM35_resultats.png", dpi=150, bbox_inches="tight")
    print("[OK] Graphiques sauvegardés dans 'projet6_LM35_resultats.png'")
    plt.show()


# ─────────────────────────────────────────────
# SAUVEGARDE DES RÉSULTATS COMPLETS
# ─────────────────────────────────────────────

def sauvegarder_resultats(Vout, T_reelle, res, fichier="resultats_LM35.csv"):
    """Sauvegarde le tableau complet des résultats."""
    with open(fichier, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Vout_V", "T_reelle_C", "T_lin_C",
                         "T_corr_C", "err_avant_C", "err_apres_C"])
        for i in range(len(Vout)):
            writer.writerow([
                round(Vout[i], 4),
                round(T_reelle[i], 2),
                round(res["T_lin"][i], 2),
                round(res["T_corr"][i], 2),
                round(res["erreur_lin"][i], 4),
                round(res["erreur_corr"][i], 4),
            ])
    print(f"[OK] Résultats sauvegardés dans '{fichier}'")


# ─────────────────────────────────────────────
# PROGRAMME PRINCIPAL
# ─────────────────────────────────────────────

if __name__ == "__main__":

    # 1. Données
    if GENERER:
        print("[INFO] Génération des données simulées...")
        Vout, T_reelle = generer_donnees(N_POINTS)
        sauvegarder_csv(Vout, T_reelle)
    else:
        print(f"[INFO] Chargement depuis '{CSV_FILE}'...")
        Vout, T_reelle = charger_csv(CSV_FILE)

    # 2-5. Correction polynomiale
    print(f"[INFO] Régression polynomiale de degré {DEGRE}...")
    resultats = correction_polynomiale(Vout, T_reelle, degre=DEGRE)

    # 6. Rapport console
    afficher_rapport(Vout, T_reelle, resultats, degre=DEGRE)

    # Sauvegarde CSV résultats
    sauvegarder_resultats(Vout, T_reelle, resultats)

    # 7. Graphiques
    tracer_graphiques(Vout, T_reelle, resultats, degre=DEGRE)
