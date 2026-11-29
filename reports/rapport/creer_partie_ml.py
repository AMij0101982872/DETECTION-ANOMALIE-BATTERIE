"""Partie « Machine learning supervisé » du rapport PIC (Ivan Jr), au style du rapport d'équipe."""
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

RACINE = Path(sys.argv[1])
FIG = RACINE / "reports" / "figures"
SORTIE = RACINE / "reports" / "rapport" / "partie_ml_supervise_ivan.docx"
POLICE = "Times New Roman"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for cote in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, cote, Cm(2.5))


def regler_police(style, taille, gras=False, italique=False):
    style.font.name = POLICE
    style.font.size = Pt(taille)
    style.font.bold = gras
    style.font.italic = italique
    style.font.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for att in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        fonts.attrib.pop(qn(att), None)        # sinon la police du thème (Calibri) l'emporte
    for att in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(att), POLICE)


normal = doc.styles["Normal"]
regler_police(normal, 12)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.15
for niveau, taille in [(1, 16), (2, 14), (3, 12)]:
    st = doc.styles[f"Heading {niveau}"]
    regler_police(st, taille, gras=True)
    st.paragraph_format.space_before = Pt(12 if niveau > 1 else 18)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.keep_with_next = True
regler_police(doc.styles["List Bullet"], 12)

n_table, n_figure = [10], [5]   # suite de la numérotation du rapport intermédiaire (Tables 1-9, Figures 1-4)


def para(*morceaux, align=WD_ALIGN_PARAGRAPH.JUSTIFY, style=None):
    """morceaux : texte, ou (texte, "g") gras, (texte, "i") italique, (texte, "c") code."""
    p = doc.add_paragraph(style=style)
    p.alignment = align
    for m in morceaux:
        texte, fmt = (m, "") if isinstance(m, str) else m
        r = p.add_run(texte)
        r.bold = "g" in fmt
        r.italic = "i" in fmt
        r.font.superscript = "s" in fmt
        if "c" in fmt:
            r.font.name = "Consolas"
            r.font.size = Pt(10.5)
    return p


def puce(*morceaux):
    return para(*morceaux, style="List Bullet")


def legende(texte):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run(texte)
    r.bold, r.font.size = True, Pt(10)


def ombrer(cellule, couleur="D9D9D9"):
    tcpr = cellule._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), couleur)
    tcpr.append(shd)


def tableau(entetes, lignes, largeurs_cm, titre, gras_lignes=()):
    t = doc.add_table(rows=1 + len(lignes), cols=len(entetes))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, ligne in enumerate([entetes, *lignes]):
        for j, valeur in enumerate(ligne):
            c = t.cell(i, j)
            c.width = Cm(largeurs_cm[j])
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(valeur))
            r.font.size = Pt(10)
            r.bold = i == 0 or (j == 0) or (i - 1) in gras_lignes
            if i == 0:
                ombrer(c)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for ligne in t.rows:                       # l'en-tête ne se sépare pas de la suite
        for c in ligne.cells:
            for p in c.paragraphs:
                p.paragraph_format.keep_with_next = True
    legende(f"Table {n_table[0]}. {titre}")
    n_table[0] += 1


def figure(nom, titre, largeur_cm=15.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / nom), width=Cm(largeur_cm))
    legende(f"Figure {n_figure[0]}. {titre}")
    n_figure[0] += 1


def ref_table(decalage=0):
    return f"Table {n_table[0] + decalage}"


def ref_figure(decalage=0):
    return f"Figure {n_figure[0] + decalage}"


# ---------------------------------------------------------------------------------------------
doc.add_heading("6   Machine learning supervisé : résultats", level=1)
para("Ce chapitre présente les résultats des trois travaux supervisés du projet : le ",
     ("Modèle 1", "g"), " (régression, « elle chauffe plus que prévu »), le ", ("Modèle 2", "g"),
     " (alerte précoce, « ça va arriver ») et la ", ("validation de l'indicateur cellule", "g"),
     " sur un second dataset qui, lui, contient de vraies pannes. Les deux modèles produisent un vote "
     "par session de charge, repris par la fusion (section 3.6). Les chiffres viennent des notebooks "
     "03, 05, 06 et 07 du dépôt et des entraînements enregistrés dans MLflow.")

doc.add_heading("6.1   Protocole commun", level=2)
puce(("Séparation par véhicule : ", "g"), "entraînement sur 16 véhicules, test sur 4 véhicules jamais vus "
     "(17, 18, 19 et 20). Le test n'est utilisé qu'une fois, après le choix du modèle.")
puce(("Choix du modèle en validation croisée par véhicule : ", "g"), "chaque pli met de côté des "
     "véhicules entiers (GroupKFold). Le meilleur algorithme est désigné sur ces scores, jamais sur le test.")
puce(("Une référence simple pour chaque problème : ", "g"), "régression linéaire pour le Modèle 1, règle "
     "à seuil sur la température à 15 minutes pour le Modèle 2. Un modèle plus complexe n'est retenu que "
     "s'il fait mieux qu'elle.")
puce(("Classes déséquilibrées : ", "g"), "1 % seulement des sessions surchauffent. L'accuracy est donc "
     "écartée (un modèle qui répond toujours « non » atteindrait 99 %). On mesure la PR-AUC, le rappel, la "
     "précision et le F2, qui compte le rappel double : rater une surchauffe coûte plus cher qu'une fausse alerte.")
puce(("Traçabilité : ", "g"), "chaque entraînement est un run MLflow (paramètres, métriques, modèle). Les "
     "trois modèles retenus sont inscrits au Model Registry avec leur seuil de vote (chapitre 4).")

# ---------------------------------------------------------------------------------------------
doc.add_heading("6.2   Modèle 1 : régression", level=2)
doc.add_heading("6.2.1   Principe", level=3)
para("Le modèle apprend la valeur ", ("normale", "i"), " de ", ("temp_max", "c"), " et de ",
     ("ecart_v_max", "c"), " d'une session à partir de son contexte : courant moyen, SOC de départ, "
     "température de départ, mois et durée. Il compare ensuite la valeur réelle à la valeur prévue. Une "
     "session vote « anomalie » quand le réel dépasse le prévu de plus que le 99", ("e", "s"),
     " centile des résidus calculés hors échantillon : ", ("1,63 °C", "g"), " pour la température et ",
     ("16,1 mV", "g"), " pour l'écart de tension. Seul un excès vote : une batterie plus froide que prévu "
     "n'est pas dangereuse.")

doc.add_heading("6.2.2   Résultats", level=3)
para(f"Trois algorithmes ont été comparés pour chaque cible, soit six entraînements ({ref_table()}).")
tableau(["Cible", "Algorithme", "MAE (val. croisée)", "MAE (test)", "RMSE (test)", "R² (test)"],
        [["temp_max", "Régression linéaire", "0,73 °C", "0,73 °C", "1,05 °C", "0,963"],
         ["temp_max", "Random Forest", "0,56 °C", "0,56 °C", "0,77 °C", "0,980"],
         ["temp_max", "XGBoost (retenu)", "0,52 °C", "0,52 °C", "0,70 °C", "0,984"],
         ["ecart_v_max", "Régression linéaire", "4,98 mV", "5,24 mV", "6,7 mV", "0,229"],
         ["ecart_v_max", "Random Forest", "4,85 mV", "4,92 mV", "6,3 mV", "0,307"],
         ["ecart_v_max", "XGBoost (retenu)", "4,80 mV", "4,92 mV", "6,4 mV", "0,299"]],
        [2.6, 3.6, 2.6, 2.2, 2.2, 2.0],
        "Modèle 1 : erreurs de prévision (validation croisée sur 16 véhicules, test sur 4 véhicules jamais vus)",
        gras_lignes=(2, 5))
para("XGBoost est retenu pour les deux cibles : il a la plus petite erreur en validation croisée. Pour la ",
     ("température", "g"), ", l'erreur moyenne est de 0,52 °C (R² 0,98), soit 28,6 % de moins que la "
     "référence linéaire. La température de départ explique l'essentiel de la prévision (importance 0,875) : "
     "une batterie qui commence chaude finit chaude. Pour l'", ("écart de tension", "g"), ", le R² n'est que "
     "de 0,30 et le gain sur la référence d'environ 6 % : le contexte de la charge n'explique qu'une petite "
     "partie de l'écart, qui dépend surtout de l'état des cellules — précisément ce que l'on cherche à "
     "repérer. Le courant moyen y est la variable la plus importante (0,60). Sur le test, Random Forest a un "
     "R² légèrement supérieur (0,307) ; le choix reste fait sur la validation croisée.")

doc.add_heading("6.2.3   Ce que le modèle ajoute aux seuils", level=3)
para(f"Le modèle 1 et le seuil fixe de 45 °C ne signalent presque jamais les mêmes sessions ({ref_figure()}). "
     "Sur 30 855 sessions, le modèle 1 émet 226 votes de surchauffe et le seuil en signale 303 ; seules 9 "
     "sessions sont communes.")
figure("regression_vs_seuil.png", "Modèle 1 et seuil fixe de 45 °C : deux façons différentes de signaler une surchauffe")
puce(("217 sessions signalées par le modèle 1 seul ", "g"), "restent sous 45 °C : ce sont souvent des charges "
     "fraîches (25 à 30 °C) qui ont chauffé bien plus que leurs conditions le laissaient prévoir. Le seuil ne "
     "les voit pas.")
puce(("294 sessions signalées par le seuil seul ", "g"), "dépassent 45 °C mais s'expliquent par leur contexte "
     "(été, départ déjà chaud) : le modèle les juge normales pour ces conditions. Elles restent dangereuses, "
     "c'est le rôle du seuil de les signaler.")
para("Les deux votes sont donc complémentaires, ce qui justifie la fusion. Pour la cellule, le modèle 1 émet "
     "204 votes ; il signale 10,5 % des sessions du véhicule 9, proche des 11,5 % de ses sessions au-delà "
     "du seuil de 60 mV.")

# ---------------------------------------------------------------------------------------------
doc.add_heading("6.3   Modèle 2 : alerte précoce de surchauffe", level=2)
doc.add_heading("6.3.1   Principe et population", level=3)
para("Le modèle ne voit que les ", ("15 premières minutes", "g"), " de la charge : température, vitesse de "
     "montée, courant, écart de tension et SOC à 15 minutes, plus la température et le SOC de départ et le "
     "mois. Il estime la probabilité que la session dépasse 45 °C ensuite. L'étiquette vient du seuil "
     "(section 3.4) ; comme le modèle ne voit pas la fin de la charge, il ne peut pas recopier la règle.")
puce(("Population apprise : ", "g"), "30 216 sessions de plus de 15 minutes, encore sous 45 °C à 15 minutes, "
     "dont 295 surchauffes (1 %).")
puce(("Cas à part : ", "g"), "une session déjà au-delà de 45 °C à 15 minutes vote directement « anomalie » "
     "(il n'y a plus rien à prévoir) ; une session de moins de 15 minutes vote « normal » (non évaluable).")
puce(("Pas de modèle 2 pour la cellule ", "g"), "(option D) : 90 % des sessions au-delà de 60 mV viennent du "
     "véhicule 9. Un modèle apprendrait à reconnaître ce véhicule, pas la panne.")

doc.add_heading("6.3.2   Comparaison des approches", level=3)
para(f"La règle de référence et trois modèles ont été comparés ; les hyperparamètres sont choisis par "
     f"GridSearch dans la validation croisée par véhicule et les classes sont pondérées ({ref_table()}).")
tableau(["Approche", "PR-AUC (val. croisée)", "PR-AUC (test)", "Rappel (test)", "Précision (test)",
         "Fausses alertes (test)"],
        [["Règle : temp. à 15 min ≥ 42 °C", "0,300", "0,269", "38/53 (72 %)", "22 %", "138"],
         ["Régression logistique (retenue)", "0,833", "0,817", "46/53 (87 %)", "61 %", "29"],
         ["Random Forest", "0,779", "0,849", "47/53 (89 %)", "64 %", "27"],
         ["XGBoost", "0,818", "0,863", "47/53 (89 %)", "61 %", "30"]],
        [4.4, 2.5, 2.1, 2.5, 2.2, 2.2],
        "Modèle 2 : comparaison en validation croisée et sur le test (4 véhicules, 53 surchauffes)",
        gras_lignes=(1,))
para("Les trois modèles dépassent nettement la règle : à rappel plus élevé, ils divisent les fausses alertes "
     "par près de cinq (29 contre 138). La ", ("régression logistique", "g"), " est retenue : elle a la "
     "meilleure PR-AUC en validation croisée (0,833) et c'est la plus simple à expliquer. Sur le test, Random "
     "Forest et XGBoost détectent une surchauffe de plus ; on ne change pas le choix d'après le test, sinon le "
     "test servirait à choisir et ne mesurerait plus la performance réelle. L'écart porte sur une session "
     "sur 53.")
para("Le seuil de probabilité, ", ("0,916", "g"), ", est choisi par F2 en validation croisée. Il est élevé "
     "parce que la pondération des classes pousse les probabilités vers le haut : le seuil habituel de 0,5 "
     "donnerait beaucoup trop de fausses alertes.")

doc.add_heading("6.3.3   Lecture du modèle", level=3)
para(f"Les coefficients, calculés sur des variables standardisées, se lisent directement ({ref_figure()}).")
figure("alerte_coefficients.png", "Modèle 2 : effet de chaque variable sur le risque de surchauffe", 13)
puce("La ", ("température à 15 minutes", "g"), " et la ", ("température de départ", "g"),
     " poussent le plus fort vers la surchauffe ; le mois et la vitesse de montée jouent beaucoup moins.")
puce("Le courant est négatif en charge : le coefficient négatif du ", ("courant moyen à 15 minutes", "g"),
     " signifie qu'une charge plus puissante augmente le risque.")
puce("Un ", ("SOC de départ bas", "g"), " augmente le risque : une batterie presque vide a une longue charge "
     "devant elle.")
puce("L'écart de tension à 15 minutes ne joue presque aucun rôle dans la prévision de la surchauffe.")

doc.add_heading("6.3.4   Avance de l'alerte", level=3)
para(f"Sur les 46 surchauffes détectées du test, l'alerte tombe ", ("31,6 minutes", "g"), " (médiane) avant "
     f"le passage à 45 °C ; en moyenne 35,6 minutes, de 5 à 112 minutes ({ref_figure()}). Ce délai laisse le "
     "temps de réduire la puissance de charge avant que le seuil soit atteint.")
figure("alerte_avance.png", "Modèle 2 : délai entre l'alerte et le passage à 45 °C (46 surchauffes détectées du test)", 13)

# ---------------------------------------------------------------------------------------------
doc.add_heading("6.4   Validation de l'indicateur cellule sur de vraies pannes", level=2)
doc.add_heading("6.4.1   Pourquoi un second dataset", level=3)
para("Le dataset BAIC n'a aucune étiquette de panne : on ne peut pas y vérifier qu'un écart de tension élevé "
     "signale une batterie défaillante. Le dataset de Zhang et al. [10] en a : ", ("347 véhicules", "g"),
     " de 3 marques, dont ", ("55 en panne réelle", "g"), ", découpés en 700 582 extraits d'environ 21 minutes. "
     "Les deux datasets ne sont pas fusionnés (unités, marques et capteurs différents) : Zhang sert de "
     "référence étiquetée pour valider l'indicateur, qui est ensuite appliqué aux véhicules BAIC.")
puce(("Unité d'analyse : ", "g"), "le véhicule, car l'étiquette est donnée par véhicule. Un extrait Zhang joue "
     "le rôle d'une session BAIC.")
puce(("Indicateur fixé avant de regarder les résultats : ", "g"), "la part des extraits dont l'écart dépasse "
     "60 mV, c'est-à-dire la règle d'alerte de l'option D ramenée au véhicule.")
puce(("Seuil appris, puis évalué : ", "g"), "seuil de cette part choisi par F2 sur les véhicules "
     "d'apprentissage des marques 1 et 2 (197 véhicules, 24 en panne) ; évaluation sur leurs véhicules de test "
     "(50, dont 22 en panne) et, à part, sur la marque 3 jamais vue (100, dont 9 en panne).")
puce(("Pas de classifieur ", "g"), "(Random Forest, XGBoost) : il apprendrait les particularités des marques "
     "Zhang et ne se transposerait pas aux véhicules BAIC. Le but est de valider l'indicateur du projet.")

doc.add_heading("6.4.2   Résultats", level=3)
para("Un extrait isolé sépare mal les batteries en panne des saines (AUROC de 0,60 à 0,84 selon la marque) : "
     "les défauts sont épisodiques. Au niveau du véhicule, la part des extraits au-delà de 60 mV sépare les "
     f"deux groupes sur les trois marques, avec une AUROC de 0,69, 0,86 et 0,78 ({ref_figure()}). L'écart "
     "moyen fait mieux sur les marques 1 et 2 (0,77 et 0,90) mais échoue sur la marque 3 (0,57) : son niveau "
     "normal dépend du constructeur (18,6, 15,2 et 28,7 mV pour les véhicules sains des trois marques, "
     "32,7 mV pour BAIC). Il n'est donc pas transposable.")
figure("zhang_courbes_roc.png", "Dataset Zhang : courbes ROC des indicateurs, par marque (véhicules)")
para(f"Le seuil retenu est de ", ("8,4 % des sessions", "g"), f" au-delà de 60 mV. Le {ref_table()} compare "
     "cette règle à trois autres.")
tableau(["Règle", "Rappel (test)", "Précision (test)", "Fausses alertes (test)", "Rappel (marque 3)",
         "Fausses alertes (marque 3)"],
        [["Part > 60 mV ≥ 8,4 % (retenue)", "15/22", "83 %", "3/28", "1/9", "1/91"],
         ["Écart moyen ≥ 42,4 mV", "12/22", "92 %", "1/28", "1/9", "2/91"],
         ["Écart > 60 mV au moins une fois", "16/22", "52 %", "15/28", "7/9", "9/91"],
         ["Écart > 100 mV au moins une fois", "15/22", "63 %", "9/28", "1/9", "0/91"]],
        [4.6, 2.0, 2.1, 2.4, 2.2, 2.6],
        "Dataset Zhang : règles cellule évaluées au niveau du véhicule",
        gras_lignes=(0,))
puce(("Test (marques 1 et 2) : ", "g"), "la règle retenue détecte 15 véhicules défaillants sur 22 pour 3 "
     "fausses alertes ; AUROC 0,76, intervalle de confiance à 95 % par bootstrap de 0,60 à 0,90.")
puce(("Une alerte isolée n'est pas un diagnostic : ", "g"), "« au-delà de 60 mV une fois » signale 15 "
     "véhicules sains sur 28 (54 %).")
puce(("Marque 3 : ", "g"), "le classement tient (AUROC 0,78) mais le seuil de 8,4 % ne détecte qu'un véhicule "
     "sur 9. Chez ce constructeur, les batteries en panne dépassent 60 mV moins souvent. Le seuil doit donc "
     "être recalé pour chaque flotte ; seul l'indicateur se transpose.")

doc.add_heading("6.4.3   Application aux véhicules BAIC", level=3)
para(f"Appliquée aux 20 véhicules BAIC, la règle isole un seul véhicule ({ref_figure()}). Le ",
     ("véhicule 9", "g"), " dépasse 60 mV sur 11,5 % de ses sessions, au-dessus du seuil : dans les marques 1 "
     "et 2 de Zhang, 6,5 % des véhicules sains et 56,5 % des défaillants atteignent cette valeur. Tous les "
     "autres restent sous 1 % (véhicule 13 : 0,65 % ; véhicule 18 : 0,49 % ; véhicule 6 : 0,06 % ; les 16 "
     "autres : 0).")
figure("zhang_baic_position.png", "Position des véhicules BAIC par rapport aux véhicules sains et défaillants de Zhang")
para("Le véhicule 9 a donc le profil d'une batterie défaillante, ce qui concorde avec les autres approches : "
     "il est premier dans la fusion par vote (8,8 % de sessions critiques) et pour Isolation Forest. Comme le "
     "seuil n'a pas pu être recalé sur BAIC (pas d'étiquettes), il s'agit d'une présomption forte à confirmer "
     "par une inspection, pas d'un diagnostic.")

# ---------------------------------------------------------------------------------------------
doc.add_heading("6.5   Bilan et limites", level=2)
para(f"Le {ref_table()} résume ce que chaque travail apporte à la détection.")
tableau(["Travail", "Retenu", "Vote produit", "Résultat clé"],
        [["Modèle 1 — surchauffe", "XGBoost", "résidu > 1,63 °C",
          "MAE 0,52 °C ; 226 votes, dont 217 sous 45 °C"],
         ["Modèle 1 — cellule", "XGBoost", "résidu > 16,1 mV", "MAE 4,9 mV ; 204 votes"],
         ["Modèle 2 — alerte précoce", "Régression logistique", "probabilité ≥ 0,916",
          "46 surchauffes sur 53, 32 min d'avance (médiane)"],
         ["Validation Zhang", "Part > 60 mV ≥ 8,4 %", "valide le vote des seuils cellule",
          "15 défaillants sur 22, 3 fausses alertes ; véhicule 9 au profil défaillant"]],
        [3.6, 3.3, 3.3, 5.8],
        "Apport des travaux supervisés à la détection")
para("Ces résultats ont plusieurs limites :")
puce(("Étiquettes fabriquées : ", "g"), "le modèle 2 apprend à prévoir le dépassement de 45 °C, pas une panne "
     "réelle.")
puce(("Petit test : ", "g"), "4 véhicules et 53 surchauffes ; une surchauffe représente près de 2 points de "
     "rappel. Les écarts entre algorithmes sont de cet ordre.")
puce(("Écart de tension peu prévisible : ", "g"), "avec un R² de 0,30, le vote cellule du modèle 1 repose sur "
     "une marge de résidu large (16,1 mV).")
puce(("Transposition de Zhang : ", "g"), "un extrait de 21 minutes n'est pas une session entière, et le seuil "
     "doit être recalé pour chaque flotte.")
puce(("Dérive : ", "g"), "les modèles sont entraînés sur 2019-2021 ; le vieillissement des batteries ou un été "
     "plus chaud changent les valeurs normales. Cette dérive est surveillée avec Evidently (chapitre 4) et "
     "conduit à réentraîner les modèles.")

doc.add_heading("Référence à ajouter à la bibliographie", level=3)
para("[10] J. Zhang, Y. Wang, B. Jiang et al., « Realistic fault detection of Li-ion battery via dynamical "
     "deep learning », ", ("Nature Communications", "i"), ", vol. 14, 5940, 2023. Données : figshare, "
     "DOI 10.6084/m9.figshare.23659323 (licence CC BY 4.0).", align=WD_ALIGN_PARAGRAPH.LEFT)

SORTIE.parent.mkdir(parents=True, exist_ok=True)
doc.save(SORTIE)
print(SORTIE, f"tables 10-{n_table[0] - 1}, figures 5-{n_figure[0] - 1}")
