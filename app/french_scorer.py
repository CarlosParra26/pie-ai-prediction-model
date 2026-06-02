"""Language-specific scoring helpers for French responses."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Tuple


# =============================================================================
# CONNECTEURS FRANÇAIS — organisés par niveau CECRL et catégorie
# Niveaux : A1, A1+, A2, A2+, B1, B1+, B2
# Catégories : cause, concession, opposition, conséquence,
#              addition, exemplification, temps, reformulation
# =============================================================================

FRENCH_CONNECTORS: dict[str, dict[str, set[str]]] = {
    "A1": {
        "addition": {"et", "puis", "aussi"},
        "opposition": {"mais"},
        "cause": {"parce que"},
        "conséquence": {"alors"},
        "temps": {"quand", "ou"},
    },
    "A1+": {
        "cause": {"car"},
        "addition": {"aussi"},
        "temps": {"après", "avant"},
    },
    "A2": {
        "opposition": {"cependant"},
        "temps": {"ensuite", "d'abord", "pendant que"},
        "exemplification": {"par exemple"},
        "addition": {"enfin"},
    },
    "A2+": {
        "temps": {"auparavant", "après cela", "en même temps", "à la fin"},
        "conséquence": {"c'est pourquoi"},
        "addition": {"finalement"},
    },
    "B1": {
        "cause": {"en effet"},
        "conséquence": {"donc", "par conséquent"},
        "concession": {"toutefois"},
        "addition": {"de plus", "d'ailleurs", "en fait"},
        "opposition": {"par contre", "en revanche", "ainsi"},
    },
    "B1+": {
        "concession": {"bien que", "même si", "pourvu que"},
        "opposition": {"tandis que", "autrement", "quant à"},
        "addition": {"de la même manière"},
    },
    "B2": {
        "concession": {"néanmoins", "alors que"},
        "addition": {"en outre", "notamment"},
        "reformulation": {"en somme", "autrement dit"},
        "opposition": {"au contraire", "dans la mesure où"},
        "conséquence": {"de ce fait"},
        "exemplification": {"à titre d'exemple"},
        "cause": {"afin que"},
    },
}


def get_by_level(level: str) -> dict[str, set[str]]:
    """Devuelve todos los conectores de un nivel, agrupados por categoría."""
    return FRENCH_CONNECTORS.get(level, {})


def get_by_category(category: str) -> dict[str, set[str]]:
    """Devuelve todos los conectores de una categoría, agrupados por nivel."""
    result: dict[str, set[str]] = {}
    for level, cats in FRENCH_CONNECTORS.items():
        if category in cats:
            result[level] = cats[category]
    return result


def get_by_level_and_category(level: str, category: str) -> set[str]:
    """Devuelve los conectores de un nivel y una categoría específica."""
    return FRENCH_CONNECTORS.get(level, {}).get(category, set())


def get_all_flat() -> list[dict[str, str]]:
    """Devuelve una lista plana de conectores con su nivel y categoría."""
    result: list[dict[str, str]] = []
    for level, cats in FRENCH_CONNECTORS.items():
        for category, connectors in cats.items():
            for connector in connectors:
                result.append(
                    {
                        "connecteur": connector,
                        "niveau": level,
                        "catégorie": category,
                    }
                )
    return sorted(result, key=lambda x: (x["niveau"], x["catégorie"], x["connecteur"]))


def get_levels_up_to(max_level: str) -> dict[str, dict[str, set[str]]]:
    """
    Devuelve todos los conectores hasta un nivel máximo.
    Orden: A1 < A1+ < A2 < A2+ < B1 < B1+ < B2
    """
    order = ["A1", "A1+", "A2", "A2+", "B1", "B1+", "B2"]
    if max_level not in order:
        raise ValueError(f"Nivel inválido: {max_level}. Elige entre {order}")
    cutoff = order.index(max_level)
    return {lvl: FRENCH_CONNECTORS[lvl] for lvl in order[: cutoff + 1]}


def _flatten_connectors(connectors: dict[str, dict[str, set[str]]]) -> set[str]:
    return {c for cats in connectors.values() for s in cats.values() for c in s}


FRENCH_CONNECTORS_BY_LEVEL: dict[str, set[str]] = {
    level: _flatten_connectors({level: cats}) for level, cats in FRENCH_CONNECTORS.items()
}

FRENCH_POLITENESS_MARKERS: set[str] = {
    # ── Saludos formales ───────────────────────────────────────────────
    "bonjour madame",
    "bonjour monsieur",
    "madame, monsieur",
    "à qui de droit",
    # ── Saludos informales ─────────────────────────────────────────────
    "salut",
    "bonjour",
    "coucou",
    "ça va",
    "comment vas-tu",
    "comment allez-vous",
    # ── Despedidas formales ────────────────────────────────────────────
    "cordialement",
    "bien cordialement",
    "sincères salutations",
    "bien à vous",
    "veuillez agréer",
    "je vous prie d'agréer",
    "l'expression de mes salutations distinguées",
    "dans l'attente de votre réponse",
    "avec mes meilleures salutations",
    # ── Despedidas informales ──────────────────────────────────────────
    "à bientôt",
    "à plus",
    "bisous",
    "bonne journée",
    "bonne soirée",
    "à tout à l'heure",
    "tchao",
    "à plus tard",
    # ── Petición formal ───────────────────────────────────────────────
    "pourriez-vous",
    "auriez-vous l'amabilité",
    "auriez-vous l'obligeance",
    "veuillez",
    "je vous serais reconnaissant",
    "je me permets de vous demander",
    "je souhaiterais",
    "je voudrais",
    "serait-il possible de",
    # ── Petición informal ─────────────────────────────────────────────
    "tu pourrais",
    "est-ce que tu peux",
    "ça te dérangerait de",
    "tu aurais le temps de",
    "je voudrais bien",
    # ── Agradecimientos y disculpas ───────────────────────────────────
    "s'il vous plaît",
    "s'il te plaît",
    "merci",
    "merci beaucoup",
    "je vous remercie",
    "je vous remercie de votre aide",
    "excusez-moi",
    "pardon",
    "je suis désolé",
    "veuillez m'excuser",
    "je m'excuse de",
    # ── Introducción en texto formal ──────────────────────────────────
    "je me permets de vous écrire",
    "suite à notre entretien",
    "en réponse à votre message",
    "je fais suite à",
    "j'ai bien reçu votre message",
    "je vous contacte au sujet de",
    "j'ai l'honneur de",
}

FRENCH_FORMAL_SIGNALS = {
    "je considère",
    "en ce qui concerne",
    "de plus",
    "en effet",
    "toutefois",
    "néanmoins",
    "je souhaiterais",
    "il convient de",
    "dans un premier temps",
    "dans un second temps",
    "par conséquent",
    "en outre",
    "à cet égard",
    "je vous prie de",
}

FRENCH_INFORMAL_MARKERS: set[str] = {
    # ── Expressions orales transcrites ──────────────────────
    "ça, c'est",
    "ça va",
    "sympa",
    "super",
    "chui",
    "ouais",
    "ouep",
    "nan",
    "ch'ais pas",
    "j'sais",
    "t'as",
    "y'a",
    "c'est quoi",
    "ça marche",
    "carrément",
    # ── Abréviations SMS / messagerie ───────────────────────
    "ptetre",
    "tjrs",
    "qd",
    "pq",
    "pk",
    "bcp",
    "svp",
    "stp",
    "dsl",
    "mdr",
    "bjr",
    "bsr",
    "jtm",
    "jpp",
    "jsp",
    "osef",
    "lol",
    "omg",
    "asap",
    "irl",
    "bg",
    "wsh",
    "fds",
}

FRENCH_SPELLING_ERRORS = {
    "dificile": ("difficile", 0.05),
    "casserolle": ("casserole", 0.05),
    "legume": ("légume", 0.05),
    "beacoup": ("beaucoup", 0.06),
    "beauocup": ("beaucoup", 0.06),
    "beaucoups": ("beaucoup", 0.06),
    "cuisne": ("cuisine", 0.05),
    "famile": ("famille", 0.06),
    "nouriture": ("nourriture", 0.06),
    "environement": ("environnement", 0.04),
    "experience": ("expérience", 0.03),
    "vrement": ("vraiment", 0.05),
    "preparer": ("préparer", 0.04),
    "premiere": ("première", 0.04),
    "etudier": ("étudier", 0.04),
    "special": ("spécial", 0.04),
    "ideal": ("idéal", 0.04),
    "interessant": ("intéressant", 0.03),
    "interessante": ("intéressante", 0.03),
    "necessaire": ("nécessaire", 0.03),
    "generalement": ("généralement", 0.03),
    "particulierement": ("particulièrement", 0.03),
    "developpement": ("développement", 0.03),
    "ameliorer": ("améliorer", 0.03),
    "amelioration": ("amélioration", 0.03),
    "realiser": ("réaliser", 0.03),
    "reponse": ("réponse", 0.03),
    "probleme": ("problème", 0.03),
    "tres": ("très", 0.03),
    "apres": ("après", 0.03),
    "desole": ("désolé", 0.03),
    "desolee": ("désolée", 0.03),
    "grace a": ("grâce à", 0.03),
    "deja": ("déjà", 0.03),
    "voila": ("voilà", 0.03),
    "francais": ("français", 0.03),
    "etranger": ("étranger", 0.03),
    "etrangere": ("étrangère", 0.03),
    "hopital": ("hôpital", 0.04),
    "hotel": ("hôtel", 0.03),
    "ecole": ("école", 0.03),
    "eleve": ("élève", 0.03),
    "telephone": ("téléphone", 0.03),
    "cinema": ("cinéma", 0.03),
    "medecin": ("médecin", 0.03),
    "prefere": ("préfère", 0.03),
    "fete": ("fête", 0.03),
    "fenetre": ("fenêtre", 0.03),
    "etre": ("être", 0.03),
    "meme": ("même", 0.03),
    "conaitre": ("connaître", 0.05),
    "connaitre": ("connaître", 0.04),
    "maitrise": ("maîtrise", 0.04),
    "naif": ("naïf", 0.03),
    "naive": ("naïve", 0.03),
    "aout": ("août", 0.03),
    "cout": ("coût", 0.03),
    "gouter": ("goûter", 0.03),
    "universite": ("université", 0.03),
    "activite": ("activité", 0.03),
    "societe": ("société", 0.03),
    "securite": ("sécurité", 0.03),
    "realite": ("réalité", 0.03),
    "egalite": ("égalité", 0.03),
    "preference": ("préférence", 0.03),
    "competence": ("compétence", 0.03),
    "cooperation": ("coopération", 0.03),
    "devellopement": ("développement", 0.05),
    "chevals": ("chevaux", 0.05),
    "journals": ("journaux", 0.05),
    "week end": ("week-end", 0.02),
    "aujourdhui": ("aujourd'hui", 0.03),
    "comme meme": ("quand même", 0.05),
    "malgres": ("malgré", 0.03),
    "daccord": ("d'accord", 0.03),
}

FRENCH_USAGE_ERRORS = {
    "je suis d'accorde": "je suis d'accord",
    "c'est moi qui a": "c'est moi qui ai",
    "il faut de": "il faut",
    "demander une question": "poser une question",
    "prendre une décisione": "prendre une décision",
    "faire du progrès": "faire des progrès",
    "sur internet": "sur Internet",
    "écouter à": "écouter",
    "chercher pour": "chercher",
}

FRENCH_GRAMMAR_ERROR_PATTERNS: dict[str, str] = {
    # ─────────────────────────────────────────────
    # 1. ÉLISION OBLIGATOIRE
    # ─────────────────────────────────────────────
    r"\bque\s+je\s+[aeiouhàâéèêëîïôùûü]\w+": "Élision obligatoire : 'que j'...' devant voyelle.",
    r"\bje\s+ai\b": "Élision obligatoire : 'j'ai'.",
    r"\bje\s+aime\b": "Élision : 'j'aime'.",
    r"\bje\s+habite\b": "Élision : 'j'habite'.",
    r"\bje\s+adore\b": "Élision : 'j'adore'.",
    r"\bje\s+arrive\b": "Élision : 'j'arrive'.",
    r"\bje\s+apprends\b": "Élision : 'j'apprends'.",
    r"\bje\s+oublie\b": "Élision : 'j'oublie'.",
    r"\bje\s+espère\b": "Élision : 'j'espère'.",
    r"\bde\s+un\b": "Contraction obligatoire : 'du' ou élision 'd'un'.",
    r"\bde\s+une\b": "Élision : 'd'une'.",
    r"\bque\s+il\b": "Élision : 'qu'il'.",
    r"\bque\s+elle\b": "Élision : 'qu'elle'.",
    r"\bque\s+on\b": "Élision : 'qu'on'.",
    r"\bsi\s+il\b": "Élision : 's'il'.",
    r"\bsi\s+ils\b": "Élision : 's'ils'.",
    r"\ble\s+ami\b": "Élision : 'l'ami'.",
    r"\bla\s+amie\b": "Élision : 'l'amie'.",
    r"\bla\s+histoire\b": "Élision : 'l'histoire' (h aspiré ou muet à vérifier).",
    r"\bne\s+est\b": "Élision : 'n'est'.",
    r"\bne\s+a\b": "Élision : 'n'a'.",
    # ─────────────────────────────────────────────
    # 2. CONTRACTIONS (à + le / de + le)
    # ─────────────────────────────────────────────
    r"\bà\s+le\b": "Contraction obligatoire : 'au'.",
    r"\bà\s+les\b": "Contraction obligatoire : 'aux'.",
    r"\bde\s+le\b": "Contraction obligatoire : 'du'.",
    r"\bde\s+les\b": "Contraction obligatoire : 'des'.",
    # ─────────────────────────────────────────────
    # 3. ACCORD SUJET-VERBE
    # ─────────────────────────────────────────────
    r"\btu\s+aime\b": "Accord sujet-verbe : 'tu aimes' (2e pers. sing.).",
    r"\bnous\s+aimes\b": "Accord : 'nous aimons'.",
    r"\bils\s+sommes\b": "Accord : 'ils sont'.",
    r"\belles\s+suis\b": "Accord : 'elles sont'.",
    r"\belles?\s+aimez\b": "Accord : 'elle/elles aime/aiment'.",
    r"\bvous\s+aimes\b": "Accord : 'vous aimez'.",
    r"\bje\s+sommes\b": "Accord : 'je suis'.",
    r"\btu\s+es\s+(?:allés|venues|partis)\b": "Accord du participe avec 'tu' : forme singulière requise.",
    r"\bils\s+est\b": "Accord : 'ils sont'.",
    r"\bnous\s+est\b": "Accord : 'nous sommes'.",
    r"\bvous\s+suis\b": "Accord : 'vous êtes'.",
    r"\bon\s+sont\b": "Accord : 'on est' (pronom singulier).",
    r"\btout\s+le\s+monde\s+sont\b": "Accord : 'tout le monde est' (singulier).",
    r"\bchacun\s+sont\b": "Accord : 'chacun est'.",
    # ─────────────────────────────────────────────
    # 4. CONJUGAISON — FORMES ERRONÉES
    # ─────────────────────────────────────────────
    r"\bje\s+(?:met|fait|dit|prend)\b": "Conjugaison 1re pers. sing. : 'je mets / fais / dis / prends'.",
    r"\bje\s+voudrez\b": "Conditionnel 1re pers. : 'je voudrais'.",
    r"\bje\s+serez\b": "Conditionnel : 'je serais'.",
    r"\bje\s+aurez\b": "Conditionnel : 'j'aurais'.",
    r"\bje\s+ferais\s+(?!pas)\b": "Vérifier l'emploi du conditionnel vs futur.",
    r"\bil\s+faisait\s+que\b": "Construction incorrecte : 'il faut que' + subjonctif.",
    r"\bje\s+suis\s+allé\s+au\s+(?:plage|mer|montagne)\b": "Genre : 'à la plage / mer / montagne'.",
    r"\btu\s+es\s+parti\b(?!\s+[eé])": "Vérifier accord du participe selon le genre du sujet.",
    r"\bje\s+(?:courrais|courais)\s+(?!vite|souvent|beaucoup)": "Distinguer imparfait et conditionnel de 'courir'.",
    r"\bnous\s+avons\s+(?:allé|venu|parti|arrivé|sorti|entré)\b": "Auxiliaire incorrect : ces verbes se conjuguent avec 'être'.",
    r"\bje\s+ai\s+(?:allé|venu|parti|arrivé|sorti|entré|né|mort|resté|tombé)\b": "Auxiliaire : utiliser 'être' + accord du participe.",
    r"\bj['\s]ai\s+(?:allé|parti|venu|arrivé|sorti|entré|monté|descendu|resté|tombé)\b": "Ces verbes de mouvement prennent 'être' comme auxiliaire.",
    r"\bje\s+ai\s+(?:su|pu|voulu|dû)\s+(?:pas)\b": "Négation : 'je n'ai pas pu/su/voulu/dû'.",
    r"\bje\s+me\s+rappelle\s+de\b": "'Se rappeler' est direct : 'je me rappelle quelque chose' (sans 'de').",
    # ─────────────────────────────────────────────
    # 5. ACCORD DU PARTICIPE PASSÉ
    # ─────────────────────────────────────────────
    r"\bje\s+(?:habitee|arrivée|allée|partie)\b": "Vérifier accord du participe selon le genre du sujet.",
    r"\b(?:mes|tes|ses|les|nos|vos|leurs)\s+\w+\s+était\b": "Sujet pluriel : 'étaient'.",
    r"\bla\s+lettre\s+(?:que|qu')\s*(?:j'ai|il a|elle a)\s+écrit\b": "COD antéposé : 'écrite' (accord avec 'la lettre').",
    r"\bles\s+filles\s+(?:que|qu')\s*(?:j'ai|il a)\s+vu\b": "COD antéposé : 'vues' (accord avec 'les filles').",
    r"\belles\s+se\s+sont\s+parlé\b": "'Se parler' est indirect : participe invariable.",
    r"\belles\s+se\s+sont\s+téléphoné\b": "'Se téléphoner' est indirect : participe invariable.",
    r"\belles\s+se\s+sont\s+vu\b": "Accord attendu : 'vues' si COD réfléchi direct.",
    # ─────────────────────────────────────────────
    # 6. GENRE DES NOMS
    # ─────────────────────────────────────────────
    r"\bun\s+(?:place|journée|heure|idée|erreur|maison|table|femme|eau|île)\b": "Genre féminin : 'une ...'.",
    r"\bune\s+(?:problème|arbre|soleil|livre(?!\s+de recettes)|stylo|téléphone|avion|chapeau)\b": "Genre masculin : 'un ...'.",
    r"\bce\s+(?:maison|voiture|table|chaise|idée)\b": "Déterminant féminin requis : 'cette ...'.",
    r"\bcette\s+(?:livre|problème|arbre|garçon|homme)\b": "Déterminant masculin requis : 'ce ...'.",
    r"\ble\s+(?:femme|fille|mère|sœur|cousine|tante)\b": "Article féminin : 'la ...'.",
    r"\bla\s+(?:père|frère|fils|garçon|cousin|oncle|homme)\b": "Article masculin : 'le ...'.",
    r"\bun\s+(?:eau|huile|orange|armoire|église)\b": "Genre féminin : 'une ...'.",
    # ─────────────────────────────────────────────
    # 7. ACCORD DE L'ADJECTIF
    # ─────────────────────────────────────────────
    r"\bune\s+femme\s+grand\b": "Accord adjectif féminin : 'grande'.",
    r"\bdes\s+hommes\s+grand\b": "Accord adjectif pluriel : 'grands'.",
    r"\bdes\s+filles\s+intelligent\b": "Accord : 'intelligentes'.",
    r"\bun\s+livre\s+intéressante\b": "Accord adjectif masculin : 'intéressant'.",
    r"\bune\s+maison\s+beau\b": "Accord : 'belle maison'.",
    r"\bil\s+est\s+fatiguée\b": "Accord adjectif attribut masculin : 'fatigué'.",
    r"\belle\s+est\s+fatigué\b": "Accord adjectif attribut féminin : 'fatiguée'.",
    r"\bils\s+sont\s+contente\b": "Accord pluriel masculin : 'contents'.",
    r"\belles\s+sont\s+content\b": "Accord pluriel féminin : 'contentes'.",
    r"\bje\s+suis\s+fatiguée\b": "Vérifier le genre du locuteur pour l'accord.",
    # ─────────────────────────────────────────────
    # 8. DÉTERMINANTS ET ARTICLES
    # ─────────────────────────────────────────────
    r"\bce\s+est\b": "Contraction : 'c'est'.",
    r"\bce\s+sont\s+(?:un|une)\b": "'Ce sont' est suivi d'un pluriel : 'ce sont des...'.",
    r"\bc'est\s+des\b": "Accord : 'ce sont des...' au pluriel.",
    r"\bje\s+mange\s+le\s+pain\b": "Article partitif : 'je mange du pain'.",
    r"\bje\s+bois\s+le\s+eau\b": "Article partitif + élision : 'je bois de l'eau'.",
    r"\bje\s+veux\s+les\s+informations\b": "Article partitif : 'je veux des informations'.",
    r"\bpas\s+de\s+le\b": "Négation + article : 'pas du' ou 'pas de' selon le contexte.",
    r"\bpas\s+des\b": "Après négation : 'pas de' (article indéfini devient 'de').",
    r"\bbeaucoup\s+des\b": "Quantité : 'beaucoup de' (sans article).",
    r"\bplein\s+des\b": "Quantité : 'plein de'.",
    r"\btrop\s+des\b": "Quantité : 'trop de'.",
    r"\bpeu\s+des\b": "Quantité : 'peu de'.",
    r"\bassez\s+des\b": "Quantité : 'assez de'.",
    # ─────────────────────────────────────────────
    # 9. PRÉPOSITIONS
    # ─────────────────────────────────────────────
    r"\bje\s+vais\s+en\s+(?:le|les)\s+\w+": "Préposition + article : 'au' ou 'aux' selon le genre.",
    r"\bje\s+vais\s+à\s+la\s+(?:Canada|Québec|Mexique|Maroc|Portugal)\b": "Pays masculin : 'au Canada / au Québec'.",
    r"\bje\s+viens\s+de\s+le\b": "Contraction : 'du' après 'venir de'.",
    r"\bhabituer\s+à\b": "Vérifier si 'être habitué à' ou 's'habituer à'.",
    r"\bpenser\s+à\s+que\b": "Construction incorrecte : 'penser que' (sans 'à').",
    r"\bjouer\s+avec\s+le\s+foot\b": "Construction : 'jouer au foot'.",
    r"\bjouer\s+à\s+la\s+guitare\b": "Construction : 'jouer de la guitare'.",
    r"\bdépendre\s+de\s+le\b": "Contraction : 'dépendre du'.",
    r"\bs'intéresser\s+à\s+le\b": "Contraction : 's'intéresser au'.",
    r"\bêtre\s+en\s+retard\s+de\b": "Construction : 'être en retard pour'.",
    r"\bremercier\s+pour\s+de\b": "Construction : 'remercier de + infinitif'.",
    # ─────────────────────────────────────────────
    # 10. SUBJONCTIF
    # ─────────────────────────────────────────────
    r"\bil\s+faut\s+que\s+(?:je|tu|il|elle|nous|vous|ils|elles)\s+\w+(?:ons|ez|ait)\b": "Vérifier la forme du subjonctif après 'il faut que'.",
    r"\bje\s+veux\s+que\s+(?:tu|il|elle)\s+\w+[^e](?:s|t)\b": "Subjonctif requis après 'vouloir que'.",
    r"\bbien\s+que\s+(?:je|tu|il)\s+\w+(?:ais|ait)\b": "Vérifier la conjugaison du subjonctif après 'bien que'.",
    r"\bpour\s+que\s+(?:je|tu|il|elle)\s+\w+(?:e|a)\b": "Subjonctif requis après 'pour que'.",
    r"\bà\s+moins\s+que\s+(?:je|tu|il)\s+\w+": "Subjonctif requis après 'à moins que'.",
    r"\bquoique\s+(?:je|tu|il)\s+\w+(?:ais|ait)\b": "Vérifier le subjonctif après 'quoique'.",
    r"\bavant\s+que\s+(?:je|tu|il)\s+\w+(?:e|a)\b": "Subjonctif requis après 'avant que'.",
    # ─────────────────────────────────────────────
    # 11. CONDITIONNEL ET HYPOTHÈSE
    # ─────────────────────────────────────────────
    r"\bsi\s+(?:je|tu|il|elle|nous|vous|ils)\s+\w+(?:rais|rait|rions|riez|raient)\b": "Erreur hypothétique : 'si' + conditionnel est incorrect → 'si' + imparfait.",
    r"\bsi\s+(?:je|tu|il)\s+\w+(?:erai|eras|era)\b": "'Si' + futur est incorrect → utiliser 'si' + présent pour le futur.",
    r"\bsi\s+j'aurais\b": "Erreur classique : 'si j'avais' (imparfait, pas conditionnel passé).",
    r"\bsi\s+tu\s+aurais\b": "Erreur : 'si tu avais' (imparfait).",
    r"\bsi\s+il\s+aurait\b": "Erreur : 's'il avait' (imparfait).",
    # ─────────────────────────────────────────────
    # 12. NÉGATION
    # ─────────────────────────────────────────────
    r"\bje\s+(?:mange|veux|sais|peux|vais)\s+pas\b": "Négation incomplète : 'je ne ... pas'.",
    r"\bje\s+pas\s+\w+": "Négation incorrecte : structure 'je ne + verbe + pas'.",
    r"\bje\s+ne\s+\w+\s+jamais\s+pas\b": "Double négation incorrecte : 'ne ... jamais' ou 'ne ... pas'.",
    r"\bje\s+n'\s*ai\s+rien\s+pas\b": "Redondance négative : 'je n'ai rien'.",
    r"\bpersonne\s+ne\s+(?:vient|vient|est)\s+pas\b": "'Personne ne' suffit sans 'pas'.",
    r"\brien\s+ne\s+\w+\s+pas\b": "'Rien ne' est déjà négatif, 'pas' est redondant.",
    r"\bje\s+ne\s+mange\s+aucuns\b": "Accord : 'aucun' (singulier, masculin).",
    r"\bne\s+\w+\s+plus\s+jamais\b": "Double négation : choisir 'ne ... plus' ou 'ne ... jamais'.",
    # ─────────────────────────────────────────────
    # 13. INTERROGATION
    # ─────────────────────────────────────────────
    r"\bcomment\s+tu\s+t'appelles\b": "Registre formel : 'Comment vous appelez-vous ?' Vérifier le registre.",
    r"\best-ce\s+que\s+tu\s+est\b": "Conjugaison : 'est-ce que tu es'.",
    r"\bqu'est-ce\s+que\s+c'est\s+le\b": "'Qu'est-ce que c'est ?' ne prend pas d'article après.",
    r"\bcomment\s+s'appelle-t-il\s+(?:son|leur)\b": "Confusion pronom/déterminant dans l'interrogation.",
    r"\bpourquoi\s+tu\s+as\s+pas\b": "Registre ou négation incomplète : 'pourquoi n'as-tu pas' / 'pourquoi tu n'as pas'.",
    r"\bquand\s+(?:je|tu|il)\s+(?:arriverai|partirai)\b": "'Quand' + futur est correct ; vérifier cohérence temporelle.",
    # ─────────────────────────────────────────────
    # 14. PRONOMS
    # ─────────────────────────────────────────────
    r"\bje\s+lui\s+téléphone\s+elle\b": "Redondance pronominale : 'je lui téléphone' (sans 'elle').",
    r"\bje\s+le\s+parle\b": "'Parler' est indirect : 'je lui parle'.",
    r"\bje\s+lui\s+vois\b": "'Voir' est direct : 'je le/la vois'.",
    r"\bje\s+me\s+souviens\s+le\b": "'Se souvenir de' : 'je m'en souviens' ou 'je me souviens de lui'.",
    r"\bje\s+lui\s+attends\b": "'Attendre' est direct : 'je l'attends'.",
    r"\bje\s+y\s+pense\s+à\s+\w+": "Redondance : 'j'y pense' remplace 'à + nom'.",
    r"\btu\s+me\s+manques\b": "Construction française : 'tu me manques' = 'I miss you' (correct mais souvent mal compris).",
    r"\bje\s+me\s+lui\s+parle\b": "Ordre des pronoms incorrect : 'je lui parle'.",
    r"\bje\s+le\s+lui\s+donne\s+à\s+elle\b": "Redondance : 'je le lui donne' suffit.",
    r"\bje\s+en\s+veux\s+pas\b": "Ordre : 'je n'en veux pas'.",
    # ─────────────────────────────────────────────
    # 15. TEMPS ET ASPECTS VERBAUX
    # ─────────────────────────────────────────────
    r"\bhier\s+je\s+(?:mange|vais|fais|dis)\b": "Passé requis avec 'hier' : passé composé ou imparfait.",
    r"\bdemain\s+(?:j'allais|je faisais|je mangeais)\b": "Futur requis avec 'demain' : 'j'irai / je ferai / je mangerai'.",
    r"\bdepuis\s+(?:\d+\s+\w+)\s+(?:j'ai|il a|elle a)\s+\w+é\b": "'Depuis' + durée : présent ou imparfait, pas passé composé.",
    r"\bil\s+y\s+a\s+(?:\d+\s+\w+)\s+que\s+je\s+\w+(?:ais|ait)\b": "'Il y a ... que' + présent (pas imparfait) pour durée en cours.",
    r"\bquand\s+j'(?:étais|allais|faisais)\s+(?:arrivé|parti|allé)\b": "Incohérence aspectuelle : imparfait vs passé composé.",
    r"\bje\s+suis\s+né\s+en\s+(?:1[0-9]|2[0-9])\b": "Passé composé ou imparfait selon contexte biographique.",
    r"\bje\s+venais\s+de\s+\w+er\s+quand\s+il\s+\w+ait\b": "Passé récent + imparfait : vérifier la cohérence du récit.",
    # ─────────────────────────────────────────────
    # 16. INFINITIF ET CONSTRUCTIONS VERBALES
    # ─────────────────────────────────────────────
    r"\bje\s+veux\s+\w+(?:ons|ez|ent)\b": "Après verbe modal, utiliser l'infinitif.",
    r"\bil\s+faut\s+(?:je|tu|il|nous|vous|ils)\s+\w+": "'Il faut' + infinitif ou 'il faut que' + subjonctif.",
    r"\bje\s+peux\s+(?:à|de)\s+\w+er\b": "'Pouvoir' + infinitif direct (sans préposition).",
    r"\bje\s+dois\s+(?:à|de)\s+\w+er\b": "'Devoir' + infinitif direct (sans préposition).",
    r"\bj'aime\s+(?:à)\s+\w+er\b": "'Aimer' + infinitif direct (sans préposition, sauf registre littéraire).",
    r"\bje\s+commence\s+(?:à)\s+\w+er\b": "'Commencer à' + infinitif : correct. Vérifier le contexte.",
    r"\bje\s+finir\b": "Forme infinitive incorrecte dans ce contexte : 'je finis' (présent).",
    r"\bpour\s+\w+(?:ant)\b": "'Pour' + infinitif (non gérondif) : 'pour faire', pas 'pour faisant'.",
    r"\bau\s+lieu\s+de\s+\w+(?:ant)\b": "'Au lieu de' + infinitif : 'au lieu de faire', pas 'faisant'.",
    r"\bavant\s+de\s+\w+(?:ant)\b": "'Avant de' + infinitif, pas gérondif.",
    r"\baprès\s+\w+er\b": "'Après' + infinitif passé : 'après avoir fait', pas 'après faire'.",
    # ─────────────────────────────────────────────
    # 17. RELATIFS ET SUBORDONNÉES
    # ─────────────────────────────────────────────
    r"\bla\s+personne\s+qui\s+(?:j'ai|tu as|il a)\s+vu\b": "Pronom relatif incorrect : 'la personne que j'ai vue'.",
    r"\ble\s+livre\s+que\s+(?:j'ai|tu as)\s+lu\s+qui\b": "Confusion 'qui'/'que' dans la relative.",
    r"\bc'est\s+(?:la|le|les)\s+\w+\s+que\s+(?:habite|vit|travaille)\b": "Relatif de lieu : 'c'est l'endroit où ...'",
    r"\bla\s+raison\s+pour\s+que\b": "Relatif : 'la raison pour laquelle'.",
    r"\ble\s+moment\s+que\b": "Relatif temporel : 'le moment où'.",
    r"\bl'endroit\s+que\b": "Relatif de lieu : 'l'endroit où'.",
    r"\bce\s+que\s+je\s+(?:sais|connais|pense)\s+que\b": "Double conjonction : supprimer un 'que'.",
    # ─────────────────────────────────────────────
    # 18. ORDRE DES MOTS
    # ─────────────────────────────────────────────
    r"\bje\s+\w+\s+toujours\s+\w+(?!pas)\b": "Ordre adverbe : 'je + verbe + toujours + participe' au composé.",
    r"\btrès\s+beaucoup\b": "Pléonasme : 'très' et 'beaucoup' ne se combinent pas.",
    r"\bplus\s+meilleur\b": "Superlatif redondant : 'meilleur' est déjà comparatif.",
    r"\bplus\s+mieux\b": "'Mieux' est déjà comparatif, pas besoin de 'plus'.",
    r"\btrès\s+très\b": "Intensificateur redoublé : éviter 'très très'; utiliser 'extrêmement'.",
    r"\bje\s+ne\s+suis\s+pas\s+du\s+tout\s+pas\b": "Double négation redondante.",
    r"\bil\s+est\s+souvent\s+allé\s+là": "Ordre adverbial : vérifier la position de 'souvent' au passé composé.",
    # ─────────────────────────────────────────────
    # 19. ANGLICISMES ET INTERFÉRENCES
    # ─────────────────────────────────────────────
    r"\bje\s+suis\s+(?:\d+)\s+ans\b": "Calque : 'j'ai ... ans' (pas 'je suis').",
    r"\bj'ai\s+(?:\d+)\s+années\b": "Expression de l'âge : 'j'ai ... ans' (pas 'années').",
    r"\bje\s+suis\s+(?:chaud|froid|faim|soif)\b": "Sensation physique : 'j'ai chaud / froid / faim / soif'.",
    r"\bje\s+suis\s+ennuyé\b": "Attention au faux ami : 'je m'ennuie' ≠ 'I am bored' (vérifier sens).",
    r"\bje\s+suis\s+excité\b": "Registre : 'excité' a des connotations sexuelles en français; préférer 'enthousiaste'.",
    r"\bje\s+suis\s+embarrassé\b": "Faux ami : 'embarrassé' = gêné, pas 'pregnant' (espagnol). Vérifier contexte.",
    r"\bje\s+suis\s+sensé\s+(?:faire|aller)\b": "Calque anglais ('supposed to') : 'je suis censé + infinitif'.",
    r"\bfaire\s+sens\b": "Calque anglais : préférer 'avoir du sens'.",
    r"\bprendre\s+avantage\b": "Calque : 'profiter de' ou 'tirer parti de'.",
    r"\bdans\s+l'autre\s+côté\b": "Expression : 'd'un autre côté' ou 'de l'autre côté'.",
    r"\bje\s+réalise\s+que\b": "Vérifier le sens : 'réaliser' = accomplir; 'se rendre compte' = to realize.",
    r"\bje\s+supportes?\b": "Faux ami : 'supporter' = tolérer; 'soutenir' = support (moral/financier).",
    # ─────────────────────────────────────────────
    # 20. ORTHOGRAPHE GRAMMATICALE
    # ─────────────────────────────────────────────
    r"\bsa\s+va\b": "Orthographe : 'ça va' (pronom démonstratif).",
    r"\bsait\s+pas\b": "Confusion 'sait' / 'c'est' : vérifier le sens.",
    r"\bé\s+venu\b": "Auxiliaire manquant : 'est venu'.",
    r"\bon\s+a\s+(?:été|allé)\s+(?:\w+é)\s+la\b": "Vérifier l'accord du participe et la construction.",
    r"\bsoit\s+(?:que)\b": "Confusion 'soit' (subjonctif de 'être') / 'c'est que'.",
    r"\btout\s+à\s+coup\s+(?:il|je|tu)\s+\w+ait\b": "Registre narratif : passé simple ou passé composé selon le registre.",
    r"\bces\s+\w+s\s+là\b": "Écriture : 'ces ...-là' (trait d'union avec démonstratif renforcé).",
    r"\bceux\s+ci\b": "Trait d'union obligatoire : 'ceux-ci'.",
    r"\bcelles\s+là\b": "Trait d'union : 'celles-là'.",
    r"\bvis\s+à\s+vis\b": "Orthographe : 'vis-à-vis' (traits d'union).",
    # ─────────────────────────────────────────────
    # 21. REGISTRES ET NIVEAUX DE LANGUE
    # ─────────────────────────────────────────────
    r"\bc'est\s+trop\s+cool\b": "Registre familier : éviter en production écrite formelle.",
    r"\bc'est\s+carrément\b": "Registre familier : remplacer par 'tout à fait / vraiment'.",
    r"\bvachement\b": "Registre familier : remplacer par 'très / extrêmement'.",
    r"\bse\s+faire\s+chier\b": "Registre vulgaire : éviter dans tout écrit académique.",
    r"\bc'est\s+grave\b": "Registre argotique : préciser le sens ou reformuler.",
    r"\bun\s+truc\b": "Registre familier : remplacer par 'une chose / un élément' en contexte formel.",
    r"\bbosse\b": "Registre familier : 'travaille' en contexte formel.",
    # ─────────────────────────────────────────────
    # 22. PONCTUATION ET STRUCTURE TEXTUELLE
    # ─────────────────────────────────────────────
    r"\bparce\s+que\s+parce\s+que\b": "Répétition de conjonction : restructurer la phrase.",
    r"\bet\s+et\b": "Conjonction répétée : supprimer le doublon.",
    r"\bmais\s+mais\b": "Conjonction répétée.",
    r"\bdonc\s+donc\b": "Connecteur répété : supprimer le doublon.",
    r"\balors\s+alors\b": "Connecteur répété.",
    r"\bque\s+que\b": "Conjonction répétée : vérifier la structure.",
    r"\bcar\s+car\b": "Conjonction répétée.",
    r"\bparce\b(?!\s+que)": "'Parce' seul est incomplet : 'parce que'.",
    # ─────────────────────────────────────────────
    # 23. CONNECTEURS LOGIQUES MAL UTILISÉS
    # ─────────────────────────────────────────────
    r"\bmais\s+cependant\b": "Redondance : 'mais' et 'cependant' ont le même rôle adversatif.",
    r"\bdonc\s+alors\b": "Connecteurs de conclusion redondants : choisir l'un.",
    r"\bde\s+plus,\s+en\s+outre\b": "Connecteurs additifs redondants.",
    r"\bpremièrement.+deuxièmement.+pour\s+conclure\b": "Bon usage des marqueurs de plan ; vérifier la cohérence globale.",
    r"\bcar\s+en\s+effet\b": "Redondance causale : 'car' ou 'en effet', pas les deux.",
    r"\bainsi\s+donc\b": "Redondance conclusive.",
    # ─────────────────────────────────────────────
    # 24. GALLICISMES ET CONSTRUCTIONS IDIOMATIQUES
    # ─────────────────────────────────────────────
    r"\bêtre\s+en\s+train\s+de\s+\w+(?:ons|ez|ent)\b": "Après 'être en train de', utiliser l'infinitif.",
    r"\bvenir\s+de\s+\w+(?:ons|ez|ent)\b": "Passé récent : 'venir de' + infinitif.",
    r"\baller\s+\w+(?:ons|ez|ent)\b": "Futur proche : 'aller' + infinitif.",
    r"\bfaire\s+faire\s+\w+\s+par\s+(?:lui-même|soi-même)\b": "Causatif : 'faire faire' implique une délégation, incompatible avec 'lui-même'.",
    r"\bse\s+laisser\s+\w+er\s+à\b": "'Se laisser + infinitif' : pas de préposition entre les deux verbes.",
    r"\bne\s+faire\s+que\s+de\b": "Construction : 'ne faire que + infinitif' (sans 'de').",
    r"\bavoir\s+l'air\s+d'être\b": "Pléonasme : 'avoir l'air + adjectif' ou 'sembler être'.",
    # ─────────────────────────────────────────────
    # 25. ACCORDS PARTICULIERS
    # ─────────────────────────────────────────────
    r"\bla\s+plupart\s+(?:est|a)\b": "'La plupart' + verbe au pluriel : 'la plupart sont / ont'.",
    r"\bune\s+série\s+de\s+\w+s\s+(?:est|a)\b": "Accord avec le complément : 'une série de ... ont'.",
    r"\bl'un\s+et\s+l'autre\s+(?:est|a)\b": "'L'un et l'autre' → pluriel : 'l'un et l'autre sont'.",
    r"\bni\s+l'un\s+ni\s+l'autre\s+(?:sont|ont)\b": "'Ni l'un ni l'autre' → singulier : 'n'est / n'a'.",
    r"\bplus\s+d'un\s+\w+\s+(?:ont|sont)\b": "'Plus d'un' + verbe au singulier.",
    r"\bmoins\s+de\s+deux\s+\w+\s+(?:est|a)\b": "'Moins de deux' + verbe au pluriel.",
    r"\bc'est\s+(?:nous|vous)\s+qui\s+(?:est|a)\b": "Accord avec le pronom mis en relief : 'c'est nous qui sommes'.",
}

COMMON_WORDS: set[str] = {
    # Articles (définis, indéfinis, partitifs, démonstratifs, possessifs)
    "le",
    "la",
    "les",
    "un",
    "une",
    "des",
    "du",
    "de",
    "au",
    "aux",
    "ce",
    "cet",
    "cette",
    "ces",
    "mon",
    "ma",
    "mes",
    "ton",
    "ta",
    "tes",
    "son",
    "sa",
    "ses",
    "notre",
    "nos",
    "votre",
    "vos",
    "leur",
    "leurs",
    # Adverbes (negación, frecuencia, lugar, tiempo, intensidad, modo)
    "ne",
    "pas",
    "plus",
    "très",
    "bien",
    "aussi",
    "encore",
    "déjà",
    "jamais",
    "toujours",
    "souvent",
    "parfois",
    "maintenant",
    "aujourd'hui",
    "hier",
    "demain",
    "ici",
    "là",
    "où",
    "quand",
    "comment",
    "pourquoi",
    "combien",
    "trop",
    "assez",
    "peu",
    "beaucoup",
    "seulement",
    "vraiment",
    "même",
    "ainsi",
    "alors",
    "donc",
    "cependant",
    "pourtant",
    "peut-être",
    "ensemble",
    "vite",
    "tard",
    "tôt",
    "longtemps",
    "partout",
    "ailleurs",
    "dedans",
    "dehors",
    "dessus",
    "dessous",
    "près",
    "loin",
    "enfin",
    "surtout",
    "plutôt",
    # Substantifs (tiempo, personas, cuerpo, espacio, vida cotidiana)
    "temps",
    "an",
    "année",
    "jour",
    "vie",
    "homme",
    "femme",
    "enfant",
    "monde",
    "pays",
    "main",
    "yeux",
    "tête",
    "cœur",
    "maison",
    "ville",
    "rue",
    "eau",
    "air",
    "travail",
    "heure",
    "moment",
    "semaine",
    "mois",
    "famille",
    "ami",
    "amour",
    "nuit",
    "matin",
    "soir",
    "voix",
    "nom",
    "porte",
    "chose",
    "façon",
    "cas",
    "fois",
    "place",
    "corps",
    "terre",
    "livre",
    "voiture",
    "argent",
    "école",
    "question",
    "réponse",
    "problème",
    "idée",
    "chemin",
    "bras",
    "pied",
    "visage",
    "chambre",
    "table",
    "fenêtre",
    "vent",
    "ciel",
    "mot",
    "droit",
    "coup",
    # Adjectifs (tamaño, valor, orden, color, estado, cualidad)
    "grand",
    "petit",
    "bon",
    "mauvais",
    "beau",
    "vieux",
    "nouveau",
    "jeune",
    "long",
    "court",
    "haut",
    "bas",
    "fort",
    "faible",
    "premier",
    "dernier",
    "seul",
    "autre",
    "tout",
    "tel",
    "certain",
    "vrai",
    "faux",
    "plein",
    "vide",
    "libre",
    "ouvert",
    "fermé",
    "possible",
    "facile",
    "difficile",
    "important",
    "général",
    "public",
    "privé",
    "social",
    "national",
    "humain",
    "naturel",
    "simple",
    "direct",
    "différent",
    "propre",
    "blanc",
    "noir",
    "rouge",
    "bleu",
    "vert",
    "chaud",
    "froid",
    # Pronombres/auxiliares muy frecuentes
    "est",
    "sont",
    "être",
    "et",
    "ou",
    "mais",
    "je",
    "tu",
    "il",
    "elle",
    "nous",
    "vous",
    "ils",
    "elles",
    "quoi",
    "quel",
    "qui",
    "dans",
    "sur",
    "avec",
    "pour",
    "par",
    "à",
}

LEVEL_ORDER = ["A1-", "A1", "A1+", "A2-", "A2", "A2+", "B1-", "B1", "B1+", "B2-", "B2"]


def _normalize_text(text: str) -> str:
    normalized = (text or "").lower().replace("’", "'")
    return re.sub(r"\s+", " ", normalized).strip()


def _word_pattern(phrase: str) -> str:
    escaped = re.escape(phrase)
    escaped = escaped.replace(r"\ ", r"\s+")
    return rf"(?<!\w){escaped}(?!\w)"


def _count_phrase_hits(text: str, phrases: Iterable[str]) -> int:
    return sum(1 for phrase in phrases if re.search(_word_pattern(phrase), text))


def _collect_phrase_matches(text: str, mapping: Dict[str, str] | Dict[str, Tuple[str, float]], limit: int = 4) -> Tuple[int, List[str], float]:
    count = 0
    penalty = 0.0
    issues: List[str] = []
    for wrong, value in mapping.items():
        if re.search(_word_pattern(wrong), text):
            count += 1
            suggestion = value[0] if isinstance(value, tuple) else value
            penalty += value[1] if isinstance(value, tuple) else 0.0
            if len(issues) < limit:
                issues.append(f"Review '{wrong}' -> '{suggestion}'.")
    return count, issues, penalty


def _collect_regex_matches(text: str, mapping: Dict[str, str], limit: int = 4) -> Tuple[int, List[str]]:
    count = 0
    issues: List[str] = []
    for pattern, explanation in mapping.items():
        if re.search(pattern, text):
            count += 1
            if len(issues) < limit:
                issues.append(explanation)
    return count, issues


def _level_index(level: str | None) -> int:
    if not level:
        return LEVEL_ORDER.index("A2")
    return LEVEL_ORDER.index(level) if level in LEVEL_ORDER else LEVEL_ORDER.index("A2")


def _tolerance(level: str | None, *, low: float, high: float) -> float:
    idx = _level_index(level)
    ratio = idx / max(len(LEVEL_ORDER) - 1, 1)
    return low + ((high - low) * ratio)


def analyze_spelling_fr(text_lower: str, expected_level: str | None = None) -> Tuple[float, List[str], List[str], Dict[str, float]]:
    """Scores French orthography and accents with CEFR-sensitive tolerance."""
    normalized = _normalize_text(text_lower)
    error_count, issues, penalty = _collect_phrase_matches(normalized, FRENCH_SPELLING_ERRORS)
    tolerance = _tolerance(expected_level, low=0.05, high=0.03)
    score = max(0.25, min(1.0, 0.97 - penalty - (error_count * tolerance * 0.35)))
    strengths = ["Orthography and accents are generally controlled."] if error_count == 0 else []
    return score, issues[:4], strengths, {
        "spelling_error_count": float(error_count),
        "spelling_penalty": round(penalty, 4),
        "spelling_tolerance": round(tolerance, 4),
    }


def analyze_punctuation_fr(response_text: str) -> Tuple[float, List[str], List[str], Dict[str, float]]:
    """Scores punctuation and sentence segmentation."""
    text = (response_text or "").strip()
    issues: List[str] = []
    strengths: List[str] = []
    if not text:
        return 0.2, ["Ponctuation inexistante."], [], {"sentence_count": 0.0}

    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    sentence_count = len(sentences)
    punctuation_marks = len(re.findall(r"[,:;.!?]", text))
    word_count = len(text.split())
    score = 0.9

    if not re.search(r"[.!?]$", text):
        score -= 0.15
        issues.append("La réponse devrait se terminer par une ponctuation forte.")
    else:
        strengths.append("Fin de phrase correctement ponctuée.")

    if sentence_count <= 1 and word_count > 18:
        score -= 0.18
        issues.append("Le texte manque de séparation entre les phrases.")
    elif sentence_count >= 2:
        strengths.append("Le texte est segmenté en plusieurs phrases.")

    if punctuation_marks == 0 and word_count > 8:
        score -= 0.18
        issues.append("Ponctuation très limitée.")

    if re.search(r"[!?]{2,}|\.{3,}", text):
        score -= 0.08
        issues.append("Ponctuation expressive excessive.")

    if re.search(r"\s[,.]", text):
        score -= 0.08
        issues.append("Espaces mal placés avant certains signes.")

    return max(0.2, min(1.0, score)), issues, strengths, {
        "sentence_count": float(sentence_count),
        "punctuation_marks": float(punctuation_marks),
    }


def score_morphosyntax_fr(response_text: str, text_lower: str, expected_level: str | None = None) -> float:
    """Scores French morphosyntax with stronger handling of elision and agreement."""
    normalized = _normalize_text(text_lower)
    grammar_count, _ = _collect_regex_matches(normalized, FRENCH_GRAMMAR_ERROR_PATTERNS)
    usage_count, _, _ = _collect_phrase_matches(normalized, FRENCH_USAGE_ERRORS)
    elision_count = sum(
        1
        for pattern in (r"\bje\s+ai\b", r"\bce\s+est\b", r"\bque\s+je\s+[aeiouhàâéèêëîïôùûü]\w+")
        if re.search(pattern, normalized)
    )
    error_weight = (grammar_count * 1.0) + (usage_count * 0.7) + (elision_count * 0.5)
    penalty_unit = _tolerance(expected_level, low=0.07, high=0.105)
    bonus = 0.04 if re.search(r"\b(?:parce que|cependant|donc|bien que|quand)\b", normalized) else 0.0
    return max(0.22, min(0.98, 0.92 - (error_weight * penalty_unit) + bonus))


def score_coherence_fr(response_text: str, word_count: int, text_lower: str, expected_level: str | None = None) -> float:
    """Scores coherence using connectors and progression markers."""
    normalized = _normalize_text(text_lower)
    connector_hits = _count_phrase_hits(normalized, {
        connector
        for connectors in FRENCH_CONNECTORS_BY_LEVEL.values()
        for connector in connectors
    })
    expected_connectors = max(1.0, 1.0 + (_level_index(expected_level) / 4.0))
    connector_score = min(0.45, (connector_hits / expected_connectors) * 0.25 + min(connector_hits, 4) * 0.05)

    sentences = [s.strip() for s in re.split(r"[.!?]+", response_text) if s.strip()]
    sentence_count = len(sentences)
    if sentence_count >= 2:
        avg_sent_len = word_count / sentence_count
        sentence_score = 0.28 if 4 <= avg_sent_len <= 24 else 0.2
    else:
        sentence_score = 0.1 if word_count > 14 else 0.18

    progression_markers = _count_phrase_hits(normalized, {"d'abord", "ensuite", "puis", "finalement", "cependant", "donc", "par exemple"})
    progression_score = min(0.25, 0.1 + (progression_markers * 0.05))
    return min(1.0, connector_score + sentence_score + progression_score)


def score_sociolinguistic_fr(text_lower: str, expected_level: str | None = None) -> float:
    """Scores register appropriateness and politeness."""
    normalized = _normalize_text(text_lower)
    words = normalized.split()
    if len(words) < 5:
        return 0.4

    score = 0.65
    politeness_hits = _count_phrase_hits(normalized, FRENCH_POLITENESS_MARKERS)
    formal_hits = _count_phrase_hits(normalized, FRENCH_FORMAL_SIGNALS)
    informal_hits = _count_phrase_hits(normalized, FRENCH_INFORMAL_MARKERS)

    if politeness_hits:
        score += 0.08
    if formal_hits and _level_index(expected_level) >= _level_index("B1"):
        score += min(0.12, formal_hits * 0.04)
    if informal_hits:
        score -= min(0.22, informal_hits * 0.07)

    return max(0.22, min(1.0, score))


def score_lexicon_fr(text_lower: str, word_count: int, expected_level: str | None = None) -> float:
    """Scores lexical range while keeping tolerance appropriate to CEFR level."""
    if word_count < 5:
        return 0.2

    normalized = _normalize_text(text_lower)
    words = re.findall(r"[a-zàâçéèêëîïôûùüÿñæœ'-]+", normalized)
    content_words = [w for w in words if w not in COMMON_WORDS and len(w) > 2]
    if not content_words:
        return 0.25

    diversity = len(set(content_words)) / len(content_words)
    repetition_penalty = 0.08 if len(content_words) >= 8 and diversity < 0.35 else 0.0
    advanced_hits = _count_phrase_hits(
        normalized,
        FRENCH_CONNECTORS_BY_LEVEL["B1"] | FRENCH_CONNECTORS_BY_LEVEL["B1+"] | FRENCH_CONNECTORS_BY_LEVEL["B2"],
    )
    expected_floor = 0.36 if _level_index(expected_level) <= _level_index("A2") else 0.5

    if diversity >= 0.72:
        score = 0.84
    elif diversity >= expected_floor:
        score = 0.68
    elif diversity >= 0.3:
        score = 0.52
    else:
        score = 0.34

    score += min(0.1, advanced_hits * 0.03)
    score -= repetition_penalty
    return max(0.2, min(1.0, score))
