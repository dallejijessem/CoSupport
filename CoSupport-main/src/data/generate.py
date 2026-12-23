"""Génération du jeu de données synthétique FR (HYPOTHÈSE Q1/Q2, graine fixe -> ENV-01).

Produit :
- data/raw/tickets_historiques.csv  : tickets résolus horodatés (catégorie, urgence, sentiment, réponse)
- data/raw/faq.csv                  : articles de base de connaissance (certains sujets volontairement absents -> REQ-C2-04)
- data/demo/flux_demo.csv           : flux « quasi temps réel » à rejouer, avec pic d'incident injecté (REQ-C3-01/02)
- data/demo/scenario.json           : métadonnées du scénario (début du pic, sujet, équipe) pour mesurer le délai de détection
- data/demo/tickets_demo.csv        : tickets choisis à la main pour la démo (clair, ambigu, ...)

Usage : python -m src.data.generate
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.common.config import data_path, get_config

# ---------------------------------------------------------------------------
# Sujets : catégorie, urgence de base, formulations du problème, résolution type
# ---------------------------------------------------------------------------
TOPICS: dict[str, dict] = {
    # ---------------- facturation ----------------
    "double_prelevement": dict(cat="facturation", urg="haute", subj="Double prélèvement", probs=[
        "j'ai été prélevé deux fois pour le même abonnement ce mois-ci",
        "mon compte bancaire montre deux débits identiques pour la facture {fac}",
        "vous avez encaissé deux fois le paiement de mon abonnement",
        "un double prélèvement apparaît sur mon relevé pour la facture {fac}",
    ], res="Le double prélèvement sur la facture concernée a été confirmé. Un remboursement du second débit a été lancé, il apparaîtra sous 5 à 7 jours ouvrés sur votre compte."),
    "facture_introuvable": dict(cat="facturation", urg="basse", subj="Facture introuvable", probs=[
        "je ne trouve pas ma facture du mois dernier dans mon espace client",
        "la facture {fac} n'apparaît pas dans l'onglet facturation",
        "impossible de télécharger ma facture, la page est vide",
        "où puis-je récupérer mes anciennes factures ?",
    ], res="Les factures sont disponibles dans Espace client > Facturation > Historique. Si une facture manque, elle peut être renvoyée par e-mail depuis le bouton « Renvoyer »."),
    "remboursement": dict(cat="facturation", urg="moyenne", subj="Demande de remboursement", probs=[
        "je souhaite être remboursé suite à la résiliation de mon abonnement",
        "j'attends toujours le remboursement promis il y a trois semaines",
        "comment obtenir le remboursement de la commande {cmd} ?",
        "mon avoir n'a pas été crédité sur mon compte",
    ], res="La demande de remboursement a été enregistrée. Le délai de traitement est de 10 jours ouvrés après validation par le service facturation."),
    "changement_iban": dict(cat="facturation", urg="moyenne", subj="Changement de coordonnées bancaires", probs=[
        "je veux modifier mon IBAN pour les prochains prélèvements",
        "j'ai changé de banque, comment mettre à jour mon mandat de prélèvement ?",
        "le formulaire de changement d'IBAN refuse mon nouveau RIB",
        "comment changer la carte bancaire associée à mon compte ?",
    ], res="Le changement d'IBAN se fait dans Espace client > Paiement > Mandat SEPA. Un nouveau mandat est généré et doit être signé électroniquement."),
    "erreur_montant": dict(cat="facturation", urg="moyenne", subj="Montant de facture incorrect", probs=[
        "le montant de ma facture {fac} ne correspond pas à mon forfait",
        "j'ai été facturé pour des options que je n'ai jamais souscrites",
        "ma facture a augmenté sans explication ce mois-ci",
        "la TVA appliquée sur ma facture est incorrecte",
    ], res="Après vérification, un ajustement a été appliqué. Un avoir correspondant à la différence sera visible sur la prochaine facture."),
    # ---------------- réseau ----------------
    "vpn_connexion": dict(cat="reseau", urg="haute", subj="Problème de connexion VPN", probs=[
        "je n'arrive pas à me connecter au VPN depuis chez moi",
        "le VPN se déconnecte toutes les dix minutes",
        "le client VPN affiche une erreur d'authentification",
        "connexion VPN impossible depuis la mise à jour de mon poste",
    ], res="Réinstallez le profil VPN depuis le portail interne puis redémarrez le client. Si l'erreur persiste, vérifiez que votre certificat utilisateur n'a pas expiré."),
    "wifi_lent": dict(cat="reseau", urg="basse", subj="Wi-Fi lent", probs=[
        "le wifi du bureau est extrêmement lent depuis ce matin",
        "le réseau sans fil du 3e étage coupe sans arrêt",
        "débit wifi très faible en salle de réunion",
        "le wifi invité ne fonctionne pas",
    ], res="Un point d'accès défaillant a été identifié et redémarré. Si la lenteur persiste, connectez-vous au réseau 5 GHz « CORP-5G »."),
    "coupure_internet": dict(cat="reseau", urg="critique", subj="Coupure Internet", probs=[
        "plus aucun accès internet sur tout le site de {site}",
        "coupure totale du réseau dans notre agence",
        "aucun poste n'accède à internet depuis une heure",
        "la box de l'agence de {site} ne synchronise plus",
    ], res="Une coupure opérateur a été confirmée sur le site. Le lien de secours 4G a été activé et l'opérateur intervient dans les 4 heures."),
    "dns": dict(cat="reseau", urg="haute", subj="Sites internes inaccessibles", probs=[
        "les sites internes ne répondent plus, erreur de résolution DNS",
        "l'intranet est inaccessible mais internet fonctionne",
        "erreur DNS_PROBE_FINISHED_NXDOMAIN sur les applications internes",
        "le nom de domaine du serveur de fichiers n'est plus résolu",
    ], res="Le serveur DNS secondaire était désynchronisé. Il a été resynchronisé ; videz le cache DNS avec la commande ipconfig /flushdns."),
    "partage_reseau": dict(cat="reseau", urg="moyenne", subj="Lecteur réseau inaccessible", probs=[
        "le lecteur réseau partagé n'apparaît plus dans mon explorateur",
        "accès refusé au dossier partagé de l'équipe",
        "impossible de mapper le lecteur réseau P:",
        "le partage réseau est très lent à ouvrir",
    ], res="Le lecteur réseau a été remappé via le script de connexion. Déconnectez-vous puis reconnectez-vous pour qu'il réapparaisse."),
    # ---------------- comptes / accès ----------------
    "mot_de_passe_oublie": dict(cat="compte_acces", urg="moyenne", subj="Mot de passe oublié", probs=[
        "j'ai oublié mon mot de passe et je ne peux plus me connecter",
        "le lien de réinitialisation du mot de passe ne fonctionne pas",
        "je ne reçois pas l'e-mail pour réinitialiser mon mot de passe",
        "mon mot de passe a expiré et je ne peux pas le changer",
    ], res="Utilisez la page de réinitialisation libre-service. Le lien est valable 30 minutes ; vérifiez vos courriers indésirables si l'e-mail n'arrive pas."),
    "compte_bloque": dict(cat="compte_acces", urg="haute", subj="Compte bloqué", probs=[
        "mon compte est verrouillé après plusieurs tentatives",
        "compte bloqué, message « trop de tentatives de connexion »",
        "je suis bloqué hors de ma session depuis ce matin",
        "mon compte utilisateur a été désactivé sans raison",
    ], res="Le compte a été déverrouillé. Le verrouillage survient après 5 échecs ; pensez à mettre à jour le mot de passe enregistré sur votre téléphone."),
    "mfa": dict(cat="compte_acces", urg="haute", subj="Double authentification", probs=[
        "je ne reçois plus le code de double authentification",
        "j'ai changé de téléphone et je ne peux plus valider la MFA",
        "l'application d'authentification refuse mes codes",
        "comment réinitialiser ma double authentification ?",
    ], res="La MFA a été réinitialisée. À la prochaine connexion, scannez le nouveau QR code avec l'application d'authentification de votre nouveau téléphone."),
    "droits_acces": dict(cat="compte_acces", urg="moyenne", subj="Demande de droits", probs=[
        "j'ai besoin d'un accès au dossier du projet {proj}",
        "je n'ai pas les droits pour ouvrir l'application de reporting",
        "demande d'accès administrateur sur mon poste",
        "mon nouveau collègue n'a pas accès aux outils de l'équipe",
    ], res="La demande d'accès a été transmise au responsable pour validation. Les droits sont appliqués dans l'heure suivant l'approbation."),
    "creation_compte": dict(cat="compte_acces", urg="basse", subj="Création de compte", probs=[
        "merci de créer un compte pour un nouvel arrivant lundi",
        "le compte de notre stagiaire n'est toujours pas créé",
        "comment demander la création d'un compte prestataire ?",
        "création d'une boîte mail pour un nouveau collaborateur",
    ], res="La création de compte passe par le formulaire d'arrivée RH. Le compte est actif sous 24 h et les identifiants sont remis au manager."),
    # ---------------- applicatif ----------------
    "crash_application": dict(cat="applicatif", urg="haute", subj="Application qui plante", probs=[
        "l'application se ferme brutalement à l'ouverture",
        "le logiciel de gestion plante dès que j'ouvre un dossier client",
        "crash systématique de l'application après la dernière mise à jour",
        "l'appli mobile se ferme toute seule",
    ], res="Un correctif est disponible dans la version 4.2.1. Mettez à jour l'application depuis le centre logiciel puis videz le cache local."),
    "erreur_500": dict(cat="applicatif", urg="haute", subj="Erreur 500", probs=[
        "erreur 500 en validant ma commande {cmd}",
        "le portail client affiche « erreur interne du serveur »",
        "page blanche avec code 500 sur le module de paiement",
        "le site renvoie une erreur 500 quand j'enregistre le formulaire",
    ], res="L'erreur 500 provenait d'un service de paiement saturé. Le service a été redémarré ; réessayez votre opération."),
    "export_pdf": dict(cat="applicatif", urg="basse", subj="Export PDF en échec", probs=[
        "l'export PDF du rapport ne fonctionne plus",
        "le fichier PDF exporté est vide",
        "impossible d'exporter mes tableaux en PDF, le bouton ne fait rien",
        "l'export PDF coupe les colonnes du tableau",
    ], res="Un défaut du module d'export a été corrigé. En attendant, utilisez l'export Excel puis l'impression PDF."),
    "synchronisation": dict(cat="applicatif", urg="moyenne", subj="Synchronisation des données", probs=[
        "mes données ne se synchronisent plus entre le mobile et le web",
        "les modifications faites hier ont disparu après synchronisation",
        "synchronisation bloquée à 50 %",
        "le calendrier partagé ne se met plus à jour",
    ], res="Forcez une synchronisation depuis Paramètres > Synchronisation > Tout resynchroniser. Les données du serveur font foi."),
    "messagerie": dict(cat="applicatif", urg="moyenne", subj="Messagerie", probs=[
        "je ne reçois plus aucun e-mail depuis hier",
        "Outlook reste bloqué sur « connexion en cours »",
        "mes e-mails partent dans la boîte d'envoi sans être envoyés",
        "la messagerie affiche « boîte aux lettres pleine »",
    ], res="La boîte aux lettres était saturée. L'archivage automatique a été activé ; redémarrez Outlook pour reprendre l'envoi et la réception."),
    # ---------------- matériel ----------------
    "imprimante": dict(cat="materiel", urg="basse", subj="Imprimante", probs=[
        "l'imprimante du 2e étage n'imprime plus",
        "bourrage papier permanent sur l'imprimante couleur",
        "mon poste ne trouve plus l'imprimante réseau",
        "l'imprimante affiche « toner vide » alors qu'il vient d'être changé",
    ], res="Le pilote d'impression a été réinstallé et la file d'attente purgée. Pour le toner, un technicien passera dans la journée."),
    "ecran": dict(cat="materiel", urg="moyenne", subj="Écran", probs=[
        "mon écran reste noir au démarrage",
        "le second écran n'est plus détecté",
        "l'écran de mon portable clignote",
        "des lignes apparaissent sur mon écran",
    ], res="Vérifiez le câble et la station d'accueil. Si l'écran reste noir, un remplacement est planifié avec le support matériel."),
    "ordinateur_lent": dict(cat="materiel", urg="moyenne", subj="Poste lent", probs=[
        "mon ordinateur est très lent depuis une semaine",
        "le PC met dix minutes à démarrer",
        "mon portable chauffe et ralentit énormément",
        "le disque de mon poste est plein",
    ], res="Un nettoyage du disque et une mise à jour du BIOS ont été planifiés. Si le poste a plus de 5 ans, son renouvellement est proposé."),
    "clavier_souris": dict(cat="materiel", urg="basse", subj="Périphériques", probs=[
        "ma souris sans fil ne répond plus",
        "plusieurs touches du clavier ne fonctionnent pas",
        "le casque USB n'est pas reconnu",
        "le clavier tape des caractères incorrects",
    ], res="Un périphérique de remplacement est disponible à l'accueil informatique sur présentation de votre badge."),
    "batterie": dict(cat="materiel", urg="moyenne", subj="Batterie", probs=[
        "la batterie de mon portable ne tient plus que 30 minutes",
        "mon ordinateur ne charge plus",
        "la batterie gonfle et le clavier se soulève",
        "le chargeur de mon portable chauffe anormalement",
    ], res="Arrêtez d'utiliser l'appareil si la batterie gonfle. Un remplacement de batterie est planifié en priorité par le support matériel."),
}

# Sujet de l'incident injecté dans le flux (absent de l'historique -> vocabulaire nouveau, REQ-C3-03)
SPIKE_TOPICS: dict[str, dict] = {
    "vpn_panne_globale": dict(cat="reseau", urg="critique", subj="VPN GlobalConnect en panne", probs=[
        "le VPN GlobalConnect ne répond plus du tout, erreur 809",
        "panne générale du VPN GlobalConnect, personne ne peut se connecter en télétravail",
        "GlobalConnect affiche « passerelle injoignable » pour toute l'équipe",
        "impossible de joindre la passerelle GlobalConnect depuis ce matin, erreur 809",
        "tous les télétravailleurs sont bloqués, le portail GlobalConnect est hors service",
    ], res="Incident majeur en cours sur la passerelle GlobalConnect. Les équipes réseau travaillent au rétablissement ; suivez la page d'état des services."),
}

# Sujets volontairement non couverts par la FAQ (REQ-C2-04 : questions récurrentes mal couvertes)
FAQ_UNCOVERED = {"mfa", "export_pdf", "dns", "changement_iban"}

GREETINGS = ["Bonjour,", "Bonjour", "Hello,", "Bonsoir,", "Madame, Monsieur,", "", "Salut,"]
SIGN_OFFS = ["Merci d'avance.", "Cordialement.", "Merci.", "Bonne journée.", "", "Merci de votre aide."]
URGENCY_MARKERS = {
    "basse": ["Ce n'est pas urgent.", "Quand vous aurez le temps.", "Rien de bloquant pour l'instant.", ""],
    "moyenne": ["Cela me gêne dans mon travail.", "Pouvez-vous regarder aujourd'hui ?", ""],
    "haute": ["C'est urgent.", "Je suis bloqué dans mon travail.", "Merci de traiter rapidement.", "J'ai un rendez-vous client dans une heure."],
    "critique": ["C'est critique, toute l'équipe est à l'arrêt !", "Production arrêtée, intervention immédiate nécessaire.",
                 "URGENT : plus personne ne peut travailler.", "Impact sur tous nos clients, c'est critique."],
}
SENTIMENT_MARKERS = {
    "neutre": ["", "Pouvez-vous m'aider ?", "Merci de m'indiquer la marche à suivre."],
    "insatisfait": ["Je suis déçu du service.", "Ce n'est pas la première fois que cela arrive.", "C'est assez pénible.",
                    "J'attends une réponse depuis deux jours."],
    "frustre": ["C'est inadmissible !!!", "Troisième relance, personne ne me répond, je suis à bout.",
                "Je commence sérieusement à perdre patience !", "C'est n'importe quoi, je vais résilier !!",
                "Votre support est catastrophique."],
}
URG_ORDER = ["basse", "moyenne", "haute", "critique"]
SITES = ["Lyon", "Nantes", "Lille", "Bordeaux", "Toulouse", "Marseille", "Rennes"]
PROJECTS = ["Atlas", "Orion", "Hermès", "Zéphyr", "Nova"]


def _fill(s: str, rng: random.Random) -> str:
    return s.format(fac=f"F-{rng.randint(10000, 99999)}", cmd=f"CMD-{rng.randint(100000, 999999)}",
                    site=rng.choice(SITES), proj=rng.choice(PROJECTS))


def _typo(text: str, rng: random.Random, p: float = 0.03) -> str:
    """Bruit réaliste : quelques fautes de frappe / suppression d'accents."""
    out = []
    for ch in text:
        r = rng.random()
        if r < p / 3 and ch.isalpha():
            continue
        if r < p and ch in "éèêà":
            ch = {"é": "e", "è": "e", "ê": "e", "à": "a"}[ch]
        out.append(ch)
    return "".join(out)


def _sample_urgency(base: str, rng: random.Random) -> str:
    i = URG_ORDER.index(base)
    j = int(np.clip(i + rng.choices([-1, 0, 1], weights=[0.2, 0.6, 0.2])[0], 0, 3))
    return URG_ORDER[j]


def make_ticket(topic: str, spec: dict, rng: random.Random, ts: datetime, idx: str, *,
                ambiguous_with: str | None = None, sentiment: str | None = None,
                urgency: str | None = None, degrade_format: bool = False) -> dict:
    urg = urgency or _sample_urgency(spec["urg"], rng)
    sent = sentiment or rng.choices(["neutre", "insatisfait", "frustre"], weights=[0.55, 0.30, 0.15])[0]
    parts = [rng.choice(GREETINGS), _fill(rng.choice(spec["probs"]), rng).capitalize() + "."]
    if ambiguous_with:  # ticket mêlant deux sujets -> confiance faible attendue (REQ-C1-02)
        other = {**TOPICS, **SPIKE_TOPICS}[ambiguous_with]
        parts.append("Et aussi, " + _fill(rng.choice(other["probs"]), rng) + ".")
    # Les marqueurs sont parfois absents : l'urgence/sentiment ne sont pas toujours explicites
    if rng.random() < 0.85:
        parts.append(rng.choice(URGENCY_MARKERS[urg]))
    if rng.random() < 0.85:
        parts.append(rng.choice(SENTIMENT_MARKERS[sent]))
    parts.append(rng.choice(SIGN_OFFS))
    text = _typo(" ".join(p for p in parts if p).strip(), rng)
    subject = spec["subj"]
    if degrade_format:  # pour les métriques de format/complétude (LIV-03)
        mode = rng.choice(["court", "sans_sujet", "vide_ou_presque", "anglais"])
        if mode == "court":
            text = _fill(rng.choice(spec["probs"]), rng).split(",")[0][:40]
        elif mode == "sans_sujet":
            subject = None
        elif mode == "vide_ou_presque":
            text, subject = rng.choice(["?", "aide", "urgent", "ça marche pas"]), None
        else:
            text = rng.choice(["Hello, my account is locked, please help.", "VPN not working since this morning.",
                               "I was charged twice for my subscription.", "The printer on floor 2 is broken."])
    return dict(id=idx, subject=subject, text=text, created_at=ts, true_category=spec["cat"],
                true_urgency=urg, true_sentiment=sent, topic=topic, resolution=spec["res"])


def generate_historical(cfg: dict, rng: random.Random, start: datetime) -> pd.DataFrame:
    n, days = cfg["data"]["n_historical"], cfg["data"]["history_days"]
    topics = list(TOPICS)
    weights = [rng.uniform(0.6, 1.4) for _ in topics]
    rows = []
    for i in range(n):
        ts = start + timedelta(seconds=rng.uniform(0, days * 86400))
        t = rng.choices(topics, weights=weights)[0]
        amb = rng.choice(topics) if rng.random() < 0.06 else None
        row = make_ticket(t, TOPICS[t], rng, ts, f"H{i:05d}", ambiguous_with=amb)
        # Bruit d'étiquetage (5 %) : rend la tâche réaliste et alimente la boucle de feedback
        if rng.random() < 0.05:
            row["true_category"] = rng.choice(cfg["labels"]["categories"])
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("created_at").reset_index(drop=True)
    df["source"], df["status"], df["scenario"] = "historique", "resolu", None
    # Pour les sujets non couverts par la FAQ, la réponse historique est plus vague (pas d'article de référence)
    return df


def generate_faq() -> pd.DataFrame:
    rows = []
    for i, (topic, spec) in enumerate(TOPICS.items()):
        if topic in FAQ_UNCOVERED:
            continue
        content = (f"Symptômes fréquents : {'; '.join(p.format(fac='F-XXXXX', cmd='CMD-XXXXXX', site='votre site', proj='X') for p in spec['probs'][:3])}.\n"
                   f"Solution : {spec['res']}")
        rows.append(dict(id=f"KB{i:03d}", title=f"{spec['subj']} : que faire ?", content=content, topic=topic))
    return pd.DataFrame(rows)


def generate_stream(cfg: dict, rng: random.Random, start: datetime) -> tuple[pd.DataFrame, dict]:
    """Flux de démo : trafic normal (Poisson) + pic d'incident croissant (montée exponentielle)."""
    d = cfg["data"]
    hours, base = d["stream_hours"], d["stream_base_rate_per_hour"]
    spike_topic, spike_h, mult = d["spike_topic"], d["spike_start_hour"], d["spike_peak_multiplier"]
    np_rng = np.random.default_rng(cfg["seed"])
    topics = list(TOPICS)
    rows, k = [], 0
    for minute in range(int(hours * 60)):
        t0 = start + timedelta(minutes=minute)
        for _ in range(np_rng.poisson(base / 60)):
            ts = t0 + timedelta(seconds=rng.uniform(0, 60))
            t = rng.choice(topics)
            row = make_ticket(t, TOPICS[t], rng, ts, f"S{k:05d}",
                              ambiguous_with=rng.choice(topics) if rng.random() < 0.06 else None,
                              degrade_format=rng.random() < 0.05)
            row["scenario"] = "normal"
            rows.append(row)
            k += 1
        h = minute / 60
        if h >= spike_h:  # pic : intensité qui croît de façon exponentielle jusqu'au facteur `mult`
            ramp = min(1.0, (h - spike_h) / 1.5)
            rate = (base / 20) * (mult ** (1.3 * ramp))   # ~3 tickets/h au début -> ~45/h au pic
            for _ in range(np_rng.poisson(rate / 60)):
                ts = t0 + timedelta(seconds=rng.uniform(0, 60))
                row = make_ticket(spike_topic, SPIKE_TOPICS[spike_topic], rng, ts, f"S{k:05d}",
                                  urgency=rng.choice(["haute", "critique"]),
                                  sentiment=rng.choice(["insatisfait", "frustre"]))
                row["scenario"] = "pic_" + spike_topic
                rows.append(row)
                k += 1
    df = pd.DataFrame(rows).sort_values("created_at").reset_index(drop=True)
    df["source"], df["status"], df["resolution"] = "flux", "ouvert", None
    spike_start = start + timedelta(hours=spike_h)
    scenario = dict(stream_start=start.isoformat(), spike_start=spike_start.isoformat(), spike_topic=spike_topic,
                    spike_category=SPIKE_TOPICS[spike_topic]["cat"],
                    spike_team=cfg["teams"][SPIKE_TOPICS[spike_topic]["cat"]]["name"],
                    n_tickets=len(df), n_spike=int((df["scenario"] != "normal").sum()))
    return df, scenario


def generate_demo_tickets(rng: random.Random, ts: datetime) -> pd.DataFrame:
    """Tickets scénarisés pour la soutenance (docs/05 étapes 2-3)."""
    rows = [
        dict(id="DEMO-CLAIR", subject="Double prélèvement",
             text="Bonjour, j'ai été prélevé deux fois pour mon abonnement ce mois-ci, facture F-48213. Merci de me rembourser rapidement. Cordialement."),
        # trois sujets mêlés -> confiance catégorie ≈ 0,34 < seuil -> file de revue (REQ-C1-02)
        dict(id="DEMO-AMBIGU", subject="Plusieurs soucis",
             text="Bonjour, mon mot de passe ne marche plus, l'imprimante est en panne et j'ai été facturé deux fois. Merci."),
        # urgence critique + frustration -> routé avec une priorité élevée (REQ-C1-04)
        dict(id="DEMO-FRUSTRE", subject="Compte bloqué",
             text="Troisième relance, personne ne me répond, je suis à bout. Mon compte est bloqué après plusieurs tentatives. C'est critique, toute l'équipe est à l'arrêt !"),
        dict(id="DEMO-FAQ-MFA", subject="Double authentification",
             text="Bonjour, j'ai changé de téléphone et je ne reçois plus le code de double authentification. Comment faire ?"),
    ]
    for r in rows:
        r.update(created_at=ts, source="demo", status="ouvert")
    return pd.DataFrame(rows)


def main() -> None:
    cfg = get_config()
    rng = random.Random(cfg["seed"])
    stream_start = datetime(2026, 12, 1, 8, 0, 0)
    hist_start = stream_start - timedelta(days=cfg["data"]["history_days"])

    hist = generate_historical(cfg, rng, hist_start)
    faq = generate_faq()
    stream, scenario = generate_stream(cfg, rng, stream_start)
    demo = generate_demo_tickets(rng, stream_start + timedelta(hours=1))

    hist.to_csv(data_path("raw", "tickets_historiques.csv"), index=False)
    faq.to_csv(data_path("raw", "faq.csv"), index=False)
    stream.to_csv(data_path("demo", "flux_demo.csv"), index=False)
    demo.to_csv(data_path("demo", "tickets_demo.csv"), index=False)
    with open(data_path("demo", "scenario.json"), "w", encoding="utf-8") as f:
        json.dump(scenario, f, ensure_ascii=False, indent=2)
    print(f"historique={len(hist)} faq={len(faq)} flux={len(stream)} (pic={scenario['n_spike']}) demo={len(demo)}")
    print(hist["true_category"].value_counts().to_dict())


if __name__ == "__main__":
    main()
