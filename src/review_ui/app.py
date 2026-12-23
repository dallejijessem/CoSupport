"""Interface de revue humaine + vue agent (Streamlit, port 8501) [LIV-04, REQ-D-05, REQ-D-02, REQ-D-03,
REQ-D-04, REQ-C1-02, REQ-C1-04, REQ-C2-03, REQ-C2-04, REQ-C3-02].

Toutes les données passent par l'API FastAPI (API_URL). Rien n'est « envoyé » sans clic d'un agent.
Lancement : streamlit run src/review_ui/app.py
"""
from __future__ import annotations

import os
from urllib.parse import quote

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
GRAFANA_URL = os.environ.get("GRAFANA_URL", "http://localhost:3000")
AIRFLOW_URL = os.environ.get("AIRFLOW_URL", "http://localhost:8080")
PUBLIC_API_URL = os.environ.get("PUBLIC_API_URL", "http://localhost:8000")

CATEGORIES = ["facturation", "reseau", "compte_acces", "applicatif", "materiel"]
URGENCIES = ["basse", "moyenne", "haute", "critique"]
SENTIMENTS = ["neutre", "insatisfait", "frustre"]
# display-only labels (internal values are still sent to the API)
CATEGORY_LABELS = {"facturation": "Billing", "reseau": "Network", "compte_acces": "Account access",
                   "applicatif": "Application", "materiel": "Hardware"}
URGENCY_LABELS = {"basse": "low", "moyenne": "medium", "haute": "high", "critique": "critical"}
SENTIMENT_LABELS = {"neutre": "neutral", "insatisfait": "dissatisfied", "frustre": "frustrated"}
ADOPTION_LABELS = {"telle_quelle": "sent as is", "modifiee": "edited", "rejetee": "rejected", "en_attente": "pending"}
ALERT_KIND_LABELS = {"cluster_emergent": "Emerging topic", "volume_categorie": "Volume spike",
                     "derive_vocabulaire": "Vocabulary drift"}
STATUS_LABELS = {"ouvert": "open", "en_revue": "in review", "resolu": "resolved", "ferme": "closed"}
LIBELLES = {**CATEGORY_LABELS, **URGENCY_LABELS, **SENTIMENT_LABELS, **ADOPTION_LABELS, **ALERT_KIND_LABELS,
            **STATUS_LABELS}
RAISONS = {"faible_confiance": "Low confidence", "mauvais_routage": "Misrouting", "autre": "Other"}
FIELD_LABELS = {"category": "Category", "urgency": "Urgency", "sentiment": "Sentiment", "team": "Team"}


def lib(v) -> str:
    return LIBELLES.get(v, v if v is not None else "—")


st.set_page_config(page_title="CoSupport", layout="wide")


# --------------------------------------------------------------------------- accès API
class ApiError(Exception):
    pass


def _request(method: str, path: str, timeout: float = 30, **kw):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=timeout, **kw)
    except requests.RequestException as e:
        raise ApiError(f"API unreachable ({API_URL}): {e}") from e
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        if isinstance(detail, list):  # erreurs de validation Pydantic
            detail = " ; ".join(str(d.get("msg", d)) for d in detail)
        prefix = "Service unavailable" if r.status_code == 503 else f"Error {r.status_code}"
        raise ApiError(f"{prefix}: {detail}")
    return r.json()


@st.cache_data(ttl=5, show_spinner=False)
def api_get(path: str, params: tuple = ()):
    return _request("GET", path, params=dict(params))


def get(path: str, **params):
    """GET mis en cache quelques secondes ; None (et message) en cas d'erreur."""
    try:
        return api_get(path, tuple(sorted((k, v) for k, v in params.items() if v is not None)))
    except ApiError as e:
        st.error(str(e))
        return None


def post(path: str, json=None, timeout: float = 30, success: str | None = None, **params):
    """POST ; vide le cache des listes ; affiche l'erreur éventuelle en français."""
    try:
        out = _request("POST", path, json=json, params=params or None, timeout=timeout)
    except ApiError as e:
        st.error(str(e))
        return None
    api_get.clear()
    if success:
        st.session_state["flash"] = success
    return out


def agent() -> str:
    return st.session_state.get("agent") or "agent.demo"


def open_in_agent_view(ticket_id: str) -> None:
    st.session_state["ticket_id"] = ticket_id
    st.session_state["goto"] = "Agent view"   # appliqué avant la création du menu (main)


# --------------------------------------------------------------------------- composants
def confidence_chart(pred: dict, threshold: float):
    rows = [("Category", pred["category"], pred["conf_category"]),
            ("Urgency", pred["urgency"], pred["conf_urgency"]),
            ("Sentiment", pred["sentiment"], pred["conf_sentiment"]),
            ("Overall confidence", "min(category, urgency)", pred["confidence"])]
    labels = [f"{n}: {lib(v)}" if n != "Overall confidence" else n for n, v, _ in rows]
    vals = [c for _, _, c in rows]
    colors = ["#c0392b" if c < threshold else "#2e86c1" for c in vals]
    colors[2] = "#7f8c8d"  # le sentiment n'intervient pas dans le seuil
    fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker_color=colors,
                           text=[f"{v:.0%}" for v in vals], textposition="auto"))
    fig.add_vline(x=threshold, line_dash="dash", line_color="#c0392b",
                  annotation_text=f"threshold {threshold:.0%}", annotation_position="top")
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=30, b=10), xaxis=dict(range=[0, 1], tickformat=".0%"),
                      yaxis=dict(autorange="reversed"), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


def show_sources(sources: list[dict], key: str) -> None:
    st.markdown("**Cited sources**")
    if not sources:
        st.caption("No sources.")
    for i, src in enumerate(sources or [], start=1):
        kind = "Resolved ticket" if src.get("type") == "ticket" else "FAQ article"
        score = src.get("score")
        title = f"[{i}] {kind} {src.get('doc_id', '')} — {src.get('title') or ''}"
        if score is not None:
            title += f" (similarity {score:.2f})"
        with st.expander(title):
            st.write(src.get("text") or "(text not available)")


def suggestion_actions(sugg: dict, key: str) -> None:
    """Boutons d'adoption : seul chemin d'envoi d'une réponse (REQ-C2-03, REQ-D-03)."""
    edited = st.text_area("Answer (editable before sending)", value=sugg["answer"], height=180, key=f"txt-{key}")
    c1, c2, c3 = st.columns(3)
    sid = sugg["id"]
    if c1.button("Send as is", key=f"tq-{key}", type="primary"):
        if post(f"/suggestions/{sid}/action", {"status": "telle_quelle", "agent": agent()},
                success="Answer sent as is (simulation: no e-mail sent)."):
            st.rerun()
    if c2.button("Send edited version", key=f"mod-{key}"):
        if edited.strip() == sugg["answer"].strip():
            st.warning("The text was not changed: use \"Send as is\".")
        elif post(f"/suggestions/{sid}/action", {"status": "modifiee", "final_text": edited, "agent": agent()},
                  success="Edited answer sent (simulation: no e-mail sent)."):
            st.rerun()
    if c3.button("Reject", key=f"rej-{key}"):
        if post(f"/suggestions/{sid}/action", {"status": "rejetee", "agent": agent()},
                success="Suggestion rejected: nothing was sent."):
            st.rerun()


def suggestion_block(sugg: dict, key: str) -> None:
    meta = [f"model {sugg.get('model')}"]
    if sugg.get("grounding_score") is not None:
        meta.append(f"grounding {sugg['grounding_score']:.0%}" + ("" if sugg.get("grounded") else " (NOT GROUNDED)"))
    meta.append(f"{sugg.get('tokens_in', 0)}+{sugg.get('tokens_out', 0)} tokens")
    meta.append(f"{sugg.get('latency_ms', 0) / 1000:.1f} s")
    st.caption(" · ".join(meta))
    if sugg.get("grounded") is False:
        st.warning("This answer is weakly grounded in the sources: check it carefully.")
    if sugg.get("status") == "en_attente":
        suggestion_actions(sugg, key)
    else:
        ad = sugg.get("adoption") or {}
        st.info(f"Suggestion handled: {lib(ad.get('status'))} by {ad.get('agent', '?')}.")
        st.text_area("Final text", value=ad.get("final_text") or sugg["answer"], height=140,
                     disabled=True, key=f"final-{key}")
    show_sources(sugg.get("sources") or [], key)


def alerts_banner(alerts: list[dict]) -> None:
    for a in alerts or []:
        delay = a.get("detection_delay_s")
        delay_txt = f" · detection delay {delay / 60:.0f} min" if delay is not None else ""
        label = " · confirmed" if a.get("human_label") == "vrai" else ""
        st.error(f"**Incident alert — {lib(a.get('kind'))}** ({a.get('team') or lib(a.get('category'))}){label}: "
                 f"{a.get('message')}{delay_txt}")


# --------------------------------------------------------------------------- en-tête
def header() -> None:
    st.title("CoSupport — Incident Response copilot (ITSM)")
    links = (f"[Grafana]({GRAFANA_URL}) · [Airflow]({AIRFLOW_URL}) · [API / Swagger]({PUBLIC_API_URL}/docs)")
    st.markdown(links)
    try:
        m = api_get("/metrics/summary", ())
    except ApiError as e:
        st.error(str(e))
        return
    cols = st.columns(6)
    cols[0].metric("Review queue", m["file_revue"])
    cols[1].metric("Processing queue", m["file_traitement"])
    cols[2].metric("Misrouting", f"{m['taux_mauvais_routage']:.1%}",
                   help=f"{m['tickets_mal_routes']} team corrections / {m['tickets_routes_auto']} automatically routed tickets")
    ta = m["taux_adoption"]
    cols[3].metric("Adoption (as is / edited)", f"{ta['telle_quelle']:.0%} / {ta['modifiee']:.0%}",
                   help=f"Rejected: {ta['rejetee']:.0%} — {sum(m['adoption'].values())} actions")
    cols[4].metric("Alerts to label", m["alertes_ouvertes"], help=f"{m['alertes_total']} alerts in total")
    cols[5].metric("Model", m.get("model_version") or "none",
                   help=f"Confidence threshold: {m['seuil_confiance']:.0%}")


# --------------------------------------------------------------------------- pages
def page_vue_agent() -> None:
    st.header("Agent view")
    st.caption("Classifier confidence, suggested answer with its sources and the team's incident alerts, "
               "gathered for one ticket (REQ-D-05).")
    revue = get("/queues/revue", limit=50) or []
    trait = get("/queues/traitement", limit=50) or []
    options = {}
    for q, tag in ((revue, "review"), (trait, "processing")):
        for t in q:
            options.setdefault(t["ticket_id"], f"{t['ticket_id']} [{tag}] {t.get('subject') or ''} "
                                               f"(priority {t['priority_score'] or 0:.2f})")
    current = st.session_state.get("ticket_id")
    ids = list(options)
    if current and current not in options:
        ids.insert(0, current)
        options[current] = current
    c1, c2 = st.columns([3, 2])
    choice = c1.selectbox("Ticket (review and processing queues)", ids, format_func=lambda i: options[i],
                          index=ids.index(current) if current in ids else 0) if ids else None
    typed = c2.text_input("…or ticket ID", placeholder="e.g. DEMO-AMBIGU")
    tid = typed.strip() or choice
    if not tid:
        st.info("No ticket to show: replay the stream (`make demo`) or send a ticket to the API.")
        return
    st.session_state["ticket_id"] = tid
    vue = get(f"/tickets/{quote(tid, safe='')}/vue-agent")
    if not vue:
        return
    t, p, r = vue["ticket"], vue["prediction"], vue["routing"]
    alerts_banner(vue["alerts"])

    left, right = st.columns([1, 1])
    with left:
        st.subheader(t.get("subject") or "(no subject)")
        st.caption(f"{t['id']} · received {t['created_at'][:16].replace('T', ' ')} · source {t['source']} · status **{lib(t['status'])}**")
        st.write(t["text"])
        if t.get("resolution") and t["status"] == "resolu":
            st.success(f"Answer sent: {t['resolution']}")
    with right:
        if not p:
            st.warning("This ticket has not been classified yet.")
        else:
            confidence_chart(p, vue["threshold"])
            if r["needs_review"]:
                st.warning(f"Confidence {p['confidence']:.0%} < threshold {vue['threshold']:.0%}: ticket in the review queue, "
                           f"not routed (likely team: {r['suggested_team']}).")
            else:
                mode = "automatically" if r["auto_routed"] else "after human validation"
                st.success(f"Routed {mode} to **{r['team']}**")
            load = r.get("team_load")
            st.markdown(f"Priority: **{(r['priority_score'] or 0):.2f}** · team load: "
                        f"**{load:.0%}**" if load is not None else f"Priority: **{(r['priority_score'] or 0):.2f}**")
            st.caption(f"Model {p['model_version']} · inference {p.get('latency_ms') or 0:.0f} ms")

    st.divider()
    st.subheader("Suggested answer (RAG copilot)")
    sugg = vue.get("suggestion")
    c1, c2 = st.columns([1, 3])
    label = "Generate a suggestion" if not sugg else "Regenerate"
    if c1.button(label, key="gen-sugg"):
        with st.spinner("Searching sources and generating (can take up to a minute on CPU)…"):
            if post(f"/tickets/{quote(tid, safe='')}/suggestion", timeout=600, force=bool(sugg)):
                st.rerun()
    if sugg:
        suggestion_block(sugg, f"va-{sugg['id']}")
    else:
        c2.caption("No suggestion for this ticket. Nothing is sent to the customer without your action.")

    if p:
        st.divider()
        st.subheader("Correct the classification or routing")
        noms = FIELD_LABELS
        c1, c2, c3 = st.columns(3)
        field = c1.selectbox("Field", list(noms), format_func=noms.get, key="corr-field")
        teams = [x["name"] for x in (get("/teams") or [])]
        values = {"category": CATEGORIES, "urgency": URGENCIES, "sentiment": SENTIMENTS, "team": teams}[field]
        current_val = (r or {}).get("team") if field == "team" else p.get(field)
        others = [v for v in values if v != current_val] or values
        val = c2.selectbox(f"New value (current: {lib(current_val)})", others, format_func=lib,
                           key=f"corr-val-{field}")
        reason = c3.selectbox("Reason", list(RAISONS), format_func=RAISONS.get,
                              index=0 if r and r["needs_review"] else 1, key="corr-reason")
        if st.button("Save correction", key="corr-save"):
            if post(f"/tickets/{quote(tid, safe='')}/correction",
                    {"field": field, "new_value": val, "agent": agent(), "reason": reason},
                    success="Correction saved and traced."):
                st.rerun()

    st.subheader("Correction history of this ticket")
    corr = vue.get("corrections") or []
    if corr:
        st.dataframe(_corrections_df(corr), hide_index=True, use_container_width=True)
    else:
        st.caption("No corrections.")


def _corrections_df(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["created_at"] = df["created_at"].str[:19].str.replace("T", " ")
    for c, labels in (("field", FIELD_LABELS), ("reason", RAISONS)):
        if c in df.columns:
            df[c] = df[c].map(lambda v, m=labels: m.get(v, v))
    for c in ("old_value", "new_value"):
        if c in df.columns:
            df[c] = df[c].map(lib)
    cols = {"created_at": "Date", "ticket_id": "Ticket", "field": "Field", "old_value": "Before",
            "new_value": "After", "agent": "Agent", "reason": "Reason", "used_in_model_version": "Used by model"}
    return df[[c for c in cols if c in df.columns]].rename(columns=cols)


def page_revue() -> None:
    st.header("Low-confidence queue")
    st.caption("Tickets whose confidence is below the threshold: not routed, sorted by priority (REQ-C1-02, LIV-04). "
               "Validating or correcting the label routes the ticket and traces the correction (REQ-D-02).")
    queue = get("/queues/revue") or []
    if not queue:
        st.success("The review queue is empty.")
    else:
        df = pd.DataFrame(queue)
        for c in ("category", "urgency", "sentiment"):
            df[c] = df[c].map(lib)
        st.dataframe(df[["ticket_id", "subject", "category", "urgency", "sentiment", "confidence", "priority_score"]]
                     .rename(columns={"ticket_id": "Ticket", "subject": "Subject", "category": "Predicted category",
                                      "urgency": "Urgency", "sentiment": "Sentiment", "confidence": "Confidence",
                                      "priority_score": "Priority"}),
                     hide_index=True, use_container_width=True,
                     column_config={"Confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
        n_show = (st.slider("Tickets shown for handling", 1, min(50, len(queue)), min(10, len(queue)))
                  if len(queue) > 1 else 1)
        for t in queue[:n_show]:
            with st.expander(f"{t['ticket_id']} — {t.get('subject') or ''} · confidence {t['confidence']:.0%} · "
                             f"priority {t['priority_score'] or 0:.2f}"):
                st.write(t["text"])
                c1, c2, c3 = st.columns(3)
                cat = c1.selectbox("Category", CATEGORIES, index=CATEGORIES.index(t["category"]),
                                   format_func=lib, key=f"rc-{t['ticket_id']}",
                                   help=f"Predicted: {lib(t['category'])} ({t['conf_category']:.0%})")
                urg = c2.selectbox("Urgency", URGENCIES, index=URGENCIES.index(t["urgency"]),
                                   format_func=lib, key=f"ru-{t['ticket_id']}",
                                   help=f"Predicted: {lib(t['urgency'])} ({t['conf_urgency']:.0%})")
                sen = c3.selectbox("Sentiment", SENTIMENTS, index=SENTIMENTS.index(t["sentiment"]),
                                   format_func=lib, key=f"rs-{t['ticket_id']}",
                                   help=f"Predicted: {lib(t['sentiment'])} ({t['conf_sentiment']:.0%})")
                b1, b2 = st.columns([1, 1])
                if b1.button("Validate and route", key=f"rv-{t['ticket_id']}", type="primary"):
                    if post(f"/tickets/{quote(t['ticket_id'], safe='')}/valider",
                            {"category": cat, "urgency": urg, "sentiment": sen, "agent": agent(),
                             "reason": "faible_confiance"},
                            success=f"Ticket {t['ticket_id']} validated and routed."):
                        st.rerun()
                if b2.button("Open in agent view", key=f"ro-{t['ticket_id']}"):
                    open_in_agent_view(t["ticket_id"])
                    st.rerun()

    st.divider()
    st.subheader("Report a misrouted ticket (after the fact)")
    routed = get("/queues/traitement", limit=100) or []
    if not routed:
        st.caption("No open routed ticket.")
        return
    opts = {t["ticket_id"]: f"{t['ticket_id']} — {t.get('subject') or ''} → {t['team']} ({lib(t['category'])})"
            for t in routed}
    with st.form("mauvais_routage"):
        tid = st.selectbox("Routed ticket", list(opts), format_func=opts.get)
        sel = next(t for t in routed if t["ticket_id"] == tid)
        st.caption(sel["text"][:400])
        cat = st.selectbox("Correct category", CATEGORIES, format_func=lib)
        if st.form_submit_button("Report and re-route"):
            if post(f"/tickets/{quote(tid, safe='')}/correction",
                    {"field": "category", "new_value": cat, "agent": agent(), "reason": "mauvais_routage"},
                    success=f"Misrouting reported for {tid}."):
                st.rerun()


def page_suggestions() -> None:
    st.header("Suggested answers")
    st.caption("Every generated answer must be validated by an agent: sent as is, edited then sent, "
               "or rejected (REQ-C2-03). Every action feeds the adoption rate (REQ-D-03).")
    with st.expander("Generate a suggestion for a ticket of the processing queue"):
        routed = get("/queues/traitement", limit=50) or []
        if routed:
            opts = {t["ticket_id"]: f"{t['ticket_id']} — {t.get('subject') or ''} ({t['team']})" for t in routed}
            tid = st.selectbox("Ticket", list(opts), format_func=opts.get, key="sg-ticket")
            if st.button("Generate"):
                with st.spinner("Generating…"):
                    if post(f"/tickets/{quote(tid, safe='')}/suggestion", timeout=600,
                            success=f"Suggestion generated for {tid}."):
                        st.rerun()
        else:
            st.caption("No open routed ticket.")
    queue = get("/queues/suggestions") or []
    if not queue:
        st.info("No suggestion waiting for validation.")
    for s in queue:
        tk = s.get("ticket") or {}
        with st.container(border=True):
            st.markdown(f"**{tk.get('id')} — {tk.get('subject') or ''}** · {s.get('team') or 'not routed'} · "
                        f"priority {(s.get('priority_score') or 0):.2f}")
            st.caption(tk.get("text") or "")
            suggestion_block(s, f"sq-{s['id']}")


def page_faq() -> None:
    st.header("FAQ to validate")
    st.caption("Recurring questions poorly covered by the knowledge base → draft article to be validated "
               "by a human before publication (REQ-C2-04).")
    c1, c2 = st.columns(2)
    if c1.button("Detect poorly covered questions", type="primary"):
        with st.spinner("Analysing recent tickets (and writing drafts)…"):
            out = post("/faq/detect", timeout=900)
            if out is not None:
                st.session_state["flash"] = f"{len(out)} draft(s) proposed."
                st.rerun()
    if c2.button("Re-index the vector store"):
        out = post("/jobs/reindex", success="Re-indexing started in the background (reindex job).")
        if out:
            st.rerun()
    queue = get("/queues/faq") or []
    if not queue:
        st.info("No pending draft.")
    for c in queue:
        with st.container(border=True):
            st.markdown(f"**Draft #{c['id']}** · {c['n_questions']} similar questions · "
                        f"max similarity with the FAQ: {c['max_kb_similarity']:.2f}")
            with st.expander("Example questions"):
                for q in (c.get("questions") or [])[:8]:
                    st.markdown(f"- `{q.get('ticket_id')}` {q.get('text')}")
            title = st.text_input("Title", value=c["draft_title"], key=f"ft-{c['id']}")
            content = st.text_area("Content", value=c["draft_content"], height=200, key=f"fc-{c['id']}")
            b1, b2 = st.columns(2)
            if b1.button("Validate and publish", key=f"fv-{c['id']}", type="primary"):
                if post(f"/faq/{c['id']}/validate", {"approve": True, "title": title, "content": content,
                                                     "agent": agent()},
                        success="Article validated: it will be indexed at the next re-indexing."):
                    st.rerun()
            if b2.button("Reject", key=f"fr-{c['id']}"):
                if post(f"/faq/{c['id']}/validate", {"approve": False, "agent": agent()},
                        success="Draft rejected."):
                    st.rerun()


def page_traitement() -> None:
    st.header("Processing queue and team load")
    st.caption("Priority = 0.5·urgency + 0.2·sentiment + 0.3·team load (ADR-08). "
               "Increasing a team's load moves its tickets up (REQ-C1-04).")
    teams = get("/teams") or []
    if teams:
        with st.form("charges"):
            st.markdown("**Added load per team** (simulated tickets on top of open tickets)")
            cols = st.columns(len(teams))
            new = {}
            for col, t in zip(cols, teams):
                new[t["name"]] = col.slider(t["name"], 0, int(t["capacity"]) * 2, int(t["load_offset"]),
                                            key=f"lo-{t['name']}",
                                            help=f"{t['n_open']} open tickets · capacity {t['capacity']} · load {t['load']:.0%}")
                col.progress(min(1.0, t["load"]), text=f"load {t['load']:.0%}")
            if st.form_submit_button("Apply loads", type="primary"):
                st.session_state["prev_order"] = st.session_state.get("last_order", {})
                ok = True
                for t in teams:
                    if new[t["name"]] != t["load_offset"]:
                        ok &= post(f"/teams/{quote(t['name'], safe='')}/load", {"load_offset": new[t["name"]]}) is not None
                if ok:
                    st.session_state["flash"] = "Loads applied, priorities recomputed."
                    st.rerun()
    names = ["(all teams)"] + [t["name"] for t in teams]
    team = st.selectbox("Team", names)
    queue = get("/queues/traitement", team=None if team == names[0] else team, limit=50) or []
    if not queue:
        st.info("The queue is empty.")
        return
    prev = st.session_state.get("prev_order", {})
    st.session_state["last_order"] = {q["ticket_id"]: q["rank"] for q in queue}
    df = pd.DataFrame(queue)

    def delta(row):
        old = prev.get(row["ticket_id"])
        if old is None or old == row["rank"]:
            return ""
        return f"↑ {old - row['rank']}" if old > row["rank"] else f"↓ {row['rank'] - old}"

    df["evol"] = df.apply(delta, axis=1)
    df["urgency"] = df["urgency"].map(lib)
    df["sentiment"] = df["sentiment"].map(lib)
    st.dataframe(df[["rank", "evol", "ticket_id", "subject", "team", "urgency", "sentiment", "priority_score"]]
                 .rename(columns={"rank": "Rank", "evol": "Change", "ticket_id": "Ticket", "subject": "Subject",
                                  "team": "Team", "urgency": "Urgency", "sentiment": "Sentiment",
                                  "priority_score": "Priority"}),
                 hide_index=True, use_container_width=True, height=600,
                 column_config={"Priority": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})


def page_alertes() -> None:
    st.header("Incident alerts")
    st.caption("Abnormal spikes detected in the stream (sliding window, simulated time) and sent to the team in charge "
               "(REQ-C3-02). Teams label them as true / false incidents (REQ-D-04).")
    c1, c2, c3 = st.columns([1, 2, 1])
    if c1.button("Run detection", type="primary"):
        with st.spinner("Detecting…"):
            out = post("/anomaly/run", timeout=600)
            if out is not None:
                st.session_state["flash"] = f"{len(out)} new alert(s)."
                st.rerun()
    teams = ["(all)"] + [t["name"] for t in (get("/teams") or [])]
    team = c2.selectbox("Team", teams)
    hide_false = c3.checkbox("Hide false alarms", value=False)
    alerts = get("/alerts", team=None if team == teams[0] else team, open=True if hide_false else None) or []
    if not alerts:
        st.info("No alerts.")
    for a in alerts:
        delay = a.get("detection_delay_s")
        label = {"vrai": "True incident", "faux": "False alarm"}.get(a.get("human_label"), "To label")
        with st.container(border=True):
            st.markdown(f"**{lib(a['kind'])}** · {a.get('team') or '—'} · {lib(a.get('category'))} · "
                        f"detected at {a['sim_time'][:16].replace('T', ' ')} (simulated time) · **{label}**")
            st.write(a["message"])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Score", f"{a['score']:.2f}")
            m2.metric("Tickets in window", a.get("n_tickets", 0))
            m3.metric("Baseline", f"{a['baseline']:.1f}" if a.get("baseline") is not None else "—")
            m4.metric("Detection delay", f"{delay / 60:.0f} min" if delay is not None else "—")
            if a.get("topic_terms"):
                st.caption(f"Terms: {a['topic_terms']}")
            if a.get("example_ticket_ids"):
                with st.expander("Example tickets"):
                    for tid in a["example_ticket_ids"][:10]:
                        if st.button(f"Open {tid}", key=f"ex-{a['id']}-{tid}"):
                            open_in_agent_view(tid)
                            st.rerun()
            if a.get("human_label"):
                st.caption(f"Labelled by {a.get('labeled_by')} on {(a.get('labeled_at') or '')[:16].replace('T', ' ')}")
            b1, b2, _ = st.columns([1, 1, 3])
            if b1.button("True incident", key=f"av-{a['id']}"):
                if post(f"/alerts/{a['id']}/label", {"label": "vrai", "agent": agent()}, success="Alert confirmed."):
                    st.rerun()
            if b2.button("False alarm", key=f"af-{a['id']}"):
                if post(f"/alerts/{a['id']}/label", {"label": "faux", "agent": agent()},
                        success="Alert marked as false."):
                    st.rerun()


def page_historique() -> None:
    st.header("Correction history")
    st.caption("Who, when, before / after, reason — consumed by classifier retraining (REQ-D-02).")
    tid = st.text_input("Filter by ticket", placeholder="ticket ID (empty = all)")
    rows = get("/corrections", ticket_id=tid.strip() or None) or []
    if not rows:
        st.info("No corrections recorded.")
        return
    df = _corrections_df(rows)
    c1, c2, c3 = st.columns(3)
    c1.metric("Corrections", len(df))
    c2.metric("Corrected tickets", df["Ticket"].nunique())
    c3.metric("Already used for retraining", int(df["Used by model"].notna().sum())
              if "Used by model" in df else 0)
    st.dataframe(df, hide_index=True, use_container_width=True)


PAGES = {
    "Agent view": page_vue_agent,
    "Low-confidence queue": page_revue,
    "Suggested answers": page_suggestions,
    "FAQ to validate": page_faq,
    "Processing queue & load": page_traitement,
    "Incident alerts": page_alertes,
    "Correction history": page_historique,
}


def main() -> None:
    with st.sidebar:
        st.markdown("### Agent")
        st.session_state.setdefault("agent", "agent.demo")
        st.text_input("Agent name", key="agent", help="Recorded in corrections, adoptions and alert labels")
        st.markdown("### Navigation")
        st.session_state.setdefault("page", "Agent view")
        if st.session_state["page"] not in PAGES:  # stale page name from an older session
            st.session_state["page"] = "Agent view"
        if st.session_state.get("goto"):
            st.session_state["page"] = st.session_state.pop("goto")
        st.radio("Page", list(PAGES), key="page", label_visibility="collapsed")
        st.divider()
        if st.button("Refresh"):
            api_get.clear()
            st.rerun()
        st.caption(f"API: {API_URL}")
    header()
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))
    PAGES[st.session_state["page"]]()


main()
