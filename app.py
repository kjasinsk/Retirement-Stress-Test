"""
Retirement Stress Test - Shiny for Python app

Sidebar: describe your situation in plain English (the LLM fills the inputs), or type the inputs directly.
Main area: chance of success, highest safe spending, bad-case money left, balance fan chart, spending curve,
retirement-age comparison and an AI-written client summary whose numbers are checked against the model.
All math is done in Python (stress.py); the LLM (llm_helpers.py, LangChain + Groq) only reads and writes words.

Run:  shiny run app.py   then open http://127.0.0.1:8000   (or double-click run_app.bat on Windows)
"""
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.offline
import pandas as pd
from shiny import App, reactive, render, req, ui

import llm_helpers
from report import events_text, facts_for, mix_text, report_html, summarize_run
from stress import (END_AGE, LTCMA, forecast_history, input_problems, make_paths, max_safe_spending, ss_factor,
                    run_plan, success)

HERE = Path(__file__).parent
HISTORY = pd.read_csv(HERE / "market_history.csv")
FIRST_YEAR, LAST_YEAR = int(HISTORY["year"].min()), int(HISTORY["year"].max())
MIN_WINDOW = 10   # the model stitches 5-year blocks, so keep at least 10 years to sample from
BLUE, RED, GOLD, INK = "#0F2236", "#A3412F", "#8C6A47", "#23303D"   # navy, brick, bronze, ink
PLAN_COLORS = [BLUE, GOLD, RED, "#2E6B4F", "#6B7480"]                 # one colour per saved plan
MAX_PLANS = len(PLAN_COLORS)
# Plotly's JavaScript is served from ./www, so the charts work without an internet connection
WWW = Path(__file__).with_name("www")
if not (WWW / "plotly.min.js").exists():
    WWW.mkdir(exist_ok=True)
    (WWW / "plotly.min.js").write_text(plotly.offline.get_plotlyjs(), encoding="utf-8")


CHAT_GREETING = ("Hi! Try asking: **What if I retire 2 years later?**, **What if I put 80% in stocks?**, "
                 "**What if markets are worse than history?** or **What if I wait until 70 for Social Security?**")
CHAT_LABELS = {"age": "Current age", "retire_age": "Retire at", "savings": "Savings today",
               "contribution": "Saving per year", "spending": "Yearly spending", "ss": "Social Security at 67",
               "ss_age": "Social Security starts at", "stocks": "Stocks", "target": "Target chance of success",
               "haircut": "Worse future (stock return cut)", "tax": "Tax rate", "flex": "Flexible spending cut",
               "scenario": "Market returns"}
MONEY_INPUTS = {"savings", "contribution", "spending", "ss"}
PCT_INPUTS = {"stocks", "target", "tax", "flex"}


def show_value(key, value):
    """How an input value is written in the chat (Python formats it, not the AI)."""
    if key == "scenario":
        return llm_helpers.SCENARIOS.get(value, str(value))
    if key in MONEY_INPUTS:
        return f"${value:,.0f}"
    if key in PCT_INPUTS:
        return f"{value:g}%"
    if key == "haircut":
        return f"{value:g} points a year"
    return f"{value:g}"


def chat_results(before, after, changes, previous, header="New results from the model"):
    """Markdown with the model's numbers before and after the change, written by Python."""
    lines = []
    if changes:
        lines.append("**Changed:** " + "; ".join(
            f"{CHAT_LABELS[k]} {show_value(k, previous[k])} \u2192 {show_value(k, v)}" for k, v in changes.items()))
    def row(label, key, fmt):
        now = fmt(after[key])
        was = f" (was {fmt(before[key])})" if before is not None and fmt(before[key]) != now else ""
        return f"- {label}: **{now}**{was}"
    money = lambda x: f"${x:,.0f}"                                    # noqa: E731
    lines += [f"**{header}:**",
              row(f"Chance the money lasts to {END_AGE}", "success", lambda x: f"{x:.1%}"),
              row("Highest safe yearly spending", "safe", money),
              row(f"Left at {END_AGE} in a bad future", "p10", money),
              row(f"Left at {END_AGE} in a typical future", "p50", money)]
    return "\n\n".join(lines[:-4]) + "\n" + "\n".join(lines[-4:])


def chart(fig, height=330):
    """Plotly figure -> HTML that Shiny inserts into the page (hover shows exact values)."""
    fig.update_layout(height=height, margin=dict(l=55, r=20, t=10, b=45), template="simple_white",
                      font=dict(size=12, family="Segoe UI, Helvetica Neue, Arial", color="#23303D"),
                      paper_bgcolor="white", plot_bgcolor="white", legend=dict(orientation="h", y=1.08, x=0))
    return ui.HTML(fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": False}))

app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.head_content(ui.tags.script(src="plotly.min.js"), ui.tags.link(rel="stylesheet", href="style.css")),
        ui.div("Describe the client", class_="section-label"),
        ui.input_text_area("story", None, rows=4,
                           value="I'm 58 and have about $900k saved. I put away $20k a year, want to retire at 63 and "
                                 "spend around $55k a year. I expect about $2,000 a month from Social Security, and "
                                 "I'm invested roughly 60/40."),
        ui.input_action_button("fill", "Fill inputs from description (AI)", class_="btn-outline-primary"),
        ui.output_ui("fill_status"),
        ui.div("Client profile", class_="section-label"),
        ui.layout_columns(ui.input_numeric("age", "Current age", 58, min=30, max=80),
                          ui.input_numeric("retire_age", "Retire at", 63, min=40, max=80)),
        ui.input_numeric("savings", "Savings today ($)", 900_000, step=50_000),
        ui.input_numeric("contribution", "Saving per year until retirement ($)", 20_000, step=1_000),
        ui.input_numeric("spending", "Yearly spending in retirement, today's $", 55_000, step=1_000),
        ui.layout_columns(ui.input_numeric("ss", "Social Security per year at 67 ($)", 24_000, step=1_000),
                          ui.input_numeric("ss_age", "Starts at age", 67, min=62, max=70), col_widths=(7, 5)),
        ui.output_ui("ss_note"),
        ui.div("One-time money (optional, today's $)", class_="section-label"),
        ui.layout_columns(ui.input_numeric("exp_amt", "One-time expense ($)", 0, min=0, step=10_000),
                          ui.input_numeric("exp_age", "At age", 60, min=18, max=94), col_widths=(7, 5)),
        ui.layout_columns(ui.input_numeric("inc_amt", "One-time income ($)", 0, min=0, step=10_000),
                          ui.input_numeric("inc_age", "At age", 70, min=18, max=94), col_widths=(7, 5)),
        ui.p("For example college costs or a new roof (expense), or a house sale or inheritance (income). "
             "Leave at $0 to skip. Amounts are in today's dollars and grow with inflation.", class_="msg-note"),
        ui.div("Portfolio and assumptions", class_="section-label"),
        ui.input_radio_buttons("scenario", "Market returns", {
            "history": "Historical returns",
            "ltcma": "J.P. Morgan 2027 LTCMA forecast"}, selected="history"),
        ui.panel_conditional(
            "input.scenario === 'ltcma'",
            ui.layout_columns(
                ui.input_numeric("ltcma_stocks", "U.S. stocks (%/yr)", LTCMA["stocks"] * 100, step=0.1),
                ui.input_numeric("ltcma_bonds", "U.S. bonds (%/yr)", LTCMA["bonds"] * 100, step=0.1)),
            ui.p("Source: J.P. Morgan Asset Management, 2027 Long-Term Capital Market Assumptions (Oct 2026): "
                 "U.S. large cap equities 7.5%, U.S. intermediate Treasuries 4.6%, 10-15 year compound returns. "
                 "Historical years are shifted so their averages match; crashes and swings stay.",
                 class_="msg-note")),
        ui.input_slider("years", "Historical years to draw from", FIRST_YEAR, LAST_YEAR, (FIRST_YEAR, LAST_YEAR),
                        step=1, sep="", drag_range=True),
        ui.p(f"The 25,000 futures are built only from years in this window (at least {MIN_WINDOW} years).",
             class_="msg-note"),
        ui.input_slider("stocks", "Stocks in the portfolio (%)", 0, 100, 60, step=5),
        ui.input_checkbox("glide", "Lower stocks as retirement nears (glide path)", False),
        ui.panel_conditional(
            "input.glide",
            ui.input_slider("glide_end", "Stocks at retirement and after (%)", 0, 100, 40, step=5),
            ui.p("The stock share moves in a straight line from the slider above (today) to this one (at "
                 "retirement), then stays there, like a target-date fund.", class_="msg-note")),
        ui.input_slider("target", "Target chance of success (%)", 70, 99, 85),
        ui.input_slider("haircut", "Worse future: cut stock returns by (points per year)", 0.0, 4.0, 0.0, step=0.5),
        ui.input_slider("tax", "Tax rate on withdrawals (%)", 0, 40, 0, step=1),
        ui.input_slider("flex", "Flexible spending: after a losing year, spend less by (%)", 0, 30, 0, step=5),
        ui.output_ui("problems"),
        ui.input_action_button("run", "Run stress test", class_="btn-primary"),
        width=370,
    ),
    ui.div(ui.h2("Retirement Plan Stress Test"), ui.div(ui.output_text("subtitle"), class_="sub"), class_="page-head"),
    ui.layout_columns(
        ui.value_box("Chance the money lasts to age 95", ui.output_text("vb_success")),
        ui.value_box("Highest safe yearly spending", ui.output_text("vb_safe")),
        ui.value_box("Left at 95 in a bad future (today's $)", ui.output_text("vb_bad")),
        ui.value_box("Total put in before retiring (today's $)", ui.output_text("vb_contrib"),
                     ui.div(ui.output_text("vb_contrib_note"), class_="vb-note")),
    ),
    ui.navset_card_underline(
        ui.nav_panel("Wealth over time", ui.output_ui("fan")),
        ui.nav_panel("Ask about your plan",
                     ui.p("Ask a what-if question in plain English. The AI picks which inputs to change, the model "
                          "reruns, and the new numbers come straight from the model (the AI never does math). "
                          "The inputs on the left change too, so every tab updates.", class_="msg-note"),
                     ui.chat_ui("planchat", messages=[CHAT_GREETING], height="430px",
                                placeholder="e.g. What if I retire at 65 and spend $5k less?")),
        ui.nav_panel("Range of outcomes",
                     ui.input_radio_buttons("hist_when", None, {"end": "Money left at age 95",
                                                                "retire": "Money at retirement"},
                                            selected="end", inline=True),
                     ui.output_ui("hist")),
        ui.nav_panel("Spending vs. success", ui.output_ui("curve")),
        ui.nav_panel("Retire earlier/later", ui.output_data_frame("ages")),
        ui.nav_panel("History windows", ui.output_ui("windows")),
        ui.nav_panel("Social Security", ui.output_ui("ss_timing")),
        ui.nav_panel("Compare plans",
                     ui.layout_columns(
                         ui.input_text("plan_name", None, "Plan A", placeholder="Name this plan"),
                         ui.input_action_button("save_plan", "Save current results as a plan", class_="btn-primary btn-sm"),
                         ui.input_action_button("clear_plans", "Clear saved plans", class_="btn-outline-secondary btn-sm"),
                         col_widths=(4, 5, 3)),
                     ui.output_ui("plans")),
        ui.nav_panel("Methodology", ui.markdown(
            "- **Market futures:** 25,000 paths, each stitched from random 5-year stretches of real 1928-2025 "
            "stock, bond and inflation data (keeps crashes and streaks like the 1970s).\n"
            "- **Year window:** the year slider limits which historical years the futures are drawn from (for "
            "example 1980-2025 only). Shorter windows hold fewer crashes and booms, so results swing more.\n"
            "- **Social Security timing:** the benefit is entered at full retirement age (67). Starting earlier "
            "lowers it and starting later raises it, using the Social Security Administration's rules (62 = 70%, "
            "70 = 124%). Checks received before retiring are added to savings.\n"
            "- **Flexible spending:** after a year when the portfolio lost money, the client spends the chosen "
            "percent less the next year, then goes back to normal. 'Highest safe spending' is the normal level.\n"
            "- **Compare plans:** saves the inputs and results of each run so plans can be shown side by side.\n"
            "- **History windows:** runs the same plan on futures built from 1928+, 1950+, 1970+ and 1990+ (and the "
            "slider's window), so you can see how much the answer depends on which past you think is most like the "
            "future.\n"
            "- **Glide path (optional):** the stock share moves in a straight line from today's share to the "
            "'stocks at retirement' share, then stays there, like a target-date fund.\n"
            "- **One-time money (optional):** one expense and one income at chosen ages, in today's dollars, grown "
            "with inflation and added or taken at the start of that year (not taxed). If an expense empties the "
            "savings, that future counts as running out.\n"
            "- **Range of outcomes:** a histogram of all 25,000 futures, showing how much money is left at 95 "
            "(or at retirement). Red is the share of futures where the money ran out.\n"
            "- **Each year:** contributions before retiring; after retiring, spending minus Social Security is "
            "withdrawn; both grow with inflation; 0.5% yearly fee; rebalanced to the stock/bond mix.\n"
            "- **J.P. Morgan forecast option:** J.P. Morgan Asset Management's 2027 Long-Term Capital Market "
            "Assumptions expect 7.5% a year for U.S. large-cap stocks and 4.6% for U.S. intermediate Treasuries over "
            "10-15 years (history averaged 10.0% and 4.5%). Every historical year's return is moved by the same amount "
            "so the long-run average matches the forecast; crashes, swings and inflation stay as they happened.\n"
            "- **Highest safe spending:** binary search for the most the client can spend with at least the target chance.\n"
            "- **AI:** reads the description into inputs and writes the summary from numbers Python formatted. "
            "It never does math, and every number in its summary is checked.\n"
            "- **Ask about your plan (chat):** the AI only chooses which inputs to change. Python checks each change "
            "(known input, allowed range), updates the inputs, reruns the model and writes every result number. "
            "If the AI's own sentence contains a number that is not from the client or the inputs, it is replaced.\n"
            "- **Taxes:** one flat rate on money taken out of savings (the withdrawal is grossed up so the client still "
            "gets their spending after tax). Real taxes depend on account type and state."))),
    ui.card(ui.card_header("Client summary"),
            ui.layout_columns(
                ui.input_action_button("summarize", "Write AI summary", class_="btn-outline-primary btn-sm"),
                ui.download_button("report", "Download client report", class_="btn-outline-secondary btn-sm")),
            ui.output_ui("summary")),
    ui.div("Educational illustration based on historical market data, not investment advice. Past performance does "
           "not guarantee future results. Taxes are simplified to one flat rate.", class_="disclaimer"),
    title=ui.span("Retirement Stress Test", ui.span("Wealth planning \u00b7 Monte Carlo analysis", class_="tagline"),
                  class_="brand"),
    fillable=False,
)


def server(input, output, session):
    fill_msg = reactive.value("")
    summary_state = reactive.value(None)

    # ---- AI: plain English -> inputs (user sees and can change them before running) ----
    @reactive.effect
    @reactive.event(input.fill)
    def _fill():
        try:
            p = llm_helpers.parse_inputs(input.story())
        except Exception as e:                                    # no key, no network, bad JSON ...
            fill_msg.set(f"AI could not read the description: {type(e).__name__}. Type the inputs instead.")
            return
        updates = {"age": "current_age", "retire_age": "retirement_age", "savings": "savings",
                   "contribution": "annual_contribution", "spending": "annual_spending", "ss": "social_security"}
        filled = 0
        for input_id, key in updates.items():
            if p.get(key) is not None:
                ui.update_numeric(input_id, value=p[key])
                filled += 1
        if p.get("stock_share") is not None:
            ui.update_slider("stocks", value=round(float(p["stock_share"]) * 100))
            filled += 1
        fill_msg.set(f"AI filled {filled} of 7 inputs. Check them, then press Run stress test.")

    @render.ui
    def fill_status():
        return ui.p(fill_msg(), class_="msg-ok") if fill_msg() else None

    # ---- input checks (live, as the user types) ----
    def current_plan():
        return dict(current_age=input.age(), retire_age=input.retire_age(), savings=input.savings(),
                    contribution=input.contribution(), spending=input.spending(), social_security=input.ss(),
                    stock_share=input.stocks() / 100, tax_rate=input.tax() / 100,
                    ss_age=input.ss_age(), flex_cut=input.flex() / 100,
                    stock_share_end=input.glide_end() / 100 if input.glide() else None,
                    events=tuple((int(a), sign * float(x)) for x, a, sign in
                                 ((input.exp_amt(), input.exp_age(), -1), (input.inc_amt(), input.inc_age(), 1))
                                 if x and a is not None))

    @reactive.calc
    def checks():
        errors, warnings = input_problems(**current_plan())
        y0, y1 = input.years()
        if y1 - y0 + 1 < MIN_WINDOW:
            errors = errors + [f"Pick at least {MIN_WINDOW} historical years (now {y0}-{y1})."]
        elif y1 - y0 + 1 < 30:
            warnings = warnings + [f"Only {y1 - y0 + 1} years of history: fewer crashes and booms to draw from."]
        return errors, warnings

    @render.ui
    def problems():
        errors, warnings = checks()
        items = [ui.p("\u26d4 " + e, class_="msg-bad") for e in errors]
        items += [ui.p("\u26a0 " + w, class_="msg-warn") for w in warnings]
        return ui.div(*items) if items else None

    # ---- the model (runs on the button, and once at start) ----
    chat_rerun = reactive.value(0)                                # the chat reruns the model without the button

    @reactive.calc
    @reactive.event(input.run, chat_rerun, ignore_none=False)
    def sim():
        req(not checks()[0])                                      # don't run on impossible inputs
        plan = current_plan()
        plan["current_age"], plan["retire_age"] = int(plan["current_age"]), int(plan["retire_age"])
        plan["ss_age"] = int(plan["ss_age"])
        y0, y1 = (int(y) for y in input.years())
        history = HISTORY[HISTORY["year"].between(y0, y1)].reset_index(drop=True)
        scenario, ltcma = None, None
        if input.scenario() == "ltcma":
            s_ret, b_ret = (input.ltcma_stocks() or LTCMA["stocks"] * 100), (input.ltcma_bonds() or LTCMA["bonds"] * 100)
            history = forecast_history(history, s_ret / 100, b_ret / 100)
            ltcma = (s_ret / 100, b_ret / 100)
            scenario = f"J.P. Morgan 2027 LTCMA forecast: U.S. stocks {s_ret:.1f}%, U.S. bonds {b_ret:.1f}% a year"
        paths = make_paths(history, END_AGE - plan["current_age"], stock_haircut=input.haircut() / 100)
        r = summarize_run(paths, plan, target=input.target() / 100, haircut=input.haircut(), scenario=scenario,
                          years=(y0, y1))
        r["ltcma"] = ltcma
        return r

    @reactive.effect
    def _reset_summary():
        sim()                                                     # an old summary no longer matches new results
        summary_state.set(None)

    @render.text
    def subtitle():
        r = sim()
        worse = f" Stock returns cut by {r['haircut']:.1f} points a year." if r["haircut"] else ""
        worse += f" Withdrawals taxed at {r['plan']['tax_rate']:.0%}." if r["plan"]["tax_rate"] else ""
        worse += f" Spending cut {r['plan']['flex_cut']:.0%} after losing years." if r["plan"]["flex_cut"] else ""
        worse += f" Glide path: {mix_text(r['plan'])}." if r["plan"].get("stock_share_end") is not None else ""
        worse += f" One-time money: {events_text(r['plan'])}." if r["plan"].get("events") else ""
        y0, y1 = r["years"]
        basis = (f"{y0}-{y1} history adjusted to J.P. Morgan's 2027 forecast" if r["scenario"]
                 else f"{y0}-{y1} history")
        return (f"25,000 market futures from {basis}, age {r['plan']['current_age']} to {END_AGE}, "
                f"retiring at {r['plan']['retire_age']}, Social Security from {r['plan']['ss_age']}.{worse}")

    @render.ui
    def ss_note():
        amount, age = input.ss(), input.ss_age()
        if amount is None or age is None or not 62 <= age <= 70:
            return None
        return ui.p(f"Starting at {age}: ${amount * ss_factor(age):,.0f} a year ({ss_factor(age):.0%} of the "
                    "age-67 amount), rising with inflation.", class_="msg-note")

    @render.text
    def vb_success():
        return f"{sim()['success']:.1%}"

    @render.text
    def vb_safe():
        return f"${sim()['safe']:,.0f}"

    @render.text
    def vb_bad():
        return f"${sim()['p10']:,.0f}"

    @render.text
    def vb_contrib():
        return f"${sim()['contrib_total']:,.0f}"

    @render.text
    def vb_contrib_note():
        r = sim()
        n = r["contrib_years"]
        if n == 0:
            return "Already retired: no more saving"
        return (f"{n} years \u00d7 ${r['plan']['contribution']:,.0f}/yr \u00b7 typical balance at retirement "
                f"${r['retire_p50']:,.0f}")

    @render.ui
    def hist():
        r = sim()
        n_paths = r["real"].shape[1]
        if input.hist_when() == "retire":
            k = r["contrib_years"]
            if k == 0:
                return ui.p("The client is retiring now, so every future starts retirement with today's savings.",
                            class_="msg-note")
            values, label = r["real"][k], f"Money at retirement (age {r['plan']['retire_age']})"
            broke = np.zeros(n_paths, dtype=bool)
        else:
            values, label = r["real"][-1], f"Money left at age {END_AGE}"
            broke = ~np.isnan(r["out"])
        cap = max(float(np.percentile(values, 99)), 1.0)       # top 1% grouped in the last bar so the chart is readable
        start = 0.0 if input.hist_when() == "end" else float(values.min())
        edges = np.linspace(start, max(cap, start + 1.0), 41)
        clipped = np.minimum(values, edges[-1])
        ok_counts, _ = np.histogram(clipped[~broke], bins=edges)
        broke_counts, _ = np.histogram(clipped[broke], bins=edges)
        mids, width = (edges[:-1] + edges[1:]) / 2 / 1e6, (edges[1] - edges[0]) / 1e6
        lo_txt = [f"${a / 1e6:.2f}M-${b / 1e6:.2f}M" for a, b in zip(edges[:-1], edges[1:])]
        lo_txt[-1] = f"${edges[-2] / 1e6:.2f}M or more"
        fig = go.Figure()
        fig.add_trace(go.Bar(x=mids, y=ok_counts / n_paths * 100, width=width * 0.95, marker_color=BLUE,
                             name="Money lasted", customdata=np.c_[lo_txt, ok_counts],
                             hovertemplate="%{customdata[0]}: %{customdata[1]:,} futures (%{y:.1f}%)<extra></extra>"))
        if broke.any():
            fig.add_trace(go.Bar(x=mids, y=broke_counts / n_paths * 100, width=width * 0.95, marker_color=RED,
                                 name=f"Ran out of money ({broke.mean():.1%})", customdata=np.c_[lo_txt, broke_counts],
                                 hovertemplate="Ran out: %{customdata[1]:,} futures (%{y:.1f}%)<extra></extra>"))
        p10, p50, p90 = np.percentile(values, [10, 50, 90]) / 1e6
        top = float(max((ok_counts + broke_counts).max() / n_paths * 100, 1)) * 1.12
        for x, name, color, h in ((p10, "bad (10th)", RED, 1.0), (p50, "median", GOLD, 0.9), (p90, "good (90th)", INK, 1.0)):
            fig.add_trace(go.Scatter(x=[x, x], y=[0, top * h], mode="lines+text", text=["", f" {name}: ${x:.2f}M"],
                                     textposition="top right", line=dict(color=color, dash="dot", width=1.5),
                                     showlegend=False, hoverinfo="skip"))
        fig.update_layout(barmode="stack", bargap=0)
        fig.update_xaxes(title=f"{label}, $ millions in today's dollars",
                         rangemode="tozero" if start == 0 else "normal")
        fig.update_yaxes(title="Share of the 25,000 futures (%)", range=[0, top * 1.08])
        # The chances in words, so nobody has to add up bars (professor's feedback: let users see the probabilities)
        odds = []
        if input.hist_when() == "end":
            odds.append(f"<b>{broke.mean():.0%}</b> run out of money before {END_AGE}")
        for t in (500_000, 1_000_000, 2_000_000):
            odds.append(f"<b>{(values >= t).mean():.0%}</b> have at least ${t / 1e6:g}M")
        odds_line = ui.p(ui.HTML(f"Chances across the {n_paths:,} futures for {label.lower()}, in today's dollars: "
                                 + " · ".join(odds) + "."), class_="msg-note")
        return ui.div(chart(fig, height=360), odds_line,
                      ui.p(f"Each bar counts how many of the {n_paths:,} market futures end in that range. "
                           f"The last bar groups the top 1% (${edges[-2] / 1e6:.2f}M or more).", class_="msg-note"))

    @render.ui
    def fan():
        r = sim()
        ages = r["plan"]["current_age"] + np.arange(r["real"].shape[0])
        p10, p50, p90 = np.percentile(r["real"], [10, 50, 90], axis=1) / 1e6
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ages, y=p90, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=ages, y=p10, fill="tonexty", fillcolor="rgba(140,106,71,0.16)", line=dict(width=0),
                                 name="10th-90th percentile", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=ages, y=p50, name="Typical future (median)", line=dict(color=BLUE, width=3),
                                 hovertemplate="Age %{x}: $%{y:.2f}M<extra>median</extra>"))
        fig.add_trace(go.Scatter(x=ages, y=p10, name="Bad future (10th pct.)", line=dict(color=RED, width=2),
                                 hovertemplate="Age %{x}: $%{y:.2f}M<extra>10th pct.</extra>"))
        top = float(p90.max()) * 1.05
        fig.add_trace(go.Scatter(x=[r["plan"]["retire_age"]] * 2, y=[0, top], mode="lines+text", text=["  retire", ""],
                                 textposition="top right", line=dict(color=INK, dash="dot", width=1.5),
                                 showlegend=False, hoverinfo="skip"))
        fig.update_xaxes(title="Age"); fig.update_yaxes(title="$ millions, today's dollars", rangemode="tozero")
        return chart(fig)

    @render.ui
    def curve():
        r = sim()
        plan = dict(r["plan"])
        grid = np.linspace(max(r["safe"] * 0.5, 1000), r["safe"] * 1.6 + 1000, 14)
        rates = []
        for x in grid:
            plan["spending"] = x
            rates.append(success(r["paths"], **plan) * 100)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=grid, y=rates, mode="lines+markers", line=dict(color=BLUE, width=3),
                                 name="Chance the money lasts", hovertemplate="$%{x:,.0f}/yr: %{y:.1f}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=[grid[0], grid[-1]], y=[r["target"] * 100] * 2, mode="lines",
                                 line=dict(color=GOLD, dash="dash", width=1.5), name=f"Target {r['target']:.0%}",
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[r["safe"]], y=[r["target"] * 100], mode="markers+text", marker=dict(color=GOLD, size=12),
                                 text=[f"highest safe: ${r['safe']:,.0f}"], textposition="bottom left", name="Highest safe"))
        fig.add_trace(go.Scatter(x=[r["plan"]["spending"]], y=[r["success"] * 100], mode="markers+text",
                                 marker=dict(color=RED, size=12), text=[f"your plan: {r['success']:.1%}"],
                                 textposition="bottom left", name="Your plan"))
        fig.update_layout(showlegend=True)
        fig.update_xaxes(title="Yearly spending in retirement (today's dollars)", tickprefix="$", tickformat=",.0f")
        fig.update_yaxes(title="Chance (%)", range=[0, 105])
        return chart(fig)

    @render.ui
    def windows():
        """Same plan, futures built from different stretches of history (professor's feedback: 'maybe only 1950+
        is relevant'). Same 25,000-path setup and seed as the main run, so the user's own window matches the cards."""
        r = sim()
        plan = r["plan"]
        y_user = tuple(int(y) for y in r["years"])
        spans = [(1928, LAST_YEAR), (1950, LAST_YEAR), (1970, LAST_YEAR), (1990, LAST_YEAR)]
        if y_user not in spans:
            spans.append(y_user)
        rows = []
        for y0, y1 in spans:
            h = HISTORY[HISTORY["year"].between(y0, y1)].reset_index(drop=True)
            if r["ltcma"]:
                h = forecast_history(h, *r["ltcma"])
            paths = make_paths(h, END_AGE - plan["current_age"], stock_haircut=r["haircut"] / 100)
            real, out = run_plan(paths, **plan)
            rows.append({"Years used": f"{y0}-{y1}", "Chance the money lasts to 95": float(np.mean(np.isnan(out))),
                         "Left at 95: bad future (10th pct.)": float(np.percentile(real[-1], 10)),
                         "Left at 95: typical (median)": float(np.percentile(real[-1], 50)),
                         "yours": (y0, y1) == y_user})
        df = pd.DataFrame(rows)
        colors = [GOLD if y else BLUE for y in df["yours"]]
        fig = go.Figure(go.Bar(y=df["Years used"], x=df["Chance the money lasts to 95"] * 100, orientation="h",
                               marker_color=colors, text=[f"{v:.1%}" for v in df["Chance the money lasts to 95"]],
                               textposition="outside", hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
        fig.add_vline(x=r["target"] * 100, line_dash="dash", line_color=RED, line_width=1.5)
        fig.update_xaxes(title="Chance the money lasts to age 95 (%)", range=[0, 108])
        fig.update_yaxes(autorange="reversed", title=None)
        lo, hi = df["Chance the money lasts to 95"].min(), df["Chance the money lasts to 95"].max()
        table = df.drop(columns="yours").assign(**{
            "Chance the money lasts to 95": lambda d: d["Chance the money lasts to 95"].map("{:.1%}".format),
            "Left at 95: bad future (10th pct.)": lambda d: d["Left at 95: bad future (10th pct.)"].map("${:,.0f}".format),
            "Left at 95: typical (median)": lambda d: d["Left at 95: typical (median)"].map("${:,.0f}".format)})
        return ui.div(
            ui.p(f"The same plan, with the 25,000 futures built from different stretches of history. Depending on "
                 f"which years you believe are most like the future, the chance ranges from {lo:.1%} to {hi:.1%}. "
                 f"Gold is the window on your slider (it matches the cards above); the red dashed line is your "
                 f"{r['target']:.0%} target.", class_="msg-note"),
            chart(fig, height=60 + 55 * len(df)),
            ui.HTML(table.to_html(index=False, classes="table table-sm", border=0)))

    @reactive.calc
    def age_rows():
        r = sim()
        rows = []
        for retire in sorted({r["plan"]["retire_age"] + d for d in (-2, 0, 2)}):
            if not (r["plan"]["current_age"] <= retire < END_AGE):
                continue
            plan = dict(r["plan"], retire_age=retire)
            rows.append({"Retire at": retire,
                         "Chance the money lasts": f"{success(r['paths'], **plan):.1%}",
                         f"Highest safe spending ({r['target']:.0%} target)":
                             f"${max_safe_spending(r['paths'], target=r['target'], **plan):,.0f}"})
        return rows

    @render.data_frame
    def ages():
        return render.DataGrid(pd.DataFrame(age_rows()), width="100%")

    # ---- Social Security timing: same market futures, every claiming age from 62 to 70 ----
    @reactive.calc
    def ss_rows():
        r = sim()
        rows = []
        for age in range(62, 71):
            plan = dict(r["plan"], ss_age=age)
            rows.append({"age": age, "benefit": r["plan"]["social_security"] * ss_factor(age),
                         "success": success(r["paths"], **plan),
                         "safe": max_safe_spending(r["paths"], target=r["target"], **plan)})
        return rows

    @render.ui
    def ss_timing():
        r, rows = sim(), ss_rows()
        best = max(rows, key=lambda x: x["safe"])
        table = pd.DataFrame([{
            "Start Social Security at": f"{x['age']}" + ("  (your plan)" if x["age"] == r["plan"]["ss_age"] else ""),
            "Yearly benefit (today's $)": f"${x['benefit']:,.0f}",
            "Chance the money lasts": f"{x['success']:.1%}",
            f"Highest safe spending ({r['target']:.0%} target)": f"${x['safe']:,.0f}"} for x in rows])
        fig = go.Figure(go.Bar(x=[x["age"] for x in rows], y=[x["safe"] for x in rows],
                               marker_color=[GOLD if x["age"] == best["age"] else
                                             (RED if x["age"] == r["plan"]["ss_age"] else BLUE) for x in rows],
                               hovertemplate="Start at %{x}: $%{y:,.0f} a year<extra></extra>"))
        fig.update_xaxes(title="Age Social Security starts", dtick=1)
        fig.update_yaxes(title="Highest safe yearly spending", tickprefix="$", tickformat=",.0f",
                         range=[min(x["safe"] for x in rows) * 0.9, best["safe"] * 1.03])
        return ui.div(
            ui.p(f"Best start age for safe spending: {best['age']} (${best['safe']:,.0f} a year, gold bar). "
                 "Your plan is red. Same 25,000 market futures for every age.", class_="msg-note"),
            chart(fig, height=280),
            ui.HTML(table.to_html(index=False, classes="table table-sm", border=0)))

    # ---- Compare plans: save each run's inputs and results, then show them side by side ----
    saved_plans = reactive.value([])

    @reactive.effect
    @reactive.event(input.save_plan)
    def _save_plan():
        r, plans = sim(), list(saved_plans())
        if len(plans) >= MAX_PLANS:
            plans = plans[1:]                                     # keep the most recent plans only
        pl = r["plan"]
        name = (input.plan_name() or "").strip() or f"Plan {chr(65 + len(plans))}"
        y0, y1 = r["years"]
        plans.append({
            "name": name,
            "ages": pl["current_age"] + np.arange(r["real"].shape[0]),
            "p50": np.percentile(r["real"], 50, axis=1), "p10": np.percentile(r["real"], 10, axis=1),
            "rows": {
                "Retire at": str(pl["retire_age"]),
                "Yearly spending (today's $)": f"${pl['spending']:,.0f}",
                "Saving per year until retirement": f"${pl['contribution']:,.0f}",
                "Social Security starts at": f"{pl['ss_age']} (${pl['social_security'] * ss_factor(pl['ss_age']):,.0f}/yr)",
                "Stocks / bonds": mix_text(pl),
                "One-time money": events_text(pl) or "none",
                "Flexible spending cut": f"{pl['flex_cut']:.0%}" if pl["flex_cut"] else "off",
                "Market returns": ("J.P. Morgan forecast" if r["scenario"] else "History") + f", {y0}-{y1}",
                "Worse future / tax": (f"-{r['haircut']:.1f} pts" if r["haircut"] else "off") + f" / {pl['tax_rate']:.0%}",
                "Chance the money lasts to 95": f"{r['success']:.1%}",
                f"Highest safe spending": f"${r['safe']:,.0f} ({r['target']:.0%} target)",
                "Total put in before retiring": f"${r['contrib_total']:,.0f}",
                "Left at 95: bad future (10th pct.)": f"${r['p10']:,.0f}",
                "Left at 95: typical (median)": f"${r['p50']:,.0f}"}})
        saved_plans.set(plans)
        ui.update_text("plan_name", value=f"Plan {chr(65 + len(plans))}")

    @reactive.effect
    @reactive.event(input.clear_plans)
    def _clear_plans():
        saved_plans.set([])
        ui.update_text("plan_name", value="Plan A")

    def plans_table(plans):
        names = [p["name"] for p in plans]
        rows = list(plans[0]["rows"].keys())
        return pd.DataFrame({"": rows, **{n: [p["rows"].get(k, "") for k in rows] for n, p in zip(names, plans)}})

    @render.ui
    def plans():
        plans = saved_plans()
        if not plans:
            return ui.p("Run the stress test, then press 'Save current results as a plan'. Change the inputs "
                        "(for example retire 2 years later), run again and save again to compare.",
                        class_="msg-note", style="margin-top: 10px;")
        fig = go.Figure()
        for p, color in zip(plans, PLAN_COLORS):
            fig.add_trace(go.Scatter(x=p["ages"], y=p["p50"] / 1e6, name=f"{p['name']}: typical",
                                     line=dict(color=color, width=3),
                                     hovertemplate="Age %{x}: $%{y:.2f}M<extra>" + p["name"] + " median</extra>"))
            fig.add_trace(go.Scatter(x=p["ages"], y=p["p10"] / 1e6, name=f"{p['name']}: bad (10th)",
                                     line=dict(color=color, width=1.5, dash="dot"),
                                     hovertemplate="Age %{x}: $%{y:.2f}M<extra>" + p["name"] + " 10th pct.</extra>"))
        fig.update_xaxes(title="Age")
        fig.update_yaxes(title="$ millions, today's dollars", rangemode="tozero")
        return ui.div(ui.HTML(plans_table(plans).to_html(index=False, classes="table table-sm plans-table", border=0)),
                      chart(fig, height=320),
                      ui.p("Solid lines: typical future. Dotted: bad future (10th percentile).", class_="msg-note"))

    # ---- AI chat: "what if ...?" -> the AI picks input changes -> Python checks them and reruns the model ----
    chat = ui.Chat(id="planchat")
    chat_log = []                                                 # short memory of this chat for the AI
    chat_wait = reactive.value(None)                              # changes sent to the inputs, waiting to arrive
    chat_report = reactive.value(None)                            # waiting for the rerun to finish

    def chat_inputs():
        vals = {k: getattr(input, k)() for k in llm_helpers.CHAT_FIELDS}
        vals["scenario"] = input.scenario()
        return vals

    def apply_change(key, value):
        if key == "scenario":
            ui.update_radio_buttons("scenario", selected=value)
        elif key in ("stocks", "target", "haircut", "tax", "flex"):
            ui.update_slider(key, value=value)
        else:
            ui.update_numeric(key, value=value)

    @chat.on_user_submit
    async def _chat(user_input: str):
        with reactive.isolate():
            current = chat_inputs()
            try:
                before = sim()
            except Exception:                                     # inputs currently invalid: no "before" numbers
                before = None
        try:
            answer = llm_helpers.chat_turn(user_input, current, chat_log)
        except Exception as e:                                    # no key, no network, bad JSON ...
            await chat.append_message(f"The AI could not answer ({type(e).__name__}). You can still change the "
                                      "inputs on the left and press Run stress test.")
            return
        changes, notes = llm_helpers.clean_changes(answer["changes"], current)
        reply = answer["reply"] or "Here is what the model says."
        # the reply may only repeat numbers the client typed or the inputs hold; results come from Python
        allowed = {"message": user_input, **current, **changes}
        if llm_helpers.check_numbers(reply, allowed):
            reply = "I updated the inputs you asked about." if changes else "Here is what the model shows now."
        chat_log.append(f"client: {user_input} -> changed {changes or 'nothing'}")
        if notes:
            labels = {**{f"{k}:": f"{v}:" for k, v in CHAT_LABELS.items()},
                      **{f"'{k}'": f"'{v}'" for k, v in CHAT_LABELS.items()}}
            notes = [next((n.replace(k, v, 1) for k, v in labels.items()
                           if (n.startswith(k) if k.endswith(":") else k in n)), n)
                     for n in notes]                              # plain labels instead of input ids
            reply += "\n\n*Note: " + "; ".join(notes) + ".*"
        if not changes:
            msg = reply if before is None else reply + "\n\n" + chat_results(None, before, {}, current,
                                                                                 header="Current results")
            await chat.append_message(msg)
            return
        for key, value in changes.items():
            apply_change(key, value)
        chat_wait.set({"changes": changes, "previous": current, "before": before, "reply": reply})

    @reactive.effect
    async def _chat_inputs_arrived():
        wait = chat_wait()
        if wait is None:
            return
        now = chat_inputs()
        if any(str(now[k]) != str(v) and not (isinstance(v, (int, float)) and now[k] is not None
                                              and float(now[k]) == float(v)) for k, v in wait["changes"].items()):
            return                                                # the new values have not reached the server yet
        chat_wait.set(None)
        errors = checks()[0]
        if errors:
            await chat.append_message(wait["reply"] + "\n\nThe model cannot run with these inputs: "
                                      + " ".join(errors))
            return
        chat_report.set(wait)
        chat_rerun.set(chat_rerun() + 1)

    @reactive.effect
    async def _chat_rerun_done():
        r = sim()
        with reactive.isolate():
            wait = chat_report()
        if wait is None:
            return
        chat_report.set(None)
        await chat.append_message(wait["reply"] + "\n\n" + chat_results(wait["before"], r, wait["changes"],
                                                                          wait["previous"]))

    # ---- AI summary from Python-formatted numbers, then a number check ----
    @reactive.effect
    @reactive.event(input.summarize)
    def _summarize():
        facts = facts_for(sim())
        try:
            text = llm_helpers.write_summary(facts)
            summary_state.set({"text": text, "bad": llm_helpers.check_numbers(text, facts)})
        except Exception as e:
            summary_state.set({"text": f"AI summary unavailable ({type(e).__name__}).", "bad": None})

    @render.ui
    def summary():
        st = summary_state()
        if st is None:
            return ui.p("Press 'Write AI summary' after running the stress test.", style="color: #6B7480;")
        if st["bad"] is None:
            badge = ui.span("")
        elif st["bad"]:
            badge = ui.span(f"Number check: FAIL ({st['bad']} not from the model)", class_="check-fail")
        else:
            badge = ui.span("\u2713 Number check: PASS, every number came from the model", class_="check-pass")
        return ui.div(ui.p(st["text"], class_="summary-text"), badge)


    # ---- downloadable one-page client report ----
    @render.download(filename=lambda: f"retirement_stress_test_{pd.Timestamp.today():%Y-%m-%d}.html")
    def report():
        plans = saved_plans()
        yield report_html(sim(), summary_state(), age_rows(), plans_table(plans) if plans else None)


app = App(app_ui, server, static_assets=WWW)
