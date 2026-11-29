"""
Retirement Stress Test - the two LLM jobs used by the app (LangChain + Groq, like our class examples).

  parse_inputs(text)   plain English -> dict of model inputs (the user confirms them before anything runs)
  write_summary(facts) client summary from numbers Python has ALREADY formatted ("$61,293", "95.0%")
  check_numbers(...)   every number in the summary must be one of the numbers we gave it
The LLM never does math.
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv

for env in (Path("c:/MGT4170/MyKeys/.env"), Path(__file__).with_name(".env")):
    if env.exists():
        load_dotenv(env)

MODEL_NAME = "openai/gpt-oss-20b"


def _model():
    from langchain_groq import ChatGroq                     # imported here so the app still runs without it
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("No GROQ_API_KEY found (c:/MGT4170/MyKeys/.env or a .env next to app.py)")
    return ChatGroq(model=MODEL_NAME, api_key=key, temperature=0)


PARSE_PROMPT = """Extract retirement-planning inputs from the client's message. Return ONLY a JSON object:
{{"current_age": int, "retirement_age": int, "savings": number (US dollars),
  "annual_contribution": number (US dollars saved per year until retirement),
  "annual_spending": number (US dollars per year in retirement), "social_security": number (US dollars per YEAR),
  "stock_share": number between 0 and 1}}
Convert monthly amounts to yearly and "k" to thousands. Use null for anything the client did not say.
Do not calculate anything else.

Client message: {text}"""

SUMMARY_PROMPT = """You are writing for a financial advisor's client. Write 3 short sentences in plain English that
explain these retirement stress-test results. Copy every number EXACTLY as written below (same symbols, commas and
decimals). Do not calculate, round, combine or invent any number, and do not give investment advice.

{facts}"""


def parse_inputs(text: str) -> dict:
    from langchain_core.output_parsers import JsonOutputParser
    from langchain_core.prompts import PromptTemplate
    return (PromptTemplate.from_template(PARSE_PROMPT) | _model() | JsonOutputParser()).invoke({"text": text})


def write_summary(facts: dict) -> str:
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import PromptTemplate
    lines = "\n".join(f"- {k}: {v}" for k, v in facts.items())
    chain = PromptTemplate.from_template(SUMMARY_PROMPT) | _model() | StrOutputParser()
    for _ in range(3):                       # the model occasionally returns an empty answer; ask again
        text = chain.invoke({"facts": lines}).strip()
        if text:
            return text
    raise ValueError("the AI returned an empty summary 3 times")


def _numbers(text):
    return {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", text.replace("\u2011", "-"))}


def check_numbers(summary: str, facts: dict) -> list:
    """Numbers in the summary that are not in the facts we gave the LLM (empty list = PASS)."""
    allowed = _numbers(" ".join(str(k) + " " + str(v) for k, v in facts.items()))
    return sorted(_numbers(summary) - allowed)


# ---- Job 3: chat about the plan ("what if I retire at 65?") ----------------------------------------------------
# The LLM only decides WHICH inputs to change and writes a short reply in words. Python checks every change
# (clean_changes), reruns the simulation and writes all result numbers itself, so the LLM still never does math.
CHAT_FIELDS = {   # input id: (what it means, lowest, highest, step)
    "age": ("current age in years", 30, 80, 1),
    "retire_age": ("age at retirement", 40, 80, 1),
    "savings": ("savings today in US dollars", 0, 50_000_000, 1),
    "contribution": ("dollars saved per year until retirement", 0, 1_000_000, 1),
    "spending": ("yearly spending in retirement, today's dollars", 0, 2_000_000, 1),
    "ss": ("Social Security per YEAR at age 67, dollars", 0, 200_000, 1),
    "ss_age": ("age Social Security starts", 62, 70, 1),
    "stocks": ("percent of the portfolio in stocks", 0, 100, 5),
    "target": ("target chance of success, percent", 70, 99, 1),
    "haircut": ("worse future: percentage points per year cut from stock returns", 0, 4, 0.5),
    "tax": ("tax rate on withdrawals, percent", 0, 40, 1),
    "flex": ("after a losing year, spend this percent less", 0, 30, 5),
}
SCENARIOS = {"history": "Historical returns", "ltcma": "J.P. Morgan 2027 LTCMA forecast"}

CHAT_PROMPT = """You help a financial advisor's client explore a retirement stress test. The app does all the math.
Your job: decide which inputs to change to answer the client's message, and write a short reply in plain words.

Inputs you may change (id: meaning, allowed range):
{fields}
- scenario: market returns, "history" (real 1928-2025 returns) or "ltcma" (J.P. Morgan 2027 forecast)

Current inputs: {current}
Earlier in this chat: {history}

Return ONLY a JSON object: {{"changes": {{"<id>": <new value>, ...}}, "reply": "<1-2 sentences>"}}
Rules:
- Only change inputs the client asked about (a "what if" question means change them). Use {{}} if the client only
  asks a question about how the app or the results work.
- Convert monthly amounts to yearly and "k" to thousands. Give percents as plain numbers (60 means 60%).
- The reply says in words what you changed or answers the question. Do NOT state any results, probabilities or
  dollar outcomes; the app will add the real numbers under your reply. Never give investment advice.

Client message: {message}"""


def chat_turn(message: str, current: dict, history: list) -> dict:
    """One chat turn -> {"changes": {...}, "reply": "..."} (not yet checked; pass changes to clean_changes)."""
    from langchain_core.output_parsers import JsonOutputParser
    from langchain_core.prompts import PromptTemplate
    fields = "\n".join(f"- {k}: {v[0]} ({v[1]:g}-{v[2]:g})" for k, v in CHAT_FIELDS.items())
    past = " | ".join(history[-6:]) or "(nothing yet)"
    chain = PromptTemplate.from_template(CHAT_PROMPT) | _model() | JsonOutputParser()
    out = chain.invoke({"fields": fields, "current": current, "history": past, "message": message})
    if not isinstance(out, dict):
        raise ValueError("the AI did not return a JSON object")
    return {"changes": out.get("changes") or {}, "reply": str(out.get("reply") or "").strip()}


def clean_changes(changes: dict, current: dict) -> tuple[dict, list]:
    """Keep only known inputs with valid values, rounded to the input's step and kept inside its range.
    Returns (changes that really differ from the current inputs, notes about anything dropped or adjusted)."""
    clean, notes = {}, []
    for key, value in (changes or {}).items():
        if key == "scenario":
            if value in SCENARIOS:
                if value != current.get("scenario"):
                    clean[key] = value
            else:
                notes.append(f"ignored an unknown market setting ({value!r})")
            continue
        if key not in CHAT_FIELDS:
            notes.append(f"ignored '{key}' (not an input in this app)")
            continue
        _, lo, hi, step = CHAT_FIELDS[key]
        try:
            v = float(str(value).replace(",", "").replace("$", "").replace("%", ""))
        except ValueError:
            notes.append(f"ignored '{key}' (not a number: {value!r})")
            continue
        fixed = min(max(round(v / step) * step, lo), hi)
        fixed = int(fixed) if float(step).is_integer() else round(fixed, 2)
        if fixed != v:
            notes.append(f"{key}: used {fixed:,} (allowed {lo:,}-{hi:,} in steps of {step:g})")
        if current.get(key) is None or float(current[key]) != float(fixed):
            clean[key] = fixed
    if "age" in clean or "retire_age" in clean:
        age, ret = clean.get("age", current.get("age")), clean.get("retire_age", current.get("retire_age"))
        if age is not None and ret is not None and ret < age:
            clean["retire_age"] = int(age)
            notes.append("retirement age cannot be below current age, so it was set to the current age")
    return clean, notes
